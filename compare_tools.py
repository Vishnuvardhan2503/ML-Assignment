"""Audit what the two AI-written pipelines produced, and plot it for the report.

Usage (after ChatGPT/ and Claude/ have each been run, or simply use run_all.py):

    python compare_tools.py

report_outputs/ receives checks.txt, which holds every extra number quoted in the report, and the
four report figures: data overview, training curves, confusion matrices, feature importance.
"""
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

HERE = Path(__file__).resolve().parent
CHATGPT_DIR = HERE / "ChatGPT"
CLAUDE_DIR = HERE / "Claude"
SPREADSHEET = HERE / "input" / "MLNN_assignment_data_2026A.xlsx"
FIGURES = HERE / "report_outputs"

COLUMNS = ("Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI",
           "Pedigree", "Age", "Outcome")
SPLITS = ("85/15", "75/25", "65/35")
TOOL_MODELS = (("ChatGPT", "RF"), ("ChatGPT", "XGB"), ("Claude", "RF"), ("Claude", "XGB"))
MODEL_NAME = {"RF": "forest", "XGB": "XGBoost"}
COLOUR = {"ChatGPT": "#1B7F8C", "Claude": "#D98C1F", "neutral": "#6E6E6E"}
SHEET = {"font.family": "Arial", "font.size": 7, "axes.titlesize": 7.8, "xtick.labelsize": 6.6,
         "ytick.labelsize": 6.6, "legend.fontsize": 6.4, "axes.spines.top": False,
         "axes.spines.right": False, "savefig.dpi": 240}

log = logging.getLogger("audit")


@dataclass
class Run:
    """One tuned model on one split: its test rows, what it predicted, and its scores."""
    rows: np.ndarray
    truth: np.ndarray
    predicted: np.ndarray
    recall: float
    precision: float
    specificity: float
    roc: float
    pr: float
    train_rows: np.ndarray | None = None

    def table(self):
        """2 x 2 confusion matrix, actual class by predicted class."""
        return np.array([[int(((self.truth == a) & (self.predicted == p)).sum()) for p in (0, 1)]
                         for a in (0, 1)])


def read_cleaned(folder):
    """A tool's cleaned file under one common set of column names."""
    frame = pd.read_csv(folder / "diabetes_prepared.csv")
    frame.columns = COLUMNS
    return frame


def read_runs():
    """Every (tool, model, split) combination, keyed by that tuple."""
    runs = {}
    for r in pd.read_csv(CHATGPT_DIR / "diabetes_model_results.csv").itertuples():
        split = f"{round(r.train_ratio * 100)}/{round(r.test_ratio * 100)}"
        key = "ChatGPT", "RF" if r.model.startswith("Random") else "XGB", split
        arrays = [np.array(json.loads(text)) for text in (r.test_indices, r.y_true, r.y_pred, r.train_indices)]
        runs[key] = Run(*arrays[:3], r.recall, r.precision, r.specificity, r.roc_auc, r.pr_auc, arrays[3])
    predictions = pd.read_csv(CLAUDE_DIR / "results" / "test_predictions.csv")
    for r in pd.read_csv(CLAUDE_DIR / "results" / "model_results.csv").itertuples():
        mine = predictions.query("split == @r.split and model == @r.model")
        key = "Claude", "RF" if r.model.startswith("Random") else "XGB", r.split
        runs[key] = Run(mine["row_id"].to_numpy(), mine["y_true"].to_numpy(), mine["y_pred"].to_numpy(),
                        r.recall, r.precision, r.specificity, r.roc_auc, r.pr_auc)
    return runs


# Cleaning: do the two cleaned files agree, and what did pandas change on reading?
def audit_cleaning(chatgpt, claude):
    log.info("1. CLEANING")
    log.info("rows kept: ChatGPT %d, Claude %d", len(chatgpt), len(claude))
    log.info("identical duplicate rows still present: ChatGPT %d, Claude %d",
             chatgpt.duplicated().sum(), claude.duplicated().sum())
    unique = chatgpt.drop_duplicates().reset_index(drop=True)
    if unique.shape != claude.shape:
        log.info("files cannot be aligned: %s against %s", unique.shape, claude.shape)
    else:
        left, right = unique.astype(float).round(3), claude.astype(float).round(3)
        differs = left.ne(right) & ~(left.isna() & right.isna())
        columns = ", ".join(f"{name}: {count}" for name, count in differs.sum().items() if count)
        log.info("after removing ChatGPT's duplicates, cells that differ between the two files: %d of %d (%s)",
                 differs.to_numpy().sum(), left.size, columns)
    as_text = pd.read_excel(SPREADSHEET, header=1, dtype=object, keep_default_na=False, na_values=[])
    silent = as_text.apply(lambda c: c.astype(str).str.strip().isin(["N/A", "n/a", "None", "null", "NA"]))
    columns = ", ".join(f"{name.strip()}: {count}" for name, count in silent.sum().items() if count)
    log.info("placeholders converted silently by pandas on reading: %d (%s)", silent.to_numpy().sum(), columns)
    log.info("class balance (Claude file): %s", claude["Outcome"].value_counts().to_dict())
    log.info("missing after cleaning (Claude file): %s",
             ", ".join(f"{name} {count}" for name, count in claude.isna().sum().items() if count))
    linked = claude.corr()["Outcome"].drop("Outcome")
    log.info("correlation with outcome: %s", ", ".join(f"{name} {value:.2f}" for name, value in linked.items()))


# Results: leakage, paired model test, error profile and the XGBoost re-fit
def audit_leakage(runs, chatgpt):
    log.info("\n2. DUPLICATE LEAKAGE IN CHATGPT'S SPLITS")
    signature = chatgpt.astype(str).agg("|".join, axis=1)
    for split in SPLITS:
        run = runs["ChatGPT", "RF", split]
        leaked = signature.iloc[run.rows].isin(set(signature.iloc[run.train_rows])).sum()
        log.info("%s: %d of %d test rows have an identical copy in training", split, leaked, len(run.rows))


def audit_pairs(runs):
    """Exact McNemar test on the diabetic patients both models of a tool were tested on."""
    log.info("\n3. RANDOM FOREST AGAINST XGBOOST ON THE SAME DIABETIC PATIENTS")
    for tool in ("ChatGPT", "Claude"):
        for split in SPLITS:
            forest, boost = runs[tool, "RF", split], runs[tool, "XGB", split]
            boosted = pd.Series(boost.predicted, index=boost.rows).loc[forest.rows].to_numpy()
            diabetic = forest.truth == 1
            only_forest = int((diabetic & (forest.predicted == 1) & (boosted == 0)).sum())
            only_boost = int((diabetic & (forest.predicted == 0) & (boosted == 1)).sum())
            disagreements = only_forest + only_boost
            p_value = binomtest(only_forest, disagreements, 0.5).pvalue if disagreements else 1.0
            log.info("%s %s: caught only by RF %d, only by XGBoost %d, p = %.4f (%d diabetics)",
                     tool, split, only_forest, only_boost, p_value, diabetic.sum())


def profile_errors(runs, cleaned, split="65/35"):
    """Median glucose, BMI and age of each outcome group, for each tool's preferred model."""
    rows = []
    for tool, model in (("ChatGPT", "RF"), ("Claude", "XGB")):
        run = runs[tool, model, split]
        patients = cleaned[tool].iloc[run.rows]
        for group, truth, guess in (("Diabetics caught", 1, 1), ("Diabetics missed", 1, 0),
                                    ("False alarms", 0, 1), ("Correctly cleared", 0, 0)):
            chosen = (run.truth == truth) & (run.predicted == guess)
            middle = patients[chosen][["Glucose", "BMI", "Age"]].median()
            rows.append((tool, model, group, int(chosen.sum()), middle["Glucose"], middle["BMI"], middle["Age"]))
    return rows


def audit_errors(runs, cleaned):
    log.info("\n4. WHO IS MISSED (65/35 split, each tool's preferred model)")
    for tool, model, group, count, glucose, bmi, age in profile_errors(runs, cleaned):
        log.info("%s %s %-18s n=%3d  glucose %.0f  BMI %.1f  age %.0f",
                 tool, model, group.lower(), count, glucose, bmi, age)


def audit_boosting(runs):
    """Test two explanations for ChatGPT's weak XGBoost: too many rounds, and no class weight.

    Rounds come from the lowest validation log-loss on the tool's own cross-validation curve and the
    weight is the negative/positive ratio of the training labels, so test rows choose neither.
    """
    log.info("\n5. CHATGPT'S XGBOOST CUT BACK TO ITS BEST NUMBER OF ROUNDS, THEN CLASS-WEIGHTED")
    frame = pd.read_csv(CHATGPT_DIR / "diabetes_prepared.csv")
    features, labels = frame.iloc[:, :-1], frame.iloc[:, -1].astype(int)
    results = pd.read_csv(CHATGPT_DIR / "diabetes_model_results.csv")
    curves = CHATGPT_DIR / "evaluation_results" / "learning_curves"
    for split in SPLITS:
        run = runs["ChatGPT", "XGB", split]
        share = int(split.split("/")[1]) / 100
        chosen = results[np.isclose(results["test_ratio"], share) & (results["model"] == "XGBoost")].iloc[0]
        settings = {k.split("__", 1)[1]: v for k, v in json.loads(chosen["best_parameters"]).items()}
        curve = pd.read_csv(curves / f"xgboost_{split.replace('/', '_')}_learning_curve_data.csv")
        fewer = int(curve.loc[curve["validation_log_loss"].idxmin(), "complexity"])
        x_train, y_train = features.iloc[run.train_rows], labels.iloc[run.train_rows]
        x_test, y_test = features.iloc[run.rows], labels.iloc[run.rows]
        balance = float((y_train == 0).sum() / (y_train == 1).sum())
        for rounds, weight in ((settings["n_estimators"], 1.0), (fewer, 1.0), (fewer, balance)):
            booster = XGBClassifier(**{**settings, "n_estimators": rounds}, scale_pos_weight=weight,
                                    random_state=42, eval_metric="logloss", tree_method="hist",
                                    n_jobs=1, verbosity=0)
            fitted = Pipeline([("imputer", SimpleImputer(strategy="median")),
                               ("classifier", booster)]).fit(x_train, y_train)
            score = fitted.predict_proba(x_test)[:, 1]
            log.info("%s %3d rounds, positive weight %.2f: train log-loss %.3f, test log-loss %.3f, "
                     "test recall %.3f, ROC-AUC %.3f", split, rounds, weight,
                     log_loss(y_train, fitted.predict_proba(x_train)[:, 1]), log_loss(y_test, score),
                     recall_score(y_test, score >= 0.5), roc_auc_score(y_test, score))


# Figures used in the report
def plot_overview(claude):
    """Top row: three features by outcome. Bottom row: class split, gaps, correlations."""
    figure, grid = plt.subplots(2, 3, figsize=(6.8, 4.3), layout="constrained")
    for axis, name, unit, letter in zip(grid[0], ("Glucose", "BMI", "Age"), ("mg/dL", "kg/m²", "years"), "abc"):
        samples = [claude.loc[claude["Outcome"] == label, name].dropna() for label in (0, 1)]
        shapes = axis.violinplot(samples, showmedians=True, widths=0.85)
        for body, colour in zip(shapes["bodies"], (COLOUR["ChatGPT"], COLOUR["Claude"])):
            body.set(facecolor=colour, alpha=0.75)
        for part in ("cmedians", "cbars", "cmins", "cmaxes"):
            shapes[part].set(color="black", linewidth=0.7)
        axis.set_xticks([1, 2], ["No diabetes", "Diabetes"])
        axis.set(title=f"({letter}) {name} by outcome", ylabel=unit)

    split_axis, gap_axis, link_axis = grid[1]
    counts = claude["Outcome"].value_counts().sort_index().to_numpy()
    start = 0
    for count, label, colour in zip(counts, ("No diabetes", "Diabetes"),
                                    (COLOUR["ChatGPT"], COLOUR["Claude"])):
        split_axis.barh(0, count, left=start, color=colour, height=0.5)
        split_axis.text(start + count / 2, 0, f"{label}\n{count} ({count / counts.sum():.0%})",
                        ha="center", va="center", color="white", fontsize=6.4)
        start += count
    split_axis.set(title="(d) Class split", xlim=(0, start), ylim=(-0.6, 0.6), xlabel="patients", yticks=[])
    split_axis.spines["left"].set_visible(False)

    gaps = claude.drop(columns="Outcome").isna().mean().mul(100).sort_values()
    positions = np.arange(len(gaps))
    gap_axis.hlines(positions, 0, gaps.to_numpy(), color=COLOUR["neutral"], linewidth=1)
    gap_axis.plot(gaps.to_numpy(), positions, "o", color=COLOUR["neutral"], markersize=3.5)
    for position, value in zip(positions, gaps):
        gap_axis.text(value + 2.5, position, f"{value:.0f}%", va="center", fontsize=6.2)
    gap_axis.set_yticks(positions, gaps.index)
    gap_axis.set(title="(e) Still missing", xlabel="% of patients", xlim=(0, 64))

    matrix = claude.corr().to_numpy()
    lower = np.where(np.triu(np.ones_like(matrix, dtype=bool), 1), np.nan, matrix)
    link_axis.imshow(lower, cmap="BrBG", vmin=-0.7, vmax=0.7)
    short = ("Preg", "Gluc", "BP", "Skin", "Ins", "BMI", "Ped", "Age", "Outc")
    link_axis.set_xticks(range(len(short)), short, rotation=90)
    link_axis.set_yticks(range(len(short)), short)
    for row in range(len(short)):
        for column in range(row):
            value = matrix[row, column]
            text = "0" if abs(value) < 0.05 else f"{value:.1f}".replace("0.", ".")
            link_axis.text(column, row, text, ha="center", va="center", fontsize=5,
                           color="white" if abs(value) > 0.45 else "black")
    link_axis.set_title("(f) Pearson correlation")
    figure.savefig(FIGURES / "fig1_data.png")
    plt.close(figure)


def chatgpt_curve(model):
    """(sizes, train loss, validation loss, train recall, validation recall, tuned size)."""
    stem = "random_forest" if model == "RF" else "xgboost"
    curve = pd.read_csv(CHATGPT_DIR / "evaluation_results" / "learning_curves"
                        / f"{stem}_85_15_learning_curve_data.csv")
    results = pd.read_csv(CHATGPT_DIR / "diabetes_model_results.csv")
    wanted = "Random Forest" if model == "RF" else "XGBoost"
    chosen = results[np.isclose(results["test_ratio"], 0.15) & (results["model"] == wanted)].iloc[0]
    tuned = json.loads(chosen["best_parameters"])["classifier__n_estimators"]
    columns = ("complexity", "train_log_loss", "validation_log_loss", "train_recall", "validation_recall")
    return (*(curve[c].to_numpy() for c in columns), tuned)


def claude_curve(model):
    """Recompute Claude's cross-validated curves with the functions in its own evaluation script."""
    sys.path.insert(0, str(CLAUDE_DIR))
    import evaluate_models as theirs

    name = "RandomForest" if model == "RF" else "XGBoost"
    frame = pd.read_csv(CLAUDE_DIR / "diabetes_prepared.csv")
    features, labels = frame[theirs.FEATURES].astype(float), frame[theirs.TARGET].astype(int).to_numpy()
    predictions = pd.read_csv(CLAUDE_DIR / "results" / "test_predictions.csv")
    test_rows = predictions.query("split == '85/15' and model == @name")["row_id"].to_numpy()
    x_train, y_train, _, _ = theirs.reconstruct_split(features, labels, 15, test_rows, 42)
    fitted = joblib.load(CLAUDE_DIR / "results" / "models" / f"{name}_85-15.joblib")
    kind = "xgb" if model == "XGB" else "rf"
    tuned = int(fitted.get_params()["model__n_estimators"])
    sizes = theirs.make_checkpoints(tuned, kind)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = theirs.learning_curves(fitted, x_train, y_train, kind, sizes, 0.5, folds, -1)
    means = (scores[k].mean(0) for k in ("train_logloss", "val_logloss", "train_recall", "val_recall"))
    return (np.asarray(sizes), *means, tuned)


def plot_curves():
    figure, grid = plt.subplots(2, 4, figsize=(6.8, 3.5), layout="constrained", sharey="row")
    for column, (tool, model) in enumerate(TOOL_MODELS):
        getter = chatgpt_curve if tool == "ChatGPT" else claude_curve
        sizes, train_loss, valid_loss, train_recall, valid_recall, tuned = getter(model)
        for axis, train, valid in ((grid[0, column], train_loss, valid_loss),
                                   (grid[1, column], train_recall, valid_recall)):
            axis.plot(sizes, train, color=COLOUR["ChatGPT"], lw=1.2, label="training folds")
            axis.plot(sizes, valid, color=COLOUR["Claude"], lw=1.2, label="validation folds")
            axis.axvline(tuned, color=COLOUR["neutral"], ls=":", lw=1, label="tuned size")
        grid[0, column].set_title(f"{tool} {MODEL_NAME[model]} ({tuned})")
        grid[1, column].set_xlabel("trees" if model == "RF" else "boosting rounds")
        log.info("curve %s %s: tuned %d, lowest validation log-loss %.3f at %d, at tuned size %.3f",
                 tool, model, tuned, valid_loss.min(), sizes[valid_loss.argmin()],
                 valid_loss[np.abs(sizes - tuned).argmin()])
    grid[0, 0].set_ylabel("log-loss")
    grid[1, 0].set_ylabel("recall")
    grid[1, 0].set_ylim(0.4, 1.02)
    grid[0, 0].legend(frameon=False)
    figure.savefig(FIGURES / "fig2_curves.png")
    plt.close(figure)


def plot_confusion(runs):
    figure, row = plt.subplots(1, 4, figsize=(6.8, 1.85), layout="constrained")
    for axis, (tool, model) in zip(row, TOOL_MODELS):
        counts = runs[tool, model, "85/15"].table()
        share = counts / counts.sum(axis=1, keepdims=True)
        axis.imshow(share, cmap="GnBu", vmin=0, vmax=1)
        for (actual, guess), value in np.ndenumerate(counts):
            axis.text(guess, actual, f"{value}\n{share[actual, guess]:.0%}", ha="center", va="center",
                      color="white" if share[actual, guess] > 0.55 else "black")
        axis.set_xticks([0, 1], ["No", "Yes"])
        axis.set_yticks([0, 1], ["No", "Yes"])
        axis.set(title=f"{tool} {MODEL_NAME[model]}", xlabel="predicted")
    row[0].set_ylabel("actual")
    figure.savefig(FIGURES / "fig3_confusion.png")
    plt.close(figure)


def importance_table():
    """Drop in test recall per feature (rows) for each tool and model (columns), 85/15 split."""
    rename = {"glucose_level (mg/dL)": "Glucose", "Insulin (mu U/ml)": "Insulin",
              "Diabetes_Pedigree_Func": "Pedigree", "DiabetesPedigreeFunction": "Pedigree",
              "Blood Pressure": "BloodPressure", "SKIN_THICKNESS": "SkinThickness"}
    claude = pd.read_csv(CLAUDE_DIR / "results" / "evaluation" / "permutation_importance.csv")
    claude = claude.query("split == '85/15' and metric == 'recall'").replace({"feature": rename})
    columns = {}
    for tool, model in TOOL_MODELS:
        if tool == "ChatGPT":
            stem = "random_forest" if model == "RF" else "xgboost"
            data = pd.read_csv(CHATGPT_DIR / "evaluation_results" / "feature_importance"
                               / f"{stem}_85_15_permutation_importance.csv").replace({"feature": rename})
        else:
            data = claude[claude["model"] == ("RandomForest" if model == "RF" else "XGBoost")]
        columns[f"{tool} {MODEL_NAME[model]}"] = data.set_index("feature")["importance_mean"]
    order = ["Glucose", "BMI", "Age", "Insulin", "Pregnancies", "Pedigree", "BloodPressure", "SkinThickness"]
    return pd.DataFrame(columns).loc[order]


def plot_importance():
    """Dot plot: one line per feature, one marker per tool and model."""
    table = importance_table()
    figure, axis = plt.subplots(figsize=(6.8, 2.3), layout="constrained")
    heights = np.arange(len(table))[::-1]
    axis.hlines(heights, table.min(axis=1), table.max(axis=1), color="#C9C9C9", linewidth=1.2)
    for (tool, model), name in zip(TOOL_MODELS, table.columns):
        axis.plot(table[name], heights, linestyle="", marker="o" if model == "RF" else "D", markersize=4.6,
                  markerfacecolor=COLOUR[tool] if model == "RF" else "white", markeredgecolor=COLOUR[tool],
                  markeredgewidth=1.1, label=name)
    axis.axvline(0, color="black", lw=0.6)
    axis.set_yticks(heights, table.index)
    axis.set_xlabel("drop in test recall when the feature is shuffled")
    axis.legend(frameon=False, loc="lower right")
    figure.savefig(FIGURES / "fig4_importance.png")
    plt.close(figure)
    log.info("\n6. PERMUTATION IMPORTANCE, DROP IN RECALL (85/15)")
    log.info(table.round(3).to_string())


def main():
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update(SHEET)
    log.setLevel(logging.INFO)
    for handler in (logging.StreamHandler(sys.stdout),
                    logging.FileHandler(FIGURES / "checks.txt", mode="w", encoding="utf-8")):
        log.addHandler(handler)

    cleaned = {"ChatGPT": read_cleaned(CHATGPT_DIR), "Claude": read_cleaned(CLAUDE_DIR)}
    runs = read_runs()
    audit_cleaning(cleaned["ChatGPT"], cleaned["Claude"])
    audit_leakage(runs, cleaned["ChatGPT"])
    audit_pairs(runs)
    audit_errors(runs, cleaned)
    audit_boosting(runs)
    log.info("")
    plot_overview(cleaned["Claude"])
    plot_curves()
    plot_confusion(runs)
    plot_importance()


if __name__ == "__main__":
    main()
