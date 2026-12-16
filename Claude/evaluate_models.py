#!/usr/bin/env python3
"""
evaluate_models.py - evaluate the models saved by train_models.py (no tuning).

Inputs (written by the earlier scripts)
  diabetes_prepared.csv           cleaned data (row_id = 0-based row number)
  results/model_results.csv       test metrics, CV scores, best params, model paths
  results/test_predictions.csv    test-set probabilities and predictions
  results/models/*.joblib         fitted best pipelines

Outputs (results/evaluation/)
  confusion_matrices_<split>.png
  learning_curve_<model>_<split>.png   training vs CV-validation log-loss and
                                       recall as trees / boosting rounds increase
  roc_pr_curves_<split>.png
  permutation_importance_<split>.png
  fit_diagnosis.csv, permutation_importance.csv

Nothing is re-tuned. The saved hyper-parameters are reused as they are; only
n_estimators is extended past its tuned value, to draw the curves.
The learning curves use cross-validation inside each training split only.
The held-out test sets are used only for the confusion matrices, the ROC and
PR curves, and permutation importance.

Usage:  python evaluate_models.py --data diabetes_prepared.csv --results-dir results
        (use the same --seed as train_models.py, default 42)
"""
import argparse
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # write image files without needing a display
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             log_loss, precision_recall_curve, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split

warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
TARGET = "Outcome"
MODELS = ["RandomForest", "XGBoost"]
COLORS = {"RandomForest": "#2E7D32", "XGBoost": "#C62828"}
CLASS_NAMES = ["No diabetes (0)", "Diabetes (1)"]
PRIMARY = "recall"  # the primary metric chosen in train_models.py

# Heuristic thresholds for the fit diagnosis. They are printed with the verdict
# so it is clear how each conclusion was reached.
OVERFIT_RECALL_GAP = 0.15  # training recall minus CV recall at the tuned size
OVERFIT_LOSS_RISE = 0.02   # CV log-loss has risen this far above its minimum
OVERFIT_TEST_DROP = 0.10   # CV recall minus test recall (or 2 SE, if larger)
UNDERFIT_LOSS_FRAC = 0.80  # training log-loss >= 80% of the no-skill log-loss
UNDERFIT_RECALL = 0.70     # low training recall with only a small train/CV gap
TIE_MARGIN = 0.02          # mean recall difference treated as a tie


# ---------------------------------------------------------------------------
# Loading and integrity checks
# ---------------------------------------------------------------------------
def resolve_model_path(model_file, results_dir):
    p = Path(model_file)
    if p.exists():
        return p
    alt = results_dir / "models" / p.name  # results folder moved since training
    if alt.exists():
        return alt
    raise FileNotFoundError(f"Model file not found: {model_file}")


def reconstruct_split(X, y, test_pct, test_ids, seed):
    """Rebuild the exact train/test split used in training.

    The test rows are known from test_predictions.csv. Repeating the
    stratified split with the same seed also restores the original order of
    the training rows, so the CV folds here match the ones used in training.
    """
    X_tr, X_te, y_tr, _ = train_test_split(
        X, y, test_size=test_pct / 100, stratify=y, random_state=seed)
    if set(X_te.index) != set(test_ids):
        warnings.warn("Split could not be reproduced with this --seed; "
                      "using all non-test rows as the training split.")
        mask = ~X.index.isin(test_ids)
        X_tr, y_tr = X[mask], y[mask]
    X_te = X.loc[test_ids]  # same row order as the stored predictions
    return X_tr, y_tr, X_te, y[np.asarray(test_ids)]


def check_predictions(model, X_te, stored_prob, label):
    """Confirm the loaded model reproduces the stored test probabilities."""
    prob = model.predict_proba(X_te)[:, 1]
    if not np.allclose(prob, stored_prob, atol=1e-5):
        warnings.warn(f"{label}: loaded model does not reproduce the stored "
                      f"test predictions (max diff "
                      f"{np.abs(prob - stored_prob).max():.2e}).")


# ---------------------------------------------------------------------------
# Confusion matrices
# ---------------------------------------------------------------------------
def plot_confusion(split, preds, threshold, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
    for ax, model in zip(axes, MODELS):
        p = preds[preds["model"] == model]
        cm = confusion_matrix(p["y_true"], p["y_pred"], labels=[0, 1])
        share = cm / cm.sum(axis=1, keepdims=True)  # share of each true class
        im = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n({share[i, j]:.0%})", ha="center",
                        va="center", fontsize=12,
                        color="white" if share[i, j] > 0.5 else "black")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(CLASS_NAMES)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(CLASS_NAMES)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Actual class")
        tn, fp, fn, tp = cm.ravel()
        ax.set_title(f"{model}\nrecall {tp / (tp + fn):.2f} | "
                     f"specificity {tn / (tn + fp):.2f} | missed diabetics {fn}")
    fig.colorbar(im, ax=axes, label="Share of actual class")
    fig.suptitle(f"Confusion matrices on the {split} test set "
                 f"(threshold {threshold})", fontsize=13)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# ROC and precision-recall curves
# ---------------------------------------------------------------------------
def plot_roc_pr(split, preds, threshold, path):
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(13, 5.2),
                                        constrained_layout=True)
    prevalence = None
    for model in MODELS:
        p = preds[preds["model"] == model]
        yt, yp, yhat = p["y_true"].to_numpy(), p["y_prob"].to_numpy(), p["y_pred"].to_numpy()
        prevalence = yt.mean()
        tn, fp, fn, tp = confusion_matrix(yt, yhat, labels=[0, 1]).ravel()
        c = COLORS[model]

        fpr, tpr, _ = roc_curve(yt, yp)
        ax_roc.plot(fpr, tpr, color=c, lw=2,
                    label=f"{model} (ROC-AUC {roc_auc_score(yt, yp):.3f})")
        ax_roc.scatter(fp / (fp + tn), tp / (tp + fn), color=c, edgecolor="black",
                       zorder=3, s=60, label=f"{model} at threshold {threshold}")

        prec, rec, _ = precision_recall_curve(yt, yp)
        ax_pr.step(rec, prec, where="post", color=c, lw=2,
                   label=f"{model} (PR-AUC {average_precision_score(yt, yp):.3f})")
        ax_pr.scatter(tp / (tp + fn), tp / (tp + fp) if (tp + fp) else 0,
                      color=c, edgecolor="black", zorder=3, s=60,
                      label=f"{model} at threshold {threshold}")

    ax_roc.plot([0, 1], [0, 1], "k--", lw=1, label="No skill (AUC 0.5)")
    ax_roc.set_xlabel("False positive rate (1 − specificity)")
    ax_roc.set_ylabel("True positive rate (recall)")
    ax_roc.set_title("ROC curve")
    ax_roc.legend(loc="lower right", fontsize=9)

    ax_pr.axhline(prevalence, color="k", ls="--", lw=1,
                  label=f"No skill (prevalence {prevalence:.2f})")
    ax_pr.set_xlabel("Recall (sensitivity)")
    ax_pr.set_ylabel("Precision (positive predictive value)")
    ax_pr.set_title("Precision-recall curve")
    ax_pr.set_ylim(0, 1.05)
    ax_pr.legend(loc="lower left", fontsize=9)
    fig.suptitle(f"ROC and precision-recall curves on the {split} test set",
                 fontsize=13)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Learning curves over number of trees / boosting rounds
# ---------------------------------------------------------------------------
def safe_logloss(y, p):
    return log_loss(y, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1])


def no_skill_logloss(y):
    """Log-loss of always predicting the training prevalence."""
    p = y.mean()
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def split_pipeline(est):
    """Return (preprocessing function, final model) for a fitted pipeline."""
    if len(est.steps) > 1:
        prep = est[:-1]
        return prep.transform, est.steps[-1][1]
    return (lambda X: X), est.steps[-1][1]  # XGBoost: no preprocessing step


def staged_proba(model, X, kind, checkpoints):
    """Yield P(diabetes) using only the first k trees, for each k in checkpoints.

    Random Forest: predict_proba is the mean of the trees' probabilities, so a
    running mean over estimators_ gives the forest's output after k trees.
    XGBoost: iteration_range limits prediction to the first k boosting rounds.
    """
    if kind == "xgb":
        for k in checkpoints:
            yield model.predict_proba(X, iteration_range=(0, int(k)))[:, 1]
    else:
        X = np.asarray(X, dtype=np.float32)
        wanted, total = set(int(k) for k in checkpoints), np.zeros(X.shape[0])
        for j, tree in enumerate(model.estimators_, start=1):
            total += tree.predict_proba(X)[:, 1]
            if j in wanted:
                yield total / j


def learning_curves(template, X_tr, y_tr, kind, checkpoints, threshold, cv,
                    n_jobs):
    """Mean/std over CV folds of training and validation log-loss and recall.

    Each fold refits the saved configuration with n_estimators set to the
    largest checkpoint, on the fold's training part only (the imputer in the
    RF pipeline is refitted too), then scores every intermediate size.
    """
    max_k = int(checkpoints[-1])
    out = {f"{part}_{m}": np.zeros((cv.get_n_splits(), len(checkpoints)))
           for part in ("train", "val") for m in ("logloss", "recall")}
    for f, (tr, va) in enumerate(cv.split(X_tr, y_tr)):
        est = clone(template)
        est.set_params(model__n_estimators=max_k, model__n_jobs=n_jobs)
        est.fit(X_tr.iloc[tr], y_tr[tr])
        prep, model = split_pipeline(est)
        for part, idx in (("train", tr), ("val", va)):
            Xp, yp = prep(X_tr.iloc[idx]), y_tr[idx]
            for c, prob in enumerate(staged_proba(model, Xp, kind, checkpoints)):
                out[f"{part}_logloss"][f, c] = safe_logloss(yp, prob)
                out[f"{part}_recall"][f, c] = recall_score(
                    yp, (prob >= threshold).astype(int), zero_division=0)
    return out


def make_checkpoints(tuned, kind):
    # Extend past the tuned size so the plot shows whether more trees or
    # rounds would help or hurt. This is a diagnostic only; nothing is chosen.
    cap = 1600 if kind == "rf" else 1200
    max_k = int(min(max(2 * tuned, 400), cap))
    pts = np.geomspace(1, max_k, 45).round().astype(int)
    return np.unique(np.r_[pts, tuned, max_k])


def plot_learning_curves(curves, checkpoints, tuned, model, split, kind,
                         baseline, n_folds, path):
    xlabel = ("Number of boosting rounds" if kind == "xgb"
              else "Number of trees")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    panels = (("logloss", "Log-loss (lower is better)", "Log-loss"),
              ("recall", "Recall / sensitivity (higher is better)", "Recall"))
    for ax, (metric, ylabel, name) in zip(axes, panels):
        for part, color, style, label in (
                ("train", "0.3", "-", "Training folds"),
                ("val", COLORS[model], "--", f"{n_folds}-fold CV validation")):
            a = curves[f"{part}_{metric}"]
            mu, sd = a.mean(0), a.std(0)
            ax.plot(checkpoints, mu, style, color=color, lw=2, label=label)
            ax.fill_between(checkpoints, mu - sd, mu + sd, color=color, alpha=0.15)
        ax.axvline(tuned, color="grey", ls=":", lw=1.5,
                   label=f"Tuned value ({tuned})")
        if metric == "logloss":
            ax.axhline(baseline, color="k", ls="-.", lw=1,
                       label=f"No-skill log-loss ({baseline:.3f})")
        else:
            ax.set_ylim(0, 1.05)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{name} vs {xlabel.lower()}")
        ax.legend(fontsize=9)
    fig.suptitle(f"{model} learning curves, {split} split "
                 f"(cross-validated on the training split only; shaded = ±1 SD "
                 f"across folds)", fontsize=12)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def diagnose(model, curves, checkpoints, tuned, baseline, row):
    """Classify the fit as over-fitting, under-fitting, mixed or good."""
    t = int(np.where(checkpoints == tuned)[0][0])
    mean = {k: v.mean(0) for k, v in curves.items()}
    tr_rec, va_rec = mean["train_recall"][t], mean["val_recall"][t]
    tr_ll, va_ll = mean["train_logloss"][t], mean["val_logloss"][t]
    k_min = int(checkpoints[np.argmin(mean["val_logloss"])])
    rise = va_ll - mean["val_logloss"].min()
    gap = tr_rec - va_rec

    n_pos = row["tp"] + row["fn"]
    se = np.sqrt(row["recall"] * (1 - row["recall"]) / n_pos)
    test_drop = row["cv_recall"] - row["recall"]

    over, under, notes = [], [], []
    if gap > OVERFIT_RECALL_GAP:
        over.append(f"training recall {tr_rec:.2f} vs CV recall {va_rec:.2f} "
                    f"(gap {gap:.2f} > {OVERFIT_RECALL_GAP})")
    if rise > OVERFIT_LOSS_RISE:
        over.append(f"CV log-loss is lowest at {k_min} and has risen by "
                    f"{rise:.3f} at the tuned {tuned}")
    if test_drop > max(OVERFIT_TEST_DROP, 2 * se):
        over.append(f"test recall {row['recall']:.2f} is well below CV recall "
                    f"{row['cv_recall']:.2f} (2 SE = {2 * se:.2f})")
    if tr_ll >= UNDERFIT_LOSS_FRAC * baseline:
        under.append(f"training log-loss {tr_ll:.3f} is close to the no-skill "
                     f"{baseline:.3f}")
    if tr_rec < UNDERFIT_RECALL and gap < 0.05:
        under.append(f"training recall is only {tr_rec:.2f} and CV is similar "
                     f"({va_rec:.2f})")

    if over and under:
        verdict = "mixed signals"
    elif over:
        # Deep Random Forest trees memorise their own bootstrap samples, so a
        # train/CV gap alone is expected. Only call it mild if it is the sole sign.
        if model == "RandomForest" and len(over) == 1 and gap > OVERFIT_RECALL_GAP:
            verdict = "mild over-fitting"
            notes.append("the gap comes from trees fitting their own training "
                         "data, which is normal for Random Forest; the CV and "
                         "test scores are stable")
        else:
            verdict = "over-fitting"
    elif under:
        verdict = "under-fitting"
    else:
        verdict = "good fit"
        notes.append(f"train/CV recall gap {gap:.2f}, CV log-loss near its "
                     f"minimum (lowest at {k_min}), test recall consistent "
                     f"with CV")
    return {
        "model": model, "verdict": verdict, "reasons": "; ".join(over + under + notes),
        "tuned_n_estimators": tuned, "train_recall_cv": round(tr_rec, 4),
        "val_recall_cv": round(va_rec, 4), "train_logloss_cv": round(tr_ll, 4),
        "val_logloss_cv": round(va_ll, 4), "val_logloss_min_at": k_min,
        "no_skill_logloss": round(baseline, 4), "test_recall": row["recall"],
        "test_recall_se": round(se, 4),
    }


# ---------------------------------------------------------------------------
# Permutation importance
# ---------------------------------------------------------------------------
def plot_permutation_importance(split, models, X_te, y_te, threshold, path,
                                seed, n_jobs, n_repeats):
    def recall_at_threshold(est, X, y):  # the primary metric, same cut-off
        prob = est.predict_proba(X)[:, 1]
        return recall_score(y, (prob >= threshold).astype(int), zero_division=0)

    scoring = {"recall": recall_at_threshold, "pr_auc": "average_precision"}
    titles = {"recall": "Drop in recall when shuffled",
              "pr_auc": "Drop in PR-AUC when shuffled"}
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    rows = []
    for r, model in enumerate(MODELS):
        res = permutation_importance(models[model], X_te, y_te, scoring=scoring,
                                     n_repeats=n_repeats, random_state=seed,
                                     n_jobs=n_jobs)
        for c, metric in enumerate(scoring):
            mu, sd = res[metric].importances_mean, res[metric].importances_std
            order = np.argsort(mu)
            ax = axes[r, c]
            ax.barh(np.array(FEATURES)[order], mu[order], xerr=sd[order],
                    color=COLORS[model], alpha=0.8, capsize=3)
            ax.axvline(0, color="k", lw=1)
            ax.set_title(f"{model}: {titles[metric].lower()}")
            ax.set_xlabel(f"{titles[metric]} (mean ± SD of {n_repeats} shuffles)")
            ax.set_ylabel("Feature")
            rows += [{"split": split, "model": model, "metric": metric,
                      "feature": f, "importance_mean": round(m, 5),
                      "importance_std": round(s, 5)}
                     for f, m, s in zip(FEATURES, mu, sd)]
    fig.suptitle(f"Permutation feature importance on the {split} test set",
                 fontsize=13)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return rows


# ---------------------------------------------------------------------------
# Model choice
# ---------------------------------------------------------------------------
def choose_model(results, diagnoses):
    results = results.copy()
    results["recall_se"] = np.sqrt(results["recall"] * (1 - results["recall"])
                                   / (results["tp"] + results["fn"]))
    agg = results.groupby("model").agg(
        test_recall=("recall", "mean"), recall_sd=("recall", "std"),
        cv_recall=("cv_recall", "mean"), precision=("precision", "mean"),
        specificity=("specificity", "mean"), roc_auc=("roc_auc", "mean"),
        pr_auc=("pr_auc", "mean"), fn=("fn", "sum"), se=("recall_se", "mean"))
    print("\nAverages across the three splits:")
    print(agg.round(3).to_string())

    ranked = agg.sort_values("test_recall", ascending=False)
    a, b = ranked.index[0], ranked.index[1]
    diff = ranked.loc[a, "test_recall"] - ranked.loc[b, "test_recall"]
    print(f"\nPrimary metric: recall (sensitivity). A missed diabetic is the "
          f"costliest error in screening.\nA single test set's recall has a "
          f"standard error of about {agg['se'].mean():.3f}, so small "
          f"differences are within sampling noise.")
    if diff >= TIE_MARGIN:
        choice = a
        print(f"\nCHOOSE {a}: its mean test recall {ranked.loc[a, 'test_recall']:.3f} "
              f"beats {b}'s {ranked.loc[b, 'test_recall']:.3f} by {diff:.3f}. "
              f"It missed {int(agg.loc[a, 'fn'])} diabetics across the three "
              f"test sets, against {int(agg.loc[b, 'fn'])} for {b}.")
    else:
        choice = agg["pr_auc"].idxmax()
        other = b if choice == a else a
        print(f"\nThe recall difference ({diff:.3f}) is below {TIE_MARGIN}, so "
              f"the models tie on the primary metric. The tie-break is PR-AUC, "
              f"which measures the whole recall/precision trade-off across all "
              f"thresholds. CHOOSE {choice}: PR-AUC "
              f"{agg.loc[choice, 'pr_auc']:.3f} vs "
              f"{agg.loc[other, 'pr_auc']:.3f} for {other}.")
    print(f"  Supporting figures for {choice}: CV recall "
          f"{agg.loc[choice, 'cv_recall']:.3f}, precision "
          f"{agg.loc[choice, 'precision']:.3f}, specificity "
          f"{agg.loc[choice, 'specificity']:.3f}, ROC-AUC "
          f"{agg.loc[choice, 'roc_auc']:.3f}, recall SD across splits "
          f"{agg.loc[choice, 'recall_sd']:.3f}.")

    verdicts = diagnoses[diagnoses["model"] == choice]["verdict"]
    if verdicts.isin(["over-fitting", "mixed signals"]).any():
        print(f"  Caution: {choice} shows over-fitting signs in "
              f"{verdicts.isin(['over-fitting', 'mixed signals']).sum()} of 3 "
              f"splits (see below).")
    # Pick the configuration by CV score, not test score, to avoid choosing on test data.
    best_row = results[results["model"] == choice].sort_values(
        "cv_f2", ascending=False).iloc[0]
    print(f"  Configuration to deploy: the one tuned on the {best_row['split']} "
          f"split (highest CV F2, {best_row['cv_f2']:.3f}):\n    "
          f"{json.loads(best_row['best_params'])}")
    return choice


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Evaluate the saved models.")
    p.add_argument("--data", default="diabetes_prepared.csv")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--cv", type=int, default=5, help="folds for learning curves")
    p.add_argument("--seed", type=int, default=42, help="same as train_models.py")
    p.add_argument("--n-repeats", type=int, default=30,
                   help="shuffles per feature for permutation importance")
    p.add_argument("--n-jobs", type=int, default=-1)
    args = p.parse_args()

    results_dir = Path(args.results_dir)
    out_dir = results_dir / "evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = pd.read_csv(results_dir / "model_results.csv")
    preds = pd.read_csv(results_dir / "test_predictions.csv")
    df = pd.read_csv(args.data)
    X, y = df[FEATURES].astype(float), df[TARGET].astype(int).to_numpy()

    diag_rows, perm_rows = [], []
    for split, res_split in results.sort_values(
            "train_pct", ascending=False).groupby("split", sort=False):
        tag = split.replace("/", "-")
        test_pct = int(res_split["test_pct"].iloc[0])
        threshold = float(res_split["threshold"].iloc[0])
        p_split = preds[preds["split"] == split]
        test_ids = p_split[p_split["model"] == MODELS[0]]["row_id"].to_numpy()
        X_tr, y_tr, X_te, y_te = reconstruct_split(X, y, test_pct, test_ids,
                                                   args.seed)
        print(f"=== {split} split: train {len(X_tr)}, test {len(X_te)} ===")

        models = {}
        for model in MODELS:
            row = res_split[res_split["model"] == model].iloc[0]
            models[model] = joblib.load(resolve_model_path(row["model_file"],
                                                           results_dir))
            stored = p_split[p_split["model"] == model].set_index("row_id")
            check_predictions(models[model], X_te,
                              stored.loc[test_ids, "y_prob"].to_numpy(),
                              f"{model} {split}")

        # Test-set figures
        plot_confusion(split, p_split, threshold,
                       out_dir / f"confusion_matrices_{tag}.png")
        plot_roc_pr(split, p_split, threshold,
                    out_dir / f"roc_pr_curves_{tag}.png")
        perm_rows += plot_permutation_importance(
            split, models, X_te, y_te, threshold,
            out_dir / f"permutation_importance_{tag}.png",
            args.seed, args.n_jobs, args.n_repeats)

        # Learning curves: cross-validated on the training split only
        cv = StratifiedKFold(n_splits=args.cv, shuffle=True,
                             random_state=args.seed)
        baseline = no_skill_logloss(y_tr)
        for model in MODELS:
            kind = "xgb" if model == "XGBoost" else "rf"
            tuned = int(models[model].get_params()["model__n_estimators"])
            checkpoints = make_checkpoints(tuned, kind)
            curves = learning_curves(models[model], X_tr, y_tr, kind,
                                     checkpoints, threshold, cv, args.n_jobs)
            plot_learning_curves(curves, checkpoints, tuned, model, split, kind,
                                 baseline, args.cv,
                                 out_dir / f"learning_curve_{model}_{tag}.png")
            row = res_split[res_split["model"] == model].iloc[0]
            d = diagnose(model, curves, checkpoints, tuned, baseline, row)
            d["split"] = split
            diag_rows.append(d)
            print(f"  {model:<12} {d['verdict'].upper()}: {d['reasons']}")
        print()

    diagnoses = pd.DataFrame(diag_rows)
    diagnoses.to_csv(out_dir / "fit_diagnosis.csv", index=False)
    pd.DataFrame(perm_rows).to_csv(out_dir / "permutation_importance.csv",
                                   index=False)

    print("Over-/under-fitting summary (rules: over-fitting if train-CV recall "
          f"gap > {OVERFIT_RECALL_GAP}, CV log-loss rising > {OVERFIT_LOSS_RISE} "
          f"past its minimum, or test recall more than "
          f"max({OVERFIT_TEST_DROP}, 2 SE) below CV recall; under-fitting if "
          f"training log-loss >= {UNDERFIT_LOSS_FRAC:.0%} of no-skill, or "
          f"training recall < {UNDERFIT_RECALL} with a small gap):")
    for model in MODELS:
        v = diagnoses[diagnoses["model"] == model]
        summary = ", ".join(f"{s}: {d}" for s, d in zip(v["split"], v["verdict"]))
        print(f"  {model:<12} {summary}")

    choose_model(results, diagnoses)
    print(f"\nFigures and tables saved to {out_dir.resolve()}")


if __name__ == "__main__":
    main()