#!/usr/bin/env python3
"""
train_models.py - train and tune Random Forest and XGBoost diabetes classifiers.

Input : diabetes_prepared.csv (from prepare_data.py; missing values are empty cells)
Output: results/model_results.csv      one row per split x model: test metrics,
                                       CV scores, best hyper-parameters (JSON)
        results/test_predictions.csv   one row per test patient per split x model
                                       (row_id = 0-based row in the prepared CSV)
        results/models/*.joblib        the fitted best pipeline for each split x model

Leakage control
  * The train/test split happens first. The test set is used once, at the end,
    to score the already-tuned model.
  * Missing values are handled inside the model pipeline:
      - Random Forest: SimpleImputer(median, add_indicator=True) is a pipeline
        step, so during cross-validation the medians are learned from the
        training folds only, and the final medians from the training split only.
      - XGBoost: missing values are handled natively; each tree learns a
        default branch direction from the training data it is fitted on.
    Nothing computed from test rows (or from validation folds) reaches training.
  * scale_pos_weight's search range comes from training labels only.

Usage:  pip install pandas numpy scipy scikit-learn xgboost joblib
        python train_models.py --data diabetes_prepared.csv
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             f1_score, fbeta_score, make_scorer,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
TARGET = "Outcome"
TEST_SIZES = [0.15, 0.25, 0.35]  # -> 85/15, 75/25, 65/35 stratified splits
THRESHOLD = 0.5                  # probability cut-off for a positive screen

# ---------------------------------------------------------------------------
# Choice of evaluation metric
# ---------------------------------------------------------------------------
# In screening, a false negative (a diabetic patient told they are fine) is
# far more costly than a false positive (a healthy patient sent for a cheap,
# non-invasive confirmatory test such as HbA1c or a repeat OGTT). Untreated
# diabetes silently damages eyes, kidneys, nerves and the heart. The metric
# that matters most is therefore RECALL (sensitivity): the share of truly
# diabetic patients the model flags.
#
# Recall cannot be used alone to choose hyper-parameters, because a model
# that flags everyone reaches recall = 1.0 while being useless. Models are
# therefore tuned on F2, the F-beta score with beta = 2. F2 weights recall
# four times as heavily as precision in its harmonic mean, so it rewards
# catching diabetics while still penalising a model that floods the clinic
# with false alarms. Recall is the headline number in the reported results;
# precision, specificity, F1, ROC-AUC and PR-AUC are reported alongside it so
# the trade-off stays visible.
METRIC_RATIONALE = """\
Evaluation metric: RECALL (sensitivity) is the primary metric.
  In diabetes screening a missed diabetic (false negative) goes untreated and
  develops complications. A false positive only costs a cheap confirmatory test.
Tuning objective: F2 score (F-beta with beta = 2).
  Optimising recall alone is degenerate: flagging every patient gives recall 1.0.
  F2 weights recall 4x more than precision, so it favours sensitive models
  without rewarding a classifier that flags everyone."""

F2_SCORER = make_scorer(fbeta_score, beta=2, zero_division=0)
CV_SCORING = {  # all are logged; the search refits on F2
    "f2": F2_SCORER,
    "recall": make_scorer(recall_score, zero_division=0),
    "precision": make_scorer(precision_score, zero_division=0),
    "roc_auc": "roc_auc",
}


# ---------------------------------------------------------------------------
# Models and search spaces
# ---------------------------------------------------------------------------
def build_models(y_train, seed):
    """Return {name: (pipeline, parameter distributions)}.

    Each model's n_jobs is 1; the parallelism is in the search instead, to
    avoid oversubscribing the CPU.
    """
    neg, pos = np.bincount(y_train, minlength=2)
    ratio = neg / max(pos, 1)  # from TRAINING labels only

    rf = Pipeline([
        # Median imputation plus missing-value indicator columns, fitted per
        # CV training fold. The indicators let the forest use "insulin was not
        # measured" as information.
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("model", RandomForestClassifier(random_state=seed, n_jobs=1)),
    ])
    rf_space = {
        "model__n_estimators": randint(200, 801),
        "model__max_depth": [None, 3, 4, 5, 6, 8, 10, 12],
        "model__min_samples_split": randint(2, 21),
        "model__min_samples_leaf": randint(1, 11),
        "model__max_features": ["sqrt", "log2", 0.5, 0.8],
        "model__class_weight": [None, "balanced", "balanced_subsample"],
        "model__max_samples": [None, 0.7, 0.85],
    }

    xgb = Pipeline([
        # No imputer: XGBoost routes NaN natively using split directions
        # learned from the data it is trained on, which is also leak-free.
        ("model", XGBClassifier(objective="binary:logistic",
                                eval_metric="logloss", tree_method="hist",
                                random_state=seed, n_jobs=1)),
    ])
    xgb_space = {
        "model__n_estimators": randint(100, 601),
        "model__learning_rate": loguniform(0.01, 0.3),
        "model__max_depth": randint(2, 8),
        "model__min_child_weight": randint(1, 11),
        "model__subsample": uniform(0.6, 0.4),         # 0.6 - 1.0
        "model__colsample_bytree": uniform(0.6, 0.4),  # 0.6 - 1.0
        "model__gamma": uniform(0, 5),
        "model__reg_lambda": loguniform(1e-2, 10),
        "model__reg_alpha": loguniform(1e-3, 1),
        # Up-weighting positives raises recall; the range spans 1 (no
        # weighting) to slightly above the training class ratio.
        "model__scale_pos_weight": uniform(1.0, max(ratio * 1.5 - 1.0, 0.5)),
    }
    return {"RandomForest": (rf, rf_space), "XGBoost": (xgb, xgb_space)}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def to_python(v):
    """Convert numpy scalars to plain Python so the params serialise to JSON."""
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    return v


def clean_params(params):
    """'model__max_depth' -> 'max_depth', with JSON-safe values."""
    return {k.split("__", 1)[-1]: to_python(v) for k, v in params.items()}


def test_metrics(y_true, y_prob, threshold):
    """All requested test-set metrics at the given probability threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return y_pred, {
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "f2": fbeta_score(y_true, y_pred, beta=2, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
        # Average precision: the standard step-wise estimate of the area
        # under the precision-recall curve.
        "pr_auc": average_precision_score(y_true, y_prob),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def load_data(path):
    df = pd.read_csv(path)  # empty cells -> NaN; row index = row_id
    missing_cols = set(FEATURES + [TARGET]) - set(df.columns)
    if missing_cols:
        raise ValueError(f"{path} is missing columns: {sorted(missing_cols)}")
    if df[TARGET].isna().any():
        raise ValueError("Outcome has missing labels; rerun prepare_data.py")
    X = df[FEATURES].astype(float)
    y = df[TARGET].astype(int).to_numpy()
    return X, y


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Train RF and XGBoost classifiers.")
    p.add_argument("--data", default="diabetes_prepared.csv")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--n-iter", type=int, default=50,
                   help="random-search candidates per model and split")
    p.add_argument("--cv", type=int, default=5, help="stratified CV folds")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-jobs", type=int, default=-1)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    model_dir = out_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    print(METRIC_RATIONALE, "\n")
    X, y = load_data(args.data)
    print(f"Loaded {len(X)} patients, {X.shape[1]} features, "
          f"prevalence {y.mean():.1%}, missing cells {int(X.isna().sum().sum())}\n")

    result_rows, pred_frames = [], []

    for test_size in TEST_SIZES:
        train_pct, test_pct = round((1 - test_size) * 100), round(test_size * 100)
        split = f"{train_pct}/{test_pct}"

        # 1) Split first. Stratify so both parts keep the class ratio.
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=args.seed)
        print(f"=== Split {split}: train {len(X_tr)}, test {len(X_te)} ===")

        cv = StratifiedKFold(n_splits=args.cv, shuffle=True,
                             random_state=args.seed)

        for name, (pipe, space) in build_models(y_tr, args.seed).items():
            # 2) Randomised search with CV on the TRAINING split only.
            #    Imputation is re-fitted inside every fold.
            search = RandomizedSearchCV(
                pipe, space, n_iter=args.n_iter, scoring=CV_SCORING,
                refit="f2", cv=cv, random_state=args.seed,
                n_jobs=args.n_jobs, error_score="raise")
            t0 = time.time()
            search.fit(X_tr, y_tr)
            seconds = time.time() - t0
            best, i = search.best_estimator_, search.best_index_
            cvr = search.cv_results_

            # 3) Touch the test set once, with the already-chosen model.
            y_prob = best.predict_proba(X_te)[:, 1]
            y_pred, m = test_metrics(y_te, y_prob, THRESHOLD)

            model_file = model_dir / f"{name}_{train_pct}-{test_pct}.joblib"
            joblib.dump(best, model_file)

            result_rows.append({
                "split": split, "train_pct": train_pct, "test_pct": test_pct,
                "model": name, "n_train": len(X_tr), "n_test": len(X_te),
                "test_prevalence": round(float(y_te.mean()), 4),  # PR-AUC baseline
                "threshold": THRESHOLD,
                **{k: (round(v, 4) if isinstance(v, float) else v)
                   for k, v in m.items()},
                "cv_f2": round(cvr["mean_test_f2"][i], 4),
                "cv_recall": round(cvr["mean_test_recall"][i], 4),
                "cv_precision": round(cvr["mean_test_precision"][i], 4),
                "cv_roc_auc": round(cvr["mean_test_roc_auc"][i], 4),
                "best_params": json.dumps(clean_params(search.best_params_),
                                          sort_keys=True),
                "model_file": str(model_file),
                "search_seconds": round(seconds, 1),
            })
            pred_frames.append(pd.DataFrame({
                "split": split, "model": name,
                "row_id": X_te.index,  # 0-based row in diabetes_prepared.csv
                "y_true": y_te, "y_prob": np.round(y_prob, 6), "y_pred": y_pred,
            }))
            print(f"  {name:<12} recall {m['recall']:.3f} | precision "
                  f"{m['precision']:.3f} | specificity {m['specificity']:.3f} | "
                  f"ROC-AUC {m['roc_auc']:.3f} | PR-AUC {m['pr_auc']:.3f} "
                  f"(CV F2 {search.best_score_:.3f}, {seconds:.0f}s)")
        print()

    results = pd.DataFrame(result_rows)
    preds = pd.concat(pred_frames, ignore_index=True)
    results.to_csv(out_dir / "model_results.csv", index=False)
    preds.to_csv(out_dir / "test_predictions.csv", index=False)

    cols = ["split", "model", "recall", "precision", "specificity", "f1",
            "roc_auc", "pr_auc", "fn"]
    print("Summary (primary metric: recall; fn = diabetics missed on the test set)")
    print(results[cols].to_string(index=False))
    best = results.sort_values(["recall", "pr_auc"], ascending=False).iloc[0]
    print(f"\nHighest test recall: {best['model']} on the {best['split']} split "
          f"({best['recall']:.3f}). Splits have different test sets, so "
          f"compare models within a split rather than across splits.")
    print(f"\nSaved {out_dir / 'model_results.csv'}, "
          f"{out_dir / 'test_predictions.csv'} and {len(results)} models in {model_dir}")


if __name__ == "__main__":
    main()