
#!/usr/bin/env python3
"""
Evaluate previously trained diabetes classification experiments.

Inputs:
    diabetes_prepared.csv
    diabetes_model_results.csv

Outputs:
    evaluation_results/
        confusion_matrices/
        learning_curves/
        roc_curves/
        precision_recall_curves/
        feature_importance/

Evaluation only:
    - No hyperparameter search.
    - Reuses saved best parameters.
    - Reconstructs original train/test partitions.
    - Fits preprocessing only on training data.
    - Uses training-only stratified cross-validation.
    - Uses saved test predictions for test-set curves and metrics.

Primary metric:
    Recall (Sensitivity)

Learning curves:
    Random Forest: number of trees.
    XGBoost: number of boosting rounds.

Both training and cross-validation validation curves are
generated for log-loss and recall.
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.model_selection import StratifiedKFold

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    recall_score,
    precision_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    log_loss,
    roc_curve,
    precision_recall_curve,
    auc
)

from sklearn.inspection import permutation_importance


warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

DATA_FILE = "diabetes_prepared.csv"

RESULTS_FILE = "diabetes_model_results.csv"

OUTPUT_DIR = Path("evaluation_results")

RANDOM_STATE = 42

MAX_CV_FOLDS = 5

# Number of complexity values evaluated in learning curves.
N_CURVE_POINTS = 10

# Primary metric used for model selection and curve analysis.
PRIMARY_METRIC = "recall"

# Permutation importance repetitions.
PERMUTATION_REPEATS = 20

# Threshold used for classification-based metrics.
CLASSIFICATION_THRESHOLD = 0.5

MODELS = [
    "Random Forest",
    "XGBoost"
]

TARGET_COLUMN = "Outcome / Target"

sns.set_theme(style="whitegrid")


# ============================================================
# OUTPUT DIRECTORIES
# ============================================================

DIRECTORIES = {
    "confusion": OUTPUT_DIR / "confusion_matrices",
    "learning": OUTPUT_DIR / "learning_curves",
    "roc": OUTPUT_DIR / "roc_curves",
    "pr": OUTPUT_DIR / "precision_recall_curves",
    "importance": OUTPUT_DIR / "feature_importance"
}


def create_directories():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for directory in DIRECTORIES.values():
        directory.mkdir(
            parents=True,
            exist_ok=True
        )


# ============================================================
# DATA LOADING
# ============================================================

def load_data():

    data = pd.read_csv(DATA_FILE)

    results = pd.read_csv(RESULTS_FILE)

    if TARGET_COLUMN not in data.columns:
        raise ValueError(
            f"Missing target column: {TARGET_COLUMN}"
        )

    X = data.drop(
        columns=[TARGET_COLUMN]
    )

    y = pd.to_numeric(
        data[TARGET_COLUMN],
        errors="coerce"
    )

    if y.isna().any():
        raise ValueError(
            "Missing target values found in prepared dataset."
        )

    X = X.apply(
        pd.to_numeric,
        errors="coerce"
    )

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    y = y.astype(int)

    required_columns = {
        "model",
        "train_ratio",
        "test_ratio",
        "best_parameters",
        "y_true",
        "y_pred",
        "y_probability",
        "train_indices",
        "test_indices"
    }

    missing_columns = (
        required_columns - set(results.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing columns in results CSV: {missing_columns}"
        )

    return X, y, results


# ============================================================
# MODEL CONSTRUCTION
# ============================================================

def create_pipeline(model_name, best_parameters):

    if model_name == "Random Forest":

        classifier = RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=1
        )

    elif model_name == "XGBoost":

        classifier = XGBClassifier(
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=1,
            verbosity=0
        )

    else:
        raise ValueError(
            f"Unknown model: {model_name}"
        )

    pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "classifier",
            classifier
        )
    ])

    # Reuse the parameters selected in train_models.py.
    # No new parameter search is performed.

    pipeline.set_params(
        **best_parameters
    )

    return pipeline


# ============================================================
# RESTORE ORIGINAL TRAIN/TEST PARTITIONS
# ============================================================

def restore_split(X, y, result):

    train_indices = json.loads(
        result["train_indices"]
    )

    test_indices = json.loads(
        result["test_indices"]
    )

    X_train = X.loc[train_indices]
    X_test = X.loc[test_indices]

    y_train = y.loc[train_indices]
    y_test = y.loc[test_indices]

    return (
        X_train,
        X_test,
        y_train,
        y_test
    )


# ============================================================
# LOAD SAVED TEST PREDICTIONS
# ============================================================

def load_saved_predictions(result):

    y_true = np.asarray(
        json.loads(result["y_true"]),
        dtype=int
    )

    y_pred = np.asarray(
        json.loads(result["y_pred"]),
        dtype=int
    )

    y_probability = np.asarray(
        json.loads(result["y_probability"]),
        dtype=float
    )

    if not (
        len(y_true)
        == len(y_pred)
        == len(y_probability)
    ):
        raise ValueError(
            "Saved prediction arrays have inconsistent lengths."
        )

    return (
        y_true,
        y_pred,
        y_probability
    )


# ============================================================
# CONFUSION MATRIX
# ============================================================

def plot_confusion_matrix(
    model_name,
    split_name,
    y_true,
    y_pred
):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[
            "Non-Diabetic (0)",
            "Diabetic (1)"
        ]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=False
    )

    ax.set_title(
        f"{model_name} Confusion Matrix\n{split_name} Split"
    )

    ax.set_xlabel(
        "Predicted Class"
    )

    ax.set_ylabel(
        "Actual Class"
    )

    fig.tight_layout()

    filename = (
        f"{model_name.replace(' ', '_').lower()}_"
        f"{split_name}_confusion_matrix.png"
    )

    fig.savefig(
        DIRECTORIES["confusion"] / filename,
        dpi=160
    )

    plt.close(fig)


# ============================================================
# ROC CURVE
# ============================================================

def plot_roc_curve(
    model_name,
    split_name,
    y_true,
    y_probability
):

    fpr, tpr, _ = roc_curve(
        y_true,
        y_probability
    )

    roc_auc = roc_auc_score(
        y_true,
        y_probability
    )

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    ax.plot(
        fpr,
        tpr,
        label=f"{model_name} (AUC = {roc_auc:.3f})",
        linewidth=2
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    ax.set_title(
        f"ROC Curve - {model_name}\n{split_name} Split"
    )

    ax.set_xlabel(
        "False Positive Rate"
    )

    ax.set_ylabel(
        "True Positive Rate (Recall)"
    )

    ax.legend(loc="lower right")

    fig.tight_layout()

    filename = (
        f"{model_name.replace(' ', '_').lower()}_"
        f"{split_name}_roc.png"
    )

    fig.savefig(
        DIRECTORIES["roc"] / filename,
        dpi=160
    )

    plt.close(fig)

    return roc_auc


# ============================================================
# PRECISION-RECALL CURVE
# ============================================================

def plot_pr_curve(
    model_name,
    split_name,
    y_true,
    y_probability
):

    precision, recall, _ = precision_recall_curve(
        y_true,
        y_probability
    )

    pr_auc = average_precision_score(
        y_true,
        y_probability
    )

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    ax.plot(
        recall,
        precision,
        label=f"{model_name} (AP = {pr_auc:.3f})",
        linewidth=2
    )

    baseline = np.mean(y_true)

    ax.axhline(
        baseline,
        linestyle="--",
        label=f"Positive class baseline = {baseline:.3f}"
    )

    ax.set_title(
        f"Precision-Recall Curve - {model_name}\n"
        f"{split_name} Split"
    )

    ax.set_xlabel(
        "Recall (Sensitivity)"
    )

    ax.set_ylabel(
        "Precision"
    )

    ax.legend(loc="best")

    fig.tight_layout()

    filename = (
        f"{model_name.replace(' ', '_').lower()}_"
        f"{split_name}_precision_recall.png"
    )

    fig.savefig(
        DIRECTORIES["pr"] / filename,
        dpi=160
    )

    plt.close(fig)

    return pr_auc


# ============================================================
# LEARNING / COMPLEXITY CURVES
# ============================================================

def get_complexity_values(
    model_name,
    best_parameters
):

    max_estimators = int(
        best_parameters.get(
            "classifier__n_estimators",
            200
        )
    )

    # Evaluate increasing numbers of trees or boosting rounds.
    # The best saved hyperparameters remain fixed except for
    # n_estimators, which is varied for diagnostic purposes.

    minimum = min(
        10,
        max_estimators
    )

    values = np.linspace(
        minimum,
        max_estimators,
        N_CURVE_POINTS
    )

    values = np.unique(
        np.maximum(
            1,
            values.astype(int)
        )
    )

    return values


def calculate_binary_metrics(
    model,
    X_data,
    y_data
):

    probabilities = model.predict_proba(
        X_data
    )[:, 1]

    predictions = (
        probabilities >= CLASSIFICATION_THRESHOLD
    ).astype(int)

    return {
        "recall": recall_score(
            y_data,
            predictions,
            zero_division=0
        ),

        "log_loss": log_loss(
            y_data,
            probabilities,
            labels=[0, 1]
        )
    }


def generate_learning_curves(
    model_name,
    split_name,
    X_train,
    y_train,
    best_parameters
):

    complexity_values = get_complexity_values(
        model_name,
        best_parameters
    )

    # Stratified CV is restricted to the outer training set.
    # The outer test partition is never used here.

    minority_count = int(
        y_train.value_counts().min()
    )

    cv_folds = min(
        MAX_CV_FOLDS,
        minority_count
    )

    if cv_folds < 2:
        raise ValueError(
            "Not enough minority-class training samples for CV."
        )

    cv = StratifiedKFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    curve_results = {
        "complexity": [],
        "train_log_loss": [],
        "validation_log_loss": [],
        "train_recall": [],
        "validation_recall": []
    }

    print(
        f"\nGenerating learning curves: "
        f"{model_name}, {split_name}"
    )

    for n_estimators in complexity_values:

        fold_train_logloss = []
        fold_val_logloss = []

        fold_train_recall = []
        fold_val_recall = []

        for fold_train_idx, fold_val_idx in cv.split(
            X_train,
            y_train
        ):

            X_fold_train = X_train.iloc[
                fold_train_idx
            ]

            X_fold_val = X_train.iloc[
                fold_val_idx
            ]

            y_fold_train = y_train.iloc[
                fold_train_idx
            ]

            y_fold_val = y_train.iloc[
                fold_val_idx
            ]

            # Recreate the pipeline with saved parameters.
            # Only the number of trees/rounds changes.

            parameters = best_parameters.copy()

            parameters[
                "classifier__n_estimators"
            ] = int(n_estimators)

            fold_model = create_pipeline(
                model_name,
                parameters
            )

            # Fit only on the current CV training fold.
            fold_model.fit(
                X_fold_train,
                y_fold_train
            )

            train_metrics = calculate_binary_metrics(
                fold_model,
                X_fold_train,
                y_fold_train
            )

            validation_metrics = calculate_binary_metrics(
                fold_model,
                X_fold_val,
                y_fold_val
            )

            fold_train_logloss.append(
                train_metrics["log_loss"]
            )

            fold_val_logloss.append(
                validation_metrics["log_loss"]
            )

            fold_train_recall.append(
                train_metrics["recall"]
            )

            fold_val_recall.append(
                validation_metrics["recall"]
            )

        curve_results["complexity"].append(
            int(n_estimators)
        )

        curve_results["train_log_loss"].append(
            np.mean(fold_train_logloss)
        )

        curve_results["validation_log_loss"].append(
            np.mean(fold_val_logloss)
        )

        curve_results["train_recall"].append(
            np.mean(fold_train_recall)
        )

        curve_results["validation_recall"].append(
            np.mean(fold_val_recall)
        )

        print(
            f"  {n_estimators} estimators completed"
        )

    # --------------------------------------------------------
    # SAVE CURVE DATA
    # --------------------------------------------------------

    curve_df = pd.DataFrame(
        curve_results
    )

    curve_filename = (
        f"{model_name.replace(' ', '_').lower()}_"
        f"{split_name}_learning_curve_data.csv"
    )

    curve_df.to_csv(
        DIRECTORIES["learning"] / curve_filename,
        index=False
    )

    # --------------------------------------------------------
    # PLOT 1: LOG-LOSS
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.plot(
        curve_results["complexity"],
        curve_results["train_log_loss"],
        marker="o",
        label="Training Log-Loss"
    )

    ax.plot(
        curve_results["complexity"],
        curve_results["validation_log_loss"],
        marker="s",
        label="Cross-Validated Validation Log-Loss"
    )

    ax.set_title(
        f"{model_name}: Training and Validation Log-Loss\n"
        f"{split_name} Split"
    )

    ax.set_xlabel(
        "Number of Trees" if model_name == "Random Forest"
        else "Number of Boosting Rounds"
    )

    ax.set_ylabel(
        "Log-Loss (Lower is Better)"
    )

    ax.legend()

    fig.tight_layout()

    filename = (
        f"{model_name.replace(' ', '_').lower()}_"
        f"{split_name}_log_loss_curve.png"
    )

    fig.savefig(
        DIRECTORIES["learning"] / filename,
        dpi=160
    )

    plt.close(fig)

    # --------------------------------------------------------
    # PLOT 2: RECALL
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.plot(
        curve_results["complexity"],
        curve_results["train_recall"],
        marker="o",
        label="Training Recall"
    )

    ax.plot(
        curve_results["complexity"],
        curve_results["validation_recall"],
        marker="s",
        label="Cross-Validated Validation Recall"
    )

    ax.set_title(
        f"{model_name}: Training and Validation Recall\n"
        f"{split_name} Split"
    )

    ax.set_xlabel(
        "Number of Trees" if model_name == "Random Forest"
        else "Number of Boosting Rounds"
    )

    ax.set_ylabel(
        "Recall (Higher is Better)"
    )

    ax.set_ylim(
        0,
        1.05
    )

    ax.legend()

    fig.tight_layout()

    filename = (
        f"{model_name.replace(' ', '_').lower()}_"
        f"{split_name}_recall_curve.png"
    )

    fig.savefig(
        DIRECTORIES["learning"] / filename,
        dpi=160
    )

    plt.close(fig)

    return curve_results


# ============================================================
# PERMUTATION FEATURE IMPORTANCE
# ============================================================

def generate_permutation_importance(
    model,
    model_name,
    split_name,
    X_test,
    y_test
):

    print(
        f"\nCalculating permutation importance: "
        f"{model_name}, {split_name}"
    )

    # Permutation importance uses the held-out test set only
    # for final explanatory evaluation.
    #
    # It does not fit or tune the model.
    #
    # Recall is used because it is the primary metric.

    importance = permutation_importance(
        estimator=model,
        X=X_test,
        y=y_test,
        scoring="recall",
        n_repeats=PERMUTATION_REPEATS,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    importance_df = pd.DataFrame({
        "feature": X_test.columns,
        "importance_mean": importance.importances_mean,
        "importance_std": importance.importances_std
    })

    importance_df = importance_df.sort_values(
        by="importance_mean",
        ascending=False
    )

    # Save numerical importance values.
    csv_filename = (
        f"{model_name.replace(' ', '_').lower()}_"
        f"{split_name}_permutation_importance.csv"
    )

    importance_df.to_csv(
        DIRECTORIES["importance"] / csv_filename,
        index=False
    )

    # Plot.
    fig, ax = plt.subplots(
        figsize=(10, 7)
    )

    plot_data = importance_df.sort_values(
        "importance_mean",
        ascending=True
    )

    ax.barh(
        plot_data["feature"],
        plot_data["importance_mean"],
        xerr=plot_data["importance_std"],
        capsize=3
    )

    ax.axvline(
        0,
        linestyle="--",
        linewidth=1
    )

    ax.set_title(
        f"Permutation Feature Importance - {model_name}\n"
        f"{split_name} Split"
    )

    ax.set_xlabel(
        "Mean Decrease in Recall After Permutation"
    )

    ax.set_ylabel(
        "Feature"
    )

    fig.tight_layout()

    filename = (
        f"{model_name.replace(' ', '_').lower()}_"
        f"{split_name}_permutation_importance.png"
    )

    fig.savefig(
        DIRECTORIES["importance"] / filename,
        dpi=160
    )

    plt.close(fig)

    return importance_df


# ============================================================
# OVERFITTING / UNDERFITTING DIAGNOSIS
# ============================================================

def diagnose_fit(curves):

    train_recall = curves["train_recall"][-1]

    val_recall = curves["validation_recall"][-1]

    train_loss = curves["train_log_loss"][-1]

    val_loss = curves["validation_log_loss"][-1]

    recall_gap = train_recall - val_recall

    loss_gap = val_loss - train_loss

    # These are diagnostic heuristics, not formal statistical tests.
    #
    # A large train/validation gap suggests overfitting.
    # Low recall on both sets suggests underfitting.
    # Thresholds should be interpreted in the context of the dataset.

    if (
        recall_gap > 0.12
        and loss_gap > 0.15
    ):

        diagnosis = "OVERFITTING"

        explanation = (
            "Training performance is substantially better "
            "than cross-validated validation performance."
        )

    elif (
        train_recall < 0.70
        and val_recall < 0.70
    ):

        diagnosis = "POSSIBLE UNDERFITTING"

        explanation = (
            "Both training and validation recall are low, "
            "suggesting the model may not capture the "
            "underlying patterns adequately."
        )

    elif (
        recall_gap > 0.12
    ):

        diagnosis = "POSSIBLE OVERFITTING"

        explanation = (
            "There is a substantial recall gap between "
            "training and validation."
        )

    elif (
        train_recall >= 0.70
        and val_recall >= 0.70
        and abs(recall_gap) <= 0.08
    ):

        diagnosis = "REASONABLY GENERALIZING"

        explanation = (
            "Training and validation recall are reasonably "
            "close, with both showing acceptable performance."
        )

    else:

        diagnosis = "INCONCLUSIVE / MODERATE FIT"

        explanation = (
            "The performance gap does not clearly indicate "
            "overfitting or underfitting."
        )

    return {
        "diagnosis": diagnosis,
        "explanation": explanation,
        "train_recall": train_recall,
        "validation_recall": val_recall,
        "train_log_loss": train_loss,
        "validation_log_loss": val_loss,
        "recall_gap": recall_gap,
        "log_loss_gap": loss_gap
    }


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():

    print("=" * 70)

    print("DIABETES MODEL EVALUATION")

    print("=" * 70)

    print(
        "\nPrimary metric: Recall (Sensitivity)"
    )

    print(
        "Reason: Diabetes screening prioritizes identifying "
        "actual diabetic patients and minimizing false negatives."
    )

    print(
        "\nNo hyperparameter tuning will be performed."
    )

    create_directories()

    X, y, results = load_data()

    evaluation_rows = []

    diagnoses = []

    # --------------------------------------------------------
    # PROCESS EACH SAVED EXPERIMENT
    # --------------------------------------------------------

    for _, result in results.iterrows():

        model_name = result["model"]

        train_ratio = float(
            result["train_ratio"]
        )

        test_ratio = float(
            result["test_ratio"]
        )

        split_name = (
            f"{int(train_ratio * 100)}_"
            f"{int(test_ratio * 100)}"
        )

        print("\n")
        print("=" * 70)

        print(
            f"MODEL: {model_name}"
        )

        print(
            f"SPLIT: {split_name}"
        )

        print("=" * 70)

        # Restore original partitions.
        (
            X_train,
            X_test,
            y_train,
            y_test
        ) = restore_split(
            X,
            y,
            result
        )

        # Recover best parameters from previous training.
        best_parameters = json.loads(
            result["best_parameters"]
        )

        # Load saved test predictions.
        (
            saved_y_true,
            saved_y_pred,
            saved_y_probability
        ) = load_saved_predictions(
            result
        )

        # Ensure saved predictions correspond to the restored
        # test partition.
        if not np.array_equal(
            y_test.to_numpy(),
            saved_y_true
        ):
            raise ValueError(
                f"Saved test labels do not match restored "
                f"test partition for {model_name}, {split_name}."
            )

        # ----------------------------------------------------
        # RECONSTRUCT FIXED MODEL
        # ----------------------------------------------------

        final_model = create_pipeline(
            model_name,
            best_parameters
        )

        # Refit using the original training data.
        # This is not hyperparameter tuning.
        # The held-out test data is not passed to fit().
        final_model.fit(
            X_train,
            y_train
        )

        # ----------------------------------------------------
        # TEST METRICS
        # ----------------------------------------------------

        tn, fp, fn, tp = confusion_matrix(
            saved_y_true,
            saved_y_pred,
            labels=[0, 1]
        ).ravel()

        recall = recall_score(
            saved_y_true,
            saved_y_pred,
            zero_division=0
        )

        precision = precision_score(
            saved_y_true,
            saved_y_pred,
            zero_division=0
        )

        specificity = (
            tn / (tn + fp)
            if (tn + fp) > 0
            else 0
        )

        f1 = f1_score(
            saved_y_true,
            saved_y_pred,
            zero_division=0
        )

        roc_auc = roc_auc_score(
            saved_y_true,
            saved_y_probability
        )

        pr_auc = average_precision_score(
            saved_y_true,
            saved_y_probability
        )

        print("\nTEST SET METRICS")

        print(f"Recall:       {recall:.4f}")
        print(f"Precision:    {precision:.4f}")
        print(f"Specificity:  {specificity:.4f}")
        print(f"F1:           {f1:.4f}")
        print(f"ROC-AUC:      {roc_auc:.4f}")
        print(f"PR-AUC:       {pr_auc:.4f}")

        print("\nConfusion Matrix Counts")

        print(f"TN: {tn}")
        print(f"FP: {fp}")
        print(f"FN: {fn}")
        print(f"TP: {tp}")

        # ----------------------------------------------------
        # CONFUSION MATRIX
        # ----------------------------------------------------

        plot_confusion_matrix(
            model_name,
            split_name,
            saved_y_true,
            saved_y_pred
        )

        # ----------------------------------------------------
        # ROC CURVE
        # ----------------------------------------------------

        plot_roc_curve(
            model_name,
            split_name,
            saved_y_true,
            saved_y_probability
        )

        # ----------------------------------------------------
        # PRECISION-RECALL CURVE
        # ----------------------------------------------------

        plot_pr_curve(
            model_name,
            split_name,
            saved_y_true,
            saved_y_probability
        )

        # ----------------------------------------------------
        # TRAINING / VALIDATION CURVES
        # ----------------------------------------------------

        curves = generate_learning_curves(
            model_name,
            split_name,
            X_train,
            y_train,
            best_parameters
        )

        # ----------------------------------------------------
        # OVERFITTING / UNDERFITTING DIAGNOSIS
        # ----------------------------------------------------

        fit_diagnosis = diagnose_fit(
            curves
        )

        print("\nMODEL FIT DIAGNOSIS")

        print(
            fit_diagnosis["diagnosis"]
        )

        print(
            fit_diagnosis["explanation"]
        )

        print(
            f"Training recall: "
            f"{fit_diagnosis['train_recall']:.4f}"
        )

        print(
            f"CV validation recall: "
            f"{fit_diagnosis['validation_recall']:.4f}"
        )

        print(
            f"Training log-loss: "
            f"{fit_diagnosis['train_log_loss']:.4f}"
        )

        print(
            f"CV validation log-loss: "
            f"{fit_diagnosis['validation_log_loss']:.4f}"
        )

        # ----------------------------------------------------
        # PERMUTATION FEATURE IMPORTANCE
        # ----------------------------------------------------

        importance_df = generate_permutation_importance(
            final_model,
            model_name,
            split_name,
            X_test,
            y_test
        )

        print("\nTOP 5 IMPORTANT FEATURES")

        print(
            importance_df.head(5).to_string(
                index=False
            )
        )

        # ----------------------------------------------------
        # SAVE EVALUATION SUMMARY
        # ----------------------------------------------------

        evaluation_rows.append({

            "model": model_name,

            "train_ratio": train_ratio,

            "test_ratio": test_ratio,

            "recall": recall,

            "precision": precision,

            "specificity": specificity,

            "f1": f1,

            "roc_auc": roc_auc,

            "pr_auc": pr_auc,

            "tn": int(tn),

            "fp": int(fp),

            "fn": int(fn),

            "tp": int(tp),

            "training_recall": fit_diagnosis[
                "train_recall"
            ],

            "cv_validation_recall": fit_diagnosis[
                "validation_recall"
            ],

            "training_log_loss": fit_diagnosis[
                "train_log_loss"
            ],

            "cv_validation_log_loss": fit_diagnosis[
                "validation_log_loss"
            ],

            "recall_gap": fit_diagnosis[
                "recall_gap"
            ],

            "log_loss_gap": fit_diagnosis[
                "log_loss_gap"
            ],

            "fit_diagnosis": fit_diagnosis[
                "diagnosis"
            ]
        })

        diagnoses.append({
            "model": model_name,
            "split": split_name,
            **fit_diagnosis
        })

    # ========================================================
    # FINAL COMPARISON
    # ========================================================

    evaluation_df = pd.DataFrame(
        evaluation_rows
    )

    diagnosis_df = pd.DataFrame(
        diagnoses
    )

    evaluation_df.to_csv(
        OUTPUT_DIR / "final_evaluation_results.csv",
        index=False
    )

    diagnosis_df.to_csv(
        OUTPUT_DIR / "fit_diagnosis.csv",
        index=False
    )

    print("\n")
    print("=" * 70)

    print("FINAL MODEL COMPARISON")

    print("=" * 70)

    summary = (
        evaluation_df.groupby("model")[
            [
                "recall",
                "precision",
                "specificity",
                "f1",
                "roc_auc",
                "pr_auc"
            ]
        ]
        .mean()
        .sort_values(
            by="recall",
            ascending=False
        )
    )

    print(
        summary.round(4).to_string()
    )

    # --------------------------------------------------------
    # CHOOSE MODEL
    # --------------------------------------------------------

    # Recall is the primary selection metric.
    # PR-AUC is the first tie-breaker, followed by specificity.
    #
    # These are averages across the three test splits.

    best_model_name = (
        summary.sort_values(
            by=[
                "recall",
                "pr_auc",
                "specificity"
            ],
            ascending=False
        ).index[0]
    )

    best_metrics = summary.loc[
        best_model_name
    ]

    other_model_name = next(
        name for name in MODELS
        if name != best_model_name
    )

    other_metrics = summary.loc[
        other_model_name
    ]

    recall_difference = (
        best_metrics["recall"]
        - other_metrics["recall"]
    )

    print("\n")
    print("=" * 70)

    print("FINAL RECOMMENDATION")

    print("=" * 70)

    print(
        f"\nRecommended model: {best_model_name}"
    )

    print(
        f"Average recall: {best_metrics['recall']:.4f}"
    )

    print(
        f"Average precision: {best_metrics['precision']:.4f}"
    )

    print(
        f"Average specificity: {best_metrics['specificity']:.4f}"
    )

    print(
        f"Average F1: {best_metrics['f1']:.4f}"
    )

    print(
        f"Average ROC-AUC: {best_metrics['roc_auc']:.4f}"
    )

    print(
        f"Average PR-AUC: {best_metrics['pr_auc']:.4f}"
    )

    print(
        f"\nRecall difference compared with "
        f"{other_model_name}: {recall_difference:+.4f}"
    )

    print(
        "\nREASON FOR SELECTION:"
    )

    print(
        f"{best_model_name} achieved the strongest "
        "average recall across the three test splits, "
        "with PR-AUC and specificity used as tie-breakers."
    )

    if abs(recall_difference) < 0.02:

        print(
            "\nThe recall difference is small. "
            "Treat the models as broadly comparable and "
            "consider precision, specificity, stability "
            "and computational cost before deployment."
        )

    # --------------------------------------------------------
    # FIT DIAGNOSIS SUMMARY
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)

    print("OVERFITTING / UNDERFITTING SUMMARY")

    print("=" * 70)

    for model_name in MODELS:

        model_diagnoses = diagnosis_df[
            diagnosis_df["model"] == model_name
        ]

        print(f"\n{model_name}")

        print(
            model_diagnoses[
                [
                    "split",
                    "diagnosis",
                    "train_recall",
                    "validation_recall",
                    "recall_gap"
                ]
            ].to_string(index=False)
        )

        overfit_count = model_diagnoses[
            "diagnosis"
        ].str.contains(
            "OVERFITTING"
        ).sum()

        underfit_count = model_diagnoses[
            "diagnosis"
        ].str.contains(
            "UNDERFITTING"
        ).sum()

        print(
            f"\nOverfitting indications: {overfit_count}/3"
        )

        print(
            f"Underfitting indications: {underfit_count}/3"
        )

    # --------------------------------------------------------
    # OUTPUT SUMMARY
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)

    print("EVALUATION COMPLETED")

    print("=" * 70)

    print("\nGenerated output directories:")

    for name, directory in DIRECTORIES.items():

        print(
            f"{name}: {directory.resolve()}"
        )

    print("\nSummary files:")

    print(
        (OUTPUT_DIR / "final_evaluation_results.csv").resolve()
    )

    print(
        (OUTPUT_DIR / "fit_diagnosis.csv").resolve()
    )

    print(
        "\nNo additional hyperparameter tuning was performed."
    )


if __name__ == "__main__":
    main()
