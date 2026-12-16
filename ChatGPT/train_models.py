
#!/usr/bin/env python3
"""
Train and evaluate Random Forest and XGBoost classifiers
for diabetes prediction.

Train/test splits:
    85/15
    75/25
    65/35

Primary selection metric:
    Recall (Sensitivity)

Outputs:
    diabetes_model_results.csv

The CSV contains:
    - Evaluation metrics
    - Best hyperparameters
    - Actual test labels
    - Predicted test labels
    - Predicted positive-class probabilities
    - Original test row indices
    - Feature column names

No test-set information is used for:
    - Imputation
    - Hyperparameter tuning
    - Cross-validation
    - Model selection
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from scipy.stats import randint, uniform, loguniform

from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    RandomizedSearchCV
)

from sklearn.metrics import (
    recall_score,
    precision_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from xgboost import XGBClassifier


warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "diabetes_prepared.csv"

OUTPUT_FILE = "diabetes_model_results.csv"

RANDOM_STATE = 42

N_ITER = 20

MAX_CV_FOLDS = 5

# Recall is the primary metric because this is a medical
# screening task. False negatives represent diabetic patients
# incorrectly classified as negative.
#
# Higher recall reduces the number of missed diabetic patients.
# Precision, specificity, F1, ROC-AUC and PR-AUC are also
# reported to understand the trade-offs.

PRIMARY_METRIC = "recall"

SPLITS = [
    (0.85, 0.15),
    (0.75, 0.25),
    (0.65, 0.35)
]

TARGET_COLUMN = "Outcome / Target"


# ============================================================
# HYPERPARAMETER SEARCH SPACES
# ============================================================

RF_PARAMETERS = {
    "classifier__n_estimators": randint(200, 1000),

    "classifier__max_depth": [
        None, 5, 10, 15, 20, 30
    ],

    "classifier__min_samples_split": randint(2, 15),

    "classifier__min_samples_leaf": randint(1, 10),

    "classifier__max_features": [
        "sqrt", "log2", None
    ],

    "classifier__class_weight": [
        None, "balanced", "balanced_subsample"
    ],

    "classifier__bootstrap": [
        True, False
    ]
}


XGB_PARAMETERS = {
    "classifier__n_estimators": randint(100, 600),

    "classifier__max_depth": randint(2, 8),

    "classifier__learning_rate": loguniform(0.01, 0.3),

    "classifier__subsample": uniform(0.7, 0.3),

    "classifier__colsample_bytree": uniform(0.7, 0.3),

    "classifier__min_child_weight": randint(1, 8),

    "classifier__gamma": uniform(0, 3),

    "classifier__reg_lambda": loguniform(0.1, 10)
}


# ============================================================
# DATA LOADING
# ============================================================

def load_dataset():

    path = Path(INPUT_FILE)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path.resolve()}"
        )

    data = pd.read_csv(path)

    if TARGET_COLUMN not in data.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' not found."
        )

    # All columns except the final target are predictors.
    X = data.drop(columns=[TARGET_COLUMN]).copy()

    y = pd.to_numeric(
        data[TARGET_COLUMN],
        errors="coerce"
    )

    # Supervised learning requires a known target.
    # Do not invent labels for missing target values.
    if y.isna().any():
        raise ValueError(
            f"Found {y.isna().sum()} missing target labels. "
            "Resolve these before training."
        )

    if not set(y.unique()).issubset({0, 1}):
        raise ValueError(
            "Target must contain only binary labels 0 and 1."
        )

    if len(y.unique()) != 2:
        raise ValueError(
            "Both target classes must be present."
        )

    # Ensure every predictor is numeric.
    for column in X.columns:

        X[column] = pd.to_numeric(
            X[column],
            errors="coerce"
        )

    # Replace infinite values with missing values.
    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    y = y.astype(int)

    print("\nDataset loaded successfully")

    print(f"Total samples: {len(data)}")
    print(f"Features: {X.shape[1]}")

    print("\nClass distribution:")

    print(
        y.value_counts().sort_index()
    )

    print("\nMissing values per feature:")

    print(
        X.isna().sum()
    )

    return X, y


# ============================================================
# MODEL PIPELINES
# ============================================================

def create_models():

    # Imputation is inside each pipeline.
    # During cross-validation, the imputer is fitted separately
    # on each CV training fold.
    #
    # During final evaluation, it is fitted on the complete
    # outer training set only.
    #
    # The outer test set never participates in imputation.

    rf_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),

        (
            "classifier",
            RandomForestClassifier(
                random_state=RANDOM_STATE,
                n_jobs=1
            )
        )
    ])

    xgb_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),

        (
            "classifier",
            XGBClassifier(
                random_state=RANDOM_STATE,
                eval_metric="logloss",
                tree_method="hist",
                n_jobs=1,
                verbosity=0
            )
        )
    ])

    return {
        "Random Forest": (
            rf_pipeline,
            RF_PARAMETERS
        ),

        "XGBoost": (
            xgb_pipeline,
            XGB_PARAMETERS
        )
    }


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(
    model,
    X_test,
    y_test
):

    # Predictions.
    y_pred = model.predict(X_test)

    # Probability of the positive class.
    y_prob = model.predict_proba(X_test)[:, 1]

    # Confusion matrix:
    # TN = True Negative
    # FP = False Positive
    # FN = False Negative
    # TP = True Positive

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    ).ravel()

    # Recall: proportion of diabetic patients correctly detected.
    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    # Precision: proportion of positive predictions that are correct.
    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    # Specificity: proportion of non-diabetic patients correctly identified.
    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    # F1: harmonic mean of precision and recall.
    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    # ROC-AUC measures ranking performance across thresholds.
    roc_auc = roc_auc_score(
        y_test,
        y_prob
    )

    # PR-AUC is represented by average precision.
    # Particularly useful when the positive class is less common.
    pr_auc = average_precision_score(
        y_test,
        y_prob
    )

    return {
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
        "y_true": y_test.astype(int).tolist(),
        "y_pred": np.asarray(y_pred).astype(int).tolist(),
        "y_probability": np.asarray(y_prob).astype(float).tolist()
    }


# ============================================================
# RANDOMIZED HYPERPARAMETER SEARCH
# ============================================================

def tune_model(
    pipeline,
    parameter_space,
    X_train,
    y_train,
    model_name
):

    # The number of folds cannot exceed the number of samples
    # available in the minority class in the training set.

    minority_count = int(
        y_train.value_counts().min()
    )

    cv_folds = min(
        MAX_CV_FOLDS,
        minority_count
    )

    if cv_folds < 2:
        raise ValueError(
            "Insufficient minority-class samples for stratified CV."
        )

    cv = StratifiedKFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=parameter_space,
        n_iter=N_ITER,

        # Recall is used to select hyperparameters.
        scoring=PRIMARY_METRIC,

        cv=cv,
        refit=True,

        random_state=RANDOM_STATE,

        # Parallelize searches, while individual estimators
        # use one worker to avoid excessive CPU contention.
        n_jobs=-1,

        verbose=1,
        error_score="raise",
        return_train_score=False
    )

    print(f"\nTuning {model_name}")
    print(f"Cross-validation folds: {cv_folds}")
    print(f"Randomized search iterations: {N_ITER}")
    print("Selection metric: Recall")

    # Only the outer training set is supplied here.
    search.fit(
        X_train,
        y_train
    )

    print(
        f"\nBest CV Recall: "
        f"{search.best_score_:.4f}"
    )

    print("\nBest parameters:")

    print(
        search.best_params_
    )

    return search


# ============================================================
# MAIN TRAINING WORKFLOW
# ============================================================

def main():

    print("=" * 65)
    print("DIABETES CLASSIFICATION: MODEL TRAINING")
    print("=" * 65)

    print(
        "\nPrimary evaluation metric: RECALL (SENSITIVITY)"
    )

    print(
        "Reason: In diabetes screening, false negatives "
        "mean diabetic patients are missed. "
        "Recall measures the proportion of actual diabetic "
        "patients correctly identified."
    )

    print(
        "\nRandomizedSearchCV optimizes recall using "
        "training-only stratified cross-validation."
    )

    # Load dataset.
    X, y = load_dataset()

    models = create_models()

    all_results = []

    # Preserve the original DataFrame index as the row identifier.
    original_indices = X.index.to_numpy()

    # --------------------------------------------------------
    # PROCESS EACH TRAIN/TEST SPLIT
    # --------------------------------------------------------

    for train_ratio, test_ratio in SPLITS:

        print("\n")
        print("=" * 65)

        print(
            f"TRAIN/TEST SPLIT: "
            f"{train_ratio:.0%}/{test_ratio:.0%}"
        )

        print("=" * 65)

        # Stratified split preserves class proportions.
        #
        # Test data is separated before preprocessing or tuning.

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_ratio,
            random_state=RANDOM_STATE,
            stratify=y
        )

        train_indices = original_indices[
            X.index.get_indexer(X_train.index)
        ]

        test_indices = original_indices[
            X.index.get_indexer(X_test.index)
        ]

        print(f"\nTraining samples: {len(X_train)}")
        print(f"Testing samples: {len(X_test)}")

        print("\nTraining class distribution:")

        print(
            y_train.value_counts().sort_index()
        )

        print("\nTesting class distribution:")

        print(
            y_test.value_counts().sort_index()
        )

        # ----------------------------------------------------
        # TRAIN BOTH CLASSIFIERS
        # ----------------------------------------------------

        for model_name, (
            pipeline,
            parameter_space
        ) in models.items():

            print("\n")
            print("-" * 65)

            print(
                f"MODEL: {model_name}"
            )

            print("-" * 65)

            # Each split/model combination receives its own
            # independent randomized search and fitted pipeline.

            search = tune_model(
                pipeline=pipeline,
                parameter_space=parameter_space,
                X_train=X_train,
                y_train=y_train,
                model_name=model_name
            )

            # RandomizedSearchCV refits the best pipeline using
            # the entire outer training set.
            best_model = search.best_estimator_

            # The test set is used only here for final evaluation.
            metrics = evaluate_model(
                best_model,
                X_test,
                y_test
            )

            # ------------------------------------------------
            # PRINT TEST METRICS
            # ------------------------------------------------

            print("\nTEST SET RESULTS")

            print(
                f"Recall (Primary): "
                f"{metrics['recall']:.4f}"
            )

            print(
                f"Precision:        "
                f"{metrics['precision']:.4f}"
            )

            print(
                f"Specificity:      "
                f"{metrics['specificity']:.4f}"
            )

            print(
                f"F1 Score:         "
                f"{metrics['f1']:.4f}"
            )

            print(
                f"ROC-AUC:          "
                f"{metrics['roc_auc']:.4f}"
            )

            print(
                f"PR-AUC:           "
                f"{metrics['pr_auc']:.4f}"
            )

            print("\nConfusion Matrix:")

            print(
                f"True Negatives:  {metrics['tn']}"
            )

            print(
                f"False Positives: {metrics['fp']}"
            )

            print(
                f"False Negatives: {metrics['fn']}"
            )

            print(
                f"True Positives:  {metrics['tp']}"
            )

            # ------------------------------------------------
            # STORE RESULTS
            # ------------------------------------------------

            result = {

                "model": model_name,

                "train_ratio": train_ratio,

                "test_ratio": test_ratio,

                "train_samples": len(X_train),

                "test_samples": len(X_test),

                "cv_folds": min(
                    MAX_CV_FOLDS,
                    int(y_train.value_counts().min())
                ),

                "primary_metric": PRIMARY_METRIC,

                "best_cv_recall": search.best_score_,

                "recall": metrics["recall"],

                "precision": metrics["precision"],

                "specificity": metrics["specificity"],

                "f1": metrics["f1"],

                "roc_auc": metrics["roc_auc"],

                "pr_auc": metrics["pr_auc"],

                "tn": metrics["tn"],

                "fp": metrics["fp"],

                "fn": metrics["fn"],

                "tp": metrics["tp"],

                # JSON encoding allows arrays to be stored
                # inside a single CSV cell.
                "best_parameters": json.dumps(
                    search.best_params_,
                    default=str
                ),

                "feature_columns": json.dumps(
                    X.columns.tolist()
                ),

                "train_indices": json.dumps(
                    train_indices.tolist()
                ),

                "test_indices": json.dumps(
                    test_indices.tolist()
                ),

                "y_true": json.dumps(
                    metrics["y_true"]
                ),

                "y_pred": json.dumps(
                    metrics["y_pred"]
                ),

                "y_probability": json.dumps(
                    metrics["y_probability"]
                )
            }

            all_results.append(result)

    # ========================================================
    # SAVE FINAL RESULTS
    # ========================================================

    results_df = pd.DataFrame(
        all_results
    )

    results_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n")
    print("=" * 65)

    print("ALL MODEL TRAINING COMPLETED")

    print("=" * 65)

    print("\nRESULTS SUMMARY")

    print(
        results_df[
            [
                "model",
                "train_ratio",
                "test_ratio",
                "recall",
                "precision",
                "specificity",
                "f1",
                "roc_auc",
                "pr_auc"
            ]
        ].to_string(index=False)
    )

    print("\nPRIMARY METRIC JUSTIFICATION")

    print(
        "Recall was used for hyperparameter selection "
        "because diabetes screening prioritizes identifying "
        "patients who actually have diabetes."
    )

    print(
        "A false negative can delay further medical assessment. "
        "However, recall should be interpreted alongside "
        "precision and specificity because excessive false "
        "positives can also create unnecessary follow-up testing."
    )

    print(
        "\nResults saved to:",
        Path(OUTPUT_FILE).resolve()
    )

    print(
        "\nTotal experiments:",
        len(results_df)
    )

    print(
        "\nExpected experiments: 6 "
        "(2 classifiers x 3 train/test splits)"
    )


if __name__ == "__main__":
    main()
