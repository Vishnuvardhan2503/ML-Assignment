
#!/usr/bin/env python3
"""
Prepare the diabetes workbook for downstream binary classification.

Run:
    python prepare_data.py

Or:
    python prepare_data.py --input MLNN_assignment_data_2026A.xlsx

Outputs:
    diabetes_prepared.csv
    eda_class_balance.png
    eda_feature_distributions.png
    eda_correlation_matrix.png

No machine learning models are trained.
"""

from pathlib import Path
import argparse
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# The workbook contains a blank first row.
# The actual column headers are on Excel row 2.
EXPECTED_COLUMNS = [
    "Pregnancies",
    "glucose_level (mg/dL)",
    "Blood Pressure",
    "SKIN_THICKNESS",
    "Insulin (mu U/ml)",
    "BMI",
    "Diabetes_Pedigree_Func",
    "Age",
    "Outcome / Target",
]

NUMERIC_COLUMNS = EXPECTED_COLUMNS[:-1]
TARGET_COLUMN = EXPECTED_COLUMNS[-1]

MISSING_TOKENS = {
    "", "?", "missing", "zero", "na", "n/a", "null", "none"
}


def parse_numeric(value):
    """
    Convert differently formatted numeric entries into floats.

    Handles:
    - Numbers stored as strings
    - Quoted numbers
    - Decimal commas
    - Measurement unit suffixes
    - Missing-value indicators

    Unparseable values become NaN.
    """

    if pd.isna(value):
        return np.nan

    token = str(value).strip().lower()

    token = token.replace('"', "").replace("'", "")
    token = token.replace(",", ".")

    # Remove measurement units.
    token = re.sub(
        r"\s*(mg/dl|mmhg|kg/m2)\s*$",
        "",
        token
    )

    if token in MISSING_TOKENS:
        return np.nan

    # Require the entire string to be numeric.
    if not re.fullmatch(
        r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)",
        token
    ):
        return np.nan

    try:
        return float(token)
    except ValueError:
        return np.nan


def numeric_cell_was_changed(original, cleaned):
    """Determine whether a source cell required conversion."""

    if pd.isna(original):
        return False

    if pd.isna(cleaned):
        return True

    original_text = str(original).strip()

    normalized = original_text.lower()
    normalized = normalized.replace('"', "").replace("'", "")
    normalized = normalized.replace(",", ".")
    normalized = re.sub(
        r"\s*(mg/dl|mmhg|kg/m2)\s*$",
        "",
        normalized
    )

    try:
        return (
            float(normalized) != float(cleaned)
            or normalized != original_text
        )
    except ValueError:
        return True


def normalize_target(value):
    """
    Convert different binary class representations into 0 or 1.

    Positive = 1
    Negative = 0
    """

    if pd.isna(value):
        return np.nan

    token = str(value).strip().lower()

    positive = {
        "1", "1.0", "true", "yes", "y",
        "positive", "pos", "diabetic"
    }

    negative = {
        "0", "0.0", "false", "no", "n",
        "negative", "neg", "non-diabetic"
    }

    if token in positive:
        return 1

    if token in negative:
        return 0

    return np.nan


def main():

    parser = argparse.ArgumentParser(
        description="Prepare diabetes dataset and generate EDA."
    )

    parser.add_argument(
        "--input",
        default="MLNN_assignment_data_2026A.xlsx",
        help="Input Excel workbook"
    )

    parser.add_argument(
        "--output-dir",
        default=".",
        help="Output directory"
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input workbook not found: {input_path}"
        )

    # Read all cells as objects to preserve mixed formatting.
    raw = pd.read_excel(
        input_path,
        header=1,
        dtype=object
    )

    if raw.shape[1] != len(EXPECTED_COLUMNS):
        raise ValueError(
            f"Expected {len(EXPECTED_COLUMNS)} columns, "
            f"but found {raw.shape[1]}."
        )

    raw.columns = [
        str(col).strip()
        for col in raw.columns
    ]

    if raw.columns.tolist() != EXPECTED_COLUMNS:
        raise ValueError(
            "Unexpected workbook columns or ordering.\n"
            f"Expected: {EXPECTED_COLUMNS}\n"
            f"Found: {raw.columns.tolist()}"
        )

    cleaned = pd.DataFrame(index=raw.index)

    summary_rows = []

    # ---------------------------------------------------------
    # 1. CLEAN NUMERIC PREDICTOR COLUMNS
    # ---------------------------------------------------------

    for column in NUMERIC_COLUMNS:

        parsed = raw[column].map(
            parse_numeric
        ).astype(float)

        changed = pd.Series(
            [
                numeric_cell_was_changed(original, value)
                for original, value in zip(
                    raw[column],
                    parsed
                )
            ],
            index=raw.index
        )

        # Zero is not a plausible measured value for these
        # clinical measurements in this dataset.
        #
        # Zero values in these fields are treated as missing,
        # rather than genuine measurements.

        if column in {
            "glucose_level (mg/dL)",
            "Blood Pressure",
            "SKIN_THICKNESS",
            "Insulin (mu U/ml)",
            "BMI",
        }:

            impossible = parsed.eq(0)

            parsed.loc[impossible] = np.nan
            changed.loc[impossible] = True

        # Negative physiological measurements are invalid.

        if column in {
            "glucose_level (mg/dL)",
            "Blood Pressure",
            "SKIN_THICKNESS",
            "Insulin (mu U/ml)",
            "BMI",
            "Diabetes_Pedigree_Func",
        }:

            impossible = parsed.lt(0)

            parsed.loc[impossible] = np.nan
            changed.loc[impossible] = True

        # Pregnancy count must be a non-negative integer.

        if column == "Pregnancies":

            impossible = parsed.notna() & (
                parsed.lt(0)
                | (parsed % 1).ne(0)
            )

            parsed.loc[impossible] = np.nan
            changed.loc[impossible] = True

        # Age must be a positive whole number.
        # Values above 120 are considered implausible.

        if column == "Age":

            impossible = parsed.notna() & (
                parsed.le(0)
                | parsed.gt(120)
                | (parsed % 1).ne(0)
            )

            parsed.loc[impossible] = np.nan
            changed.loc[impossible] = True

        cleaned[column] = parsed

        summary_rows.append({
            "column": column,
            "cells_affected": int(changed.sum()),
            "missing_after_cleaning": int(parsed.isna().sum()),
            "action": (
                "Parsed numeric formats; converted missing, "
                "invalid and impossible values to NaN"
            )
        })

    # ---------------------------------------------------------
    # 2. CLEAN BINARY TARGET COLUMN
    # ---------------------------------------------------------

    target = raw[TARGET_COLUMN].map(
        normalize_target
    ).astype("Int64")

    target_changed = pd.Series(
        [
            (
                not pd.isna(original)
                and (
                    pd.isna(value)
                    or str(original).strip() not in {"0", "1"}
                )
            )
            for original, value in zip(
                raw[TARGET_COLUMN],
                target
            )
        ],
        index=raw.index
    )

    cleaned[TARGET_COLUMN] = target

    summary_rows.append({
        "column": TARGET_COLUMN,
        "cells_affected": int(target_changed.sum()),
        "missing_after_cleaning": int(target.isna().sum()),
        "action": (
            "Mapped Positive/Pos/Yes/True/1 to 1 "
            "and Negative/Neg/No/False/0 to 0"
        )
    })

    # ---------------------------------------------------------
    # 3. SAVE PREPARED DATASET
    # ---------------------------------------------------------

    # No rows are dropped.
    # Missing values remain NaN for explicit downstream handling.

    csv_path = output_dir / "diabetes_prepared.csv"

    cleaned.to_csv(
        csv_path,
        index=False
    )

    # ---------------------------------------------------------
    # 4. EDA: CLASS BALANCE
    # ---------------------------------------------------------

    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(7, 5))

    class_counts = (
        cleaned[TARGET_COLUMN]
        .value_counts(dropna=False)
        .sort_index()
    )

    labels = [
        "Negative (0)" if value == 0
        else "Positive (1)" if value == 1
        else "Missing"
        for value in class_counts.index
    ]

    bars = ax.bar(
        labels,
        class_counts.values
    )

    ax.set_title("Diabetes Class Balance")
    ax.set_xlabel("Diabetes Outcome")
    ax.set_ylabel("Number of Patients")

    for bar, count in zip(
        bars,
        class_counts.values
    ):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            str(count),
            ha="center",
            va="bottom"
        )

    fig.tight_layout()

    fig.savefig(
        output_dir / "eda_class_balance.png",
        dpi=160
    )

    plt.close(fig)

    # ---------------------------------------------------------
    # 5. EDA: FEATURE DISTRIBUTIONS BY OUTCOME
    # ---------------------------------------------------------

    plot_columns = NUMERIC_COLUMNS

    ncols = 2

    nrows = int(
        np.ceil(len(plot_columns) / ncols)
    )

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(13, 4 * nrows)
    )

    axes = np.asarray(axes).reshape(-1)

    plot_data = cleaned.loc[
        cleaned[TARGET_COLUMN].notna()
    ].copy()

    plot_data[TARGET_COLUMN] = (
        plot_data[TARGET_COLUMN].astype(int)
    )

    for ax, column in zip(
        axes,
        plot_columns
    ):

        for outcome, label in [
            (0, "Negative (0)"),
            (1, "Positive (1)")
        ]:

            values = plot_data.loc[
                plot_data[TARGET_COLUMN] == outcome,
                column
            ].dropna()

            ax.hist(
                values,
                bins=25,
                alpha=0.55,
                density=False,
                label=label
            )

        ax.set_title(
            f"{column}: Distribution by Outcome"
        )

        ax.set_xlabel(column)
        ax.set_ylabel("Number of Patients")
        ax.legend()

    # Hide unused subplot.
    for ax in axes[len(plot_columns):]:
        ax.set_visible(False)

    fig.suptitle(
        "Feature Distributions Split by Diabetes Outcome",
        y=1.01
    )

    fig.tight_layout()

    fig.savefig(
        output_dir / "eda_feature_distributions.png",
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)

    # ---------------------------------------------------------
    # 6. EDA: CORRELATION MATRIX
    # ---------------------------------------------------------

    correlation_data = cleaned[
        NUMERIC_COLUMNS + [TARGET_COLUMN]
    ].astype(float)

    corr = correlation_data.corr(
        method="pearson"
    )

    fig, ax = plt.subplots(
        figsize=(11, 9)
    )

    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        ax=ax
    )

    ax.set_title(
        "Correlation Matrix (Pearson)"
    )

    ax.set_xlabel("Feature")
    ax.set_ylabel("Feature")

    fig.tight_layout()

    fig.savefig(
        output_dir / "eda_correlation_matrix.png",
        dpi=160
    )

    plt.close(fig)

    # ---------------------------------------------------------
    # 7. PRINT PER-COLUMN CLEANING SUMMARY
    # ---------------------------------------------------------

    summary = pd.DataFrame(summary_rows)

    print("\nPer-column cleaning summary")

    print(
        summary.to_string(index=False)
    )

    print(
        f"\nRows retained: {len(cleaned)}"
    )

    print(
        f"CSV saved: {csv_path.resolve()}"
    )

    print("\nFigures saved:")

    for name in [
        "eda_class_balance.png",
        "eda_feature_distributions.png",
        "eda_correlation_matrix.png"
    ]:

        print(
            f"  {(output_dir / name).resolve()}"
        )


if __name__ == "__main__":
    main()
