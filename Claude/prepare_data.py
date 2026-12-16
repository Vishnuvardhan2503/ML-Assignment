#!/usr/bin/env python3
"""
prepare_data.py - clean the raw diabetes spreadsheet for a binary classifier.

Steps
  (a) read the raw .xlsx (header is on Excel row 2; row 1 is blank)
  (b) convert every badly formatted cell into a number / 0-1 label
      (quotes, unit suffixes, decimal commas, words, placeholder tokens)
  (c) set physiologically impossible values to NaN (rules + reasons in RULES)
  (d) save diabetes_prepared.csv (missing values = empty cells)
  (e) save EDA figures: class balance, feature distributions by outcome,
      correlation matrix, and missingness after cleaning
Every change is logged per column and saved to cleaning_report.csv.

Usage:  pip install pandas numpy matplotlib openpyxl
        python prepare_data.py --input MLNN_assignment_data_2026A.xlsx
"""
import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # write image files without needing a display
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# Raw header (lower-cased, whitespace collapsed) -> clean column name.
COLUMN_MAP = {
    "pregnancies": "Pregnancies",
    "glucose_level (mg/dl)": "Glucose",
    "blood pressure": "BloodPressure",
    "skin_thickness": "SkinThickness",
    "insulin (mu u/ml)": "Insulin",
    "bmi": "BMI",
    "diabetes_pedigree_func": "DiabetesPedigreeFunction",
    "age": "Age",
    "outcome / target": "Outcome",
}
FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
INT_COLS = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "Age"]  # whole-number measurements
UNITS = {"Pregnancies": "count", "Glucose": "mg/dL (2-h OGTT)",
         "BloodPressure": "mmHg (diastolic)", "SkinThickness": "mm (triceps)",
         "Insulin": "µU/mL (2-h serum)", "BMI": "kg/m²",
         "DiabetesPedigreeFunction": "score", "Age": "years"}

# Text that means "no value recorded" (compared after strip + lower-case).
MISSING_TOKENS = {"", "?", "na", "n/a", "nan", "none", "null", "missing", "-"}
# Numbers written as words.
WORD_NUMBERS = {"zero": 0.0, "one": 1.0, "two": 2.0, "three": 3.0}
# Numeric codes used as "missing" placeholders.
SENTINELS = {-999}
# Unit suffixes typed into cells ("148 mg/dL", "72 mmHg", "28.1 kg/m2").
UNIT_RE = re.compile(r"\s*(mg/dl|mmhg|kg/m2|kg/m²|mu ?u/ml|µu/ml)\s*$", re.I)
# A European decimal comma: "43,1" -> 43.1 (only one comma, digits both sides).
DECIMAL_COMMA_RE = re.compile(r"[+-]?\d+,\d+")

# Label spellings found in the sheet (compared after strip + lower-case).
POSITIVE = {"1", "positive", "pos", "yes", "y", "true", "t"}
NEGATIVE = {"0", "negative", "neg", "no", "n", "false", "f"}

# Plausibility rules. A value outside [lo, hi], or a 0 where
# zero_means_missing=True, cannot belong to a real patient and becomes NaN.
RULES = {
    "Pregnancies": dict(lo=0, hi=20, zero_means_missing=False, integer=True,
        why="A count: it can't be negative or fractional. 0 is a valid answer."),
    "Glucose": dict(lo=20, hi=600, zero_means_missing=True, integer=False,
        why="0 mg/dL is incompatible with life; below 20 a patient is "
            "unconscious and could not sit an OGTT."),
    "BloodPressure": dict(lo=20, hi=180, zero_means_missing=True, integer=False,
        why="A diastolic pressure of 0 only occurs in cardiac arrest. "
            "-999 is a missing-data code."),
    "SkinThickness": dict(lo=2, hi=80, zero_means_missing=True, integer=False,
        why="A triceps skinfold can't be 0 mm. Standard calipers open to "
            "about 60-80 mm, so 99 mm can't be a real reading."),
    "Insulin": dict(lo=2, hi=1000, zero_means_missing=True, integer=False,
        why="2-h serum insulin is never 0 after a glucose load; 0 is this "
            "dataset's 'not measured' code."),
    "BMI": dict(lo=10, hi=80, zero_means_missing=True, integer=False,
        why="BMI 0 means zero body weight; adults below ~12 do not survive."),
    "DiabetesPedigreeFunction": dict(lo=0, hi=5, zero_means_missing=False,
        integer=False, why="A non-negative family-history score."),
    "Age": dict(lo=21, hi=100, zero_means_missing=False, integer=False,
        why="The cohort only enrolled women aged 21 or older; 500 and -25 "
            "are typing errors."),
}

# What each logged issue tag means (used in the report).
ISSUE_ACTION = {
    "quoted_number": "surrounding quotes removed -> number",
    "unit_suffix": "unit text removed -> number",
    "decimal_comma": "decimal comma -> decimal point",
    "number_as_word": "word -> number (e.g. 'zero' -> 0)",
    "missing_token": "placeholder (?, N/A, null, None, missing) -> NaN",
    "empty_cell": "empty cell -> NaN",
    "unparseable": "unreadable text -> NaN",
    "sentinel_value": "-999 missing code -> NaN",
    "zero_means_not_measured": "impossible 0 -> NaN",
    "non_integer": "fractional count -> NaN",
    "implausible_value": "outside plausible range -> NaN",
    "text_label_mapped": "text/boolean label -> 0/1",
    "missing_label": "row dropped (no label)",
    "unrecognised_label": "row dropped (label unreadable)",
}


# ---------------------------------------------------------------------------
# (a) Reading
# ---------------------------------------------------------------------------
def normalise_header(h):
    """'  Pregnancies ' -> 'pregnancies' (collapse whitespace, lower-case)."""
    return re.sub(r"\s+", " ", str(h)).strip().lower()


def load_raw(path):
    """Read every cell as-is (dtype=object) so no formatting is lost."""
    raw = pd.read_excel(path, sheet_name=0, header=None, dtype=object)
    # Remove fully blank rows/columns (the sheet's row 1 is empty).
    raw = raw.dropna(how="all").dropna(axis=1, how="all")
    header = [normalise_header(h) for h in raw.iloc[0]]
    unknown = [h for h in header if h not in COLUMN_MAP]
    if unknown:
        raise ValueError(f"Unexpected column headers: {unknown}")
    body = raw.iloc[1:].reset_index(drop=True)  # index = data-row number
    body.columns = [COLUMN_MAP[h] for h in header]
    return body


# ---------------------------------------------------------------------------
# (b) Converting badly formatted cells
# ---------------------------------------------------------------------------
def parse_number(raw):
    """Turn one raw cell into a float. Returns (value, [issue tags])."""
    if isinstance(raw, bool):  # an Excel TRUE/FALSE in a numeric column
        return np.nan, ["unparseable"]
    if not isinstance(raw, str) and pd.isna(raw):
        return np.nan, ["empty_cell"]
    if isinstance(raw, (int, float, np.integer, np.floating)):
        return float(raw), []  # already a real number: nothing to fix

    s, tags = str(raw).strip(), []
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'":  # '"0.627"'
        s = s[1:-1].strip()
        tags.append("quoted_number")
    low = s.lower()
    if low in MISSING_TOKENS:  # '?', 'N/A', ' missing ', 'null', 'None'
        return np.nan, tags + ["missing_token"]
    if low in WORD_NUMBERS:  # 'zero'
        return WORD_NUMBERS[low], tags + ["number_as_word"]
    no_unit = UNIT_RE.sub("", s)  # '148 mg/dL' -> '148'
    if no_unit != s:
        s = no_unit
        tags.append("unit_suffix")
    if DECIMAL_COMMA_RE.fullmatch(s):  # '43,1' -> '43.1'
        s = s.replace(",", ".")
        tags.append("decimal_comma")
    try:
        # float() also reads '8.7999999999999995E-2' and '0.67200000000000004'
        return float(s), tags
    except ValueError:
        return np.nan, tags + ["unparseable"]


def parse_column(series, col, issues):
    """Apply parse_number to every cell and log which cells needed fixing."""
    values = {}
    for idx, raw in series.items():
        value, tags = parse_number(raw)
        for tag in tags:
            issues[col][tag].add(idx)
        values[idx] = value
    return pd.Series(values, dtype=float)


def clean_outcome(series, issues):
    """Map every label spelling to 1 (diabetic) or 0 (not diabetic)."""
    labels = {}
    for idx, raw in series.items():
        if isinstance(raw, bool):  # a real Excel boolean
            labels[idx] = float(raw)
            issues["Outcome"]["text_label_mapped"].add(idx)
            continue
        if not isinstance(raw, str) and pd.isna(raw):
            labels[idx] = np.nan
            issues["Outcome"]["missing_label"].add(idx)
            continue
        if isinstance(raw, (int, float, np.integer, np.floating)):
            key = str(int(raw)) if float(raw).is_integer() else str(raw)
        else:
            key = str(raw).strip().strip("\"'").lower()  # ' false ' -> 'false'
        if key in POSITIVE:
            labels[idx] = 1.0
        elif key in NEGATIVE:
            labels[idx] = 0.0
        else:
            labels[idx] = np.nan
            issues["Outcome"]["unrecognised_label"].add(idx)
            continue
        if key not in {"0", "1"}:  # it was text, not already 0/1
            issues["Outcome"]["text_label_mapped"].add(idx)
    return pd.Series(labels, dtype=float)


# ---------------------------------------------------------------------------
# (c) Values that cannot belong to a real patient
# ---------------------------------------------------------------------------
def apply_validity_rules(values, col, issues):
    """Set sentinel codes, impossible zeros and out-of-range values to NaN."""
    rule, v = RULES[col], values.copy()

    def blank(mask, tag):
        issues[col][tag].update(v.index[mask])
        v.loc[mask] = np.nan

    blank(v.isin(SENTINELS), "sentinel_value")  # -999 first, so it is
    if rule["zero_means_missing"]:              # not counted as out-of-range
        blank(v.eq(0), "zero_means_not_measured")
    if rule["integer"]:
        blank(v.notna() & (v % 1 != 0), "non_integer")
    blank(v.notna() & ((v < rule["lo"]) | (v > rule["hi"])),
          "implausible_value")
    return v


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def build_report(issues):
    """One row per (column, issue) plus a per-column count of unique cells."""
    rows = []
    for col in FEATURES + ["Outcome"]:
        touched = set()
        for tag, cells in issues[col].items():
            if cells:
                rows.append(dict(column=col, issue=tag, cells=len(cells),
                                 action=ISSUE_ACTION[tag]))
                touched |= cells
        rows.append(dict(column=col, issue="TOTAL unique cells changed",
                         cells=len(touched), action=""))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# (e) EDA figures
# ---------------------------------------------------------------------------
COLORS = {0: "#4C72B0", 1: "#DD8452"}
NAMES = {0: "Negative (0)", 1: "Positive (1)"}


def plot_class_balance(df, path):
    counts = df["Outcome"].value_counts().reindex([0, 1], fill_value=0)
    total = counts.sum()
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    bars = ax.bar([NAMES[0], NAMES[1]], counts.values,
                  color=[COLORS[0], COLORS[1]])
    for bar, n in zip(bars, counts.values):
        ax.annotate(f"{n} ({n / total:.1%})",
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    ha="center", va="bottom")
    ax.set_title("Class balance of the diabetes outcome")
    ax.set_xlabel("Outcome")
    ax.set_ylabel("Number of patients")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_distributions(df, path):
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for ax, feat in zip(axes.ravel(), FEATURES):
        x = df[feat].astype(float)
        edges = np.histogram_bin_edges(x.dropna(), bins=25)  # shared bins
        for cls in (0, 1):
            ax.hist(x[df["Outcome"] == cls].dropna(), bins=edges,
                    density=True, alpha=0.55, color=COLORS[cls],
                    label=NAMES[cls])
        ax.set_title(f"{feat} (missing: {x.isna().sum()})")
        ax.set_xlabel(UNITS[feat])
        ax.set_ylabel("Density")
    axes[0, 0].legend(title="Outcome")
    fig.suptitle("Feature distributions by outcome (after cleaning, "
                 "missing values excluded)", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_correlation(df, path):
    cols = FEATURES + ["Outcome"]
    # Pairwise-complete Pearson r: each pair uses rows where both are present.
    corr = df[cols].astype(float).corr(method="pearson")
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right")
    ax.set_yticks(range(len(cols)))
    ax.set_yticklabels(cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            r = corr.iat[i, j]
            ax.text(j, i, f"{r:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(r) > 0.5 else "black")
    fig.colorbar(im, ax=ax, label="Pearson r")
    ax.set_title("Correlation matrix (pairwise-complete observations)")
    ax.set_xlabel("Variable")
    ax.set_ylabel("Variable")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_missingness(df, path):
    pct = df[FEATURES].isna().mean().mul(100).sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(pct.index, pct.values, color="#55A868")
    for y, p in enumerate(pct.values):
        ax.text(p + 0.5, y, f"{p:.1f}%", va="center")
    ax.set_title("Share of missing values per feature after cleaning")
    ax.set_xlabel("Missing (%)")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--input", default="MLNN_assignment_data_2026A.xlsx")
    p.add_argument("--output", default="diabetes_prepared.csv")
    p.add_argument("--report", default="cleaning_report.csv")
    p.add_argument("--figdir", default="figures")
    args = p.parse_args()

    raw = load_raw(args.input)
    print(f"Read {len(raw)} data rows x {raw.shape[1]} columns")

    # issues[column][tag] = set of row indices (so each cell is counted once)
    issues = defaultdict(lambda: defaultdict(set))

    clean = pd.DataFrame(index=raw.index)
    for col in FEATURES:
        parsed = parse_column(raw[col], col, issues)                # (b)
        clean[col] = apply_validity_rules(parsed, col, issues)      # (c)
    clean["Outcome"] = clean_outcome(raw["Outcome"], issues)        # (b)

    # Remove float display noise (0.67200000000000004 -> 0.672).
    # This doesn't change the stored value, so it isn't logged.
    clean["BMI"] = clean["BMI"].round(1)
    clean["DiabetesPedigreeFunction"] = clean["DiabetesPedigreeFunction"].round(3)

    # A row with no usable label can't be used to train a supervised model.
    unlabeled = clean["Outcome"].isna()
    clean = clean[~unlabeled]

    # Exact duplicate patients would land in both train and test splits and
    # inflate scores, so keep the first copy only. This is checked after
    # cleaning so that '0,37' and 0.37 count as the same value.
    dup = clean.duplicated(keep="first")
    clean = clean[~dup].reset_index(drop=True)

    for c in INT_COLS:  # nullable ints: integers in the CSV, blank if missing
        clean[c] = clean[c].round().astype("Int64")
    clean["Outcome"] = clean["Outcome"].astype(int)

    clean.to_csv(args.output, index=False)                          # (d)
    print(f"Saved {args.output}: {len(clean)} rows "
          f"({int(unlabeled.sum())} unlabeled and {int(dup.sum())} duplicate "
          f"rows removed). Missing values are left as empty cells; impute "
          f"them inside the modelling pipeline, fitted on training data only.")

    report = build_report(issues)
    report.to_csv(args.report, index=False)
    print("\nPer-column cleaning report (counts are cells in the raw sheet):")
    print(report.to_string(index=False))
    print("\nWhy impossible values were set to NaN:")
    for col, rule in RULES.items():
        print(f"  {col:<25} kept range [{rule['lo']}, {rule['hi']}]: {rule['why']}")

    figdir = Path(args.figdir)                                      # (e)
    figdir.mkdir(parents=True, exist_ok=True)
    plot_class_balance(clean, figdir / "01_class_balance.png")
    plot_distributions(clean, figdir / "02_feature_distributions_by_outcome.png")
    plot_correlation(clean, figdir / "03_correlation_matrix.png")
    plot_missingness(clean, figdir / "04_missingness_after_cleaning.png")
    print(f"\nSaved 4 figures to {figdir.resolve()}")


if __name__ == "__main__":
    main()