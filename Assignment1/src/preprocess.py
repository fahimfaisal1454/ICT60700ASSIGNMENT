"""Phase A: data loading, quality audit, leakage-safe preprocessing and EDA figures.

The supplied dataset is ``diabetes Dataset.csv``. Raw data are never modified in place.
All imputation and scaling transformers are fitted only on the training split by the
model pipelines in ``train.py`` / ``evaluate.py``.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "diabetes Dataset.csv"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
METRICS_DIR = RESULTS_DIR / "metrics"
MODELS_DIR = ROOT / "models"

FEATURE_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
TARGET_COLUMN = "Outcome"
# In the Pima Indians Diabetes-style dataset these physiological measurements cannot
# be zero; zero is therefore treated as a missing value rather than a true reading.
MEDICAL_FEATURES = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
SEED = 42
TEST_SIZE = 0.20


def ensure_directories() -> None:
    """Create the project output directories if they do not already exist."""
    for directory in (FIG_DIR, METRICS_DIR, MODELS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def load_dataset(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Load and validate the supplied CSV without altering the source file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    expected = FEATURE_COLUMNS + [TARGET_COLUMN]
    if list(df.columns) != expected:
        raise ValueError(f"Unexpected columns. Expected {expected}, got {list(df.columns)}")
    for column in expected:
        pd.to_numeric(df[column], errors="raise")
    if df[TARGET_COLUMN].isna().any():
        raise ValueError("Target column contains missing values.")
    if not set(df[TARGET_COLUMN].unique()).issubset({0, 1}):
        raise ValueError("Target column must contain only binary values 0 and 1.")
    return df


def split_dataset(df: pd.DataFrame, test_size: float = TEST_SIZE, random_state: int = SEED):
    """Stratified, reproducible train/test split performed before any preprocessing."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int).copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test


class ZeroAsMissingTransformer(BaseEstimator, TransformerMixin):
    """Replace zero entries in selected medical columns with NaN (fit-free transform).

    Zeros in these features are physiologically implausible in the Pima-style diabetes
    data and are conventionally treated as missing. The raw dataset is not changed;
    the returned DataFrame is a processed copy. ``Pregnancies == 0`` is valid and is
    intentionally not included in the selected columns.
    """

    def __init__(self, columns: tuple[str, ...] = tuple(MEDICAL_FEATURES)):
        self.columns = columns

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("ZeroAsMissingTransformer expects a pandas DataFrame.")
        missing_columns = [column for column in self.columns if column not in X.columns]
        if missing_columns:
            raise ValueError(f"Columns not found for zero-as-missing handling: {missing_columns}")
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("ZeroAsMissingTransformer expects a pandas DataFrame.")
        X_out = X.copy()
        for column in self.columns:
            if column not in X_out.columns:
                raise ValueError(f"Column not found during transform: {column}")
            X_out[column] = X_out[column].mask(X_out[column] == 0)
        return X_out


def build_preprocessor(scale: bool) -> Pipeline:
    """Build a leakage-safe preprocessing pipeline.

    Steps are always fitted on ``X_train`` only by the model pipeline:
      1. zero values in medical features -> NaN;
      2. median imputation (median learned from the training split only);
      3. StandardScaler for scale-sensitive models (Logistic Regression, SVM).
    Random Forest uses the same zero/imputation steps but no scaler because tree splits
    are invariant to monotonic feature scaling.
    """
    steps = [
        ("zero_as_missing", ZeroAsMissingTransformer(columns=tuple(MEDICAL_FEATURES))),
        ("median_imputer", SimpleImputer(strategy="median")),
    ]
    if scale:
        steps.append(("standard_scaler", StandardScaler()))
    return Pipeline(steps)


def audit_dataset(df: pd.DataFrame) -> dict:
    """Inspect dtypes, missing values, duplicates, classes, zeros and invalid values."""
    missing = df.isna().sum()
    duplicates = int(df.duplicated().sum())
    class_counts = df[TARGET_COLUMN].value_counts().sort_index()
    class_proportions = df[TARGET_COLUMN].value_counts(normalize=True).sort_index()
    zero_counts = {column: int((df[column] == 0).sum()) for column in MEDICAL_FEATURES}
    zero_proportions = {column: float((df[column] == 0).mean()) for column in MEDICAL_FEATURES}
    negative_counts = {column: int((df[column] < 0).sum()) for column in FEATURE_COLUMNS}
    nonfinite_counts = {
        column: int((~np.isfinite(pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=float))).sum())
        for column in FEATURE_COLUMNS + [TARGET_COLUMN]
    }
    feature_ranges = {}
    for column in FEATURE_COLUMNS + [TARGET_COLUMN]:
        series = df[column].astype(float)
        feature_ranges[column] = {
            "min": float(series.min()),
            "max": float(series.max()),
            "mean": float(series.mean()),
            "median": float(series.median()),
        }
    zero_notes = []
    for column in MEDICAL_FEATURES:
        count = zero_counts[column]
        if count:
            zero_notes.append(
                f"{column}: {count} zeros observed; treated as missing and imputed with the "
                "training-split median via the leakage-safe pipeline."
            )
        else:
            zero_notes.append(
                f"{column}: 0 zeros observed; zeros would still be treated as missing and "
                "imputed with the training-split median if present."
            )
    report = {
        "dataset_file": DATA_PATH.name,
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "columns": list(df.columns),
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "dtypes": {column: str(dtype) for column, dtype in df.dtypes.items()},
        "missing_values": {column: int(count) for column, count in missing.items()},
        "total_missing_values": int(missing.sum()),
        "duplicate_rows": duplicates,
        "class_distribution": {
            str(int(label)): int(count) for label, count in class_counts.items()
        },
        "class_proportions": {
            str(int(label)): float(proportion) for label, proportion in class_proportions.items()
        },
        "target_values": sorted(int(value) for value in df[TARGET_COLUMN].unique()),
        "zero_counts_medical_features": zero_counts,
        "zero_proportions_medical_features": zero_proportions,
        "pregnancies_zero_count": int((df["Pregnancies"] == 0).sum()),
        "pregnancies_zero_note": "Pregnancies == 0 is a valid count and is kept unchanged.",
        "negative_value_counts": negative_counts,
        "nonfinite_value_counts": nonfinite_counts,
        "feature_ranges": feature_ranges,
        "zero_handling_decision": (
            "For Glucose, BloodPressure, SkinThickness, Insulin and BMI, 0 is treated as "
            "missing because zero is not a plausible physiological measurement. "
            "ZeroAsMissingTransformer converts such zeros to NaN, SimpleImputer replaces "
            "them with the median learned on the training split, and Random Forest uses "
            "the imputed unscaled features while Logistic Regression and SVM add "
            "StandardScaler. Pregnancies == 0 is valid and Outcome == 0 is the negative class."
        ),
        "zero_notes": zero_notes,
        "invalid_value_summary": {
            "missing_or_nonfinite_total": int(sum(nonfinite_counts.values())),
            "negative_feature_values_total": int(sum(negative_counts.values())),
            "zero_medical_values_total": int(sum(zero_counts.values())),
            "duplicate_rows": duplicates,
            "other_invalid_values_observed": False,
        },
    }
    return report


def _plot_target_distribution(df: pd.DataFrame, path: Path) -> None:
    counts = df[TARGET_COLUMN].value_counts().sort_index()
    totals = int(counts.sum())
    labels = ["No Diabetes (0)", "Diabetes (1)"]
    values = [int(counts.get(0, 0)), int(counts.get(1, 0))]
    percentages = [100.0 * value / totals for value in values]
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    bars = ax.bar(labels, values, color=["#4c72b0", "#c44e52"], edgecolor="white")
    for bar, value, pct in zip(bars, values, percentages):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + max(values) * 0.015,
            f"{value} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_ylabel("Number of patients")
    ax.set_title("Target class distribution (Outcome)", fontweight="bold")
    ax.set_ylim(0, max(values) * 1.18)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_correlation_heatmap(df: pd.DataFrame, path: Path) -> None:
    corr = df[FEATURE_COLUMNS + [TARGET_COLUMN]].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10.0, 8.0))
    image = ax.imshow(corr.values, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    ax.set_xticks(np.arange(len(corr.columns)))
    ax.set_yticks(np.arange(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.columns)
    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):
            value = corr.values[i, j]
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=8.5,
                color="white" if abs(value) > 0.55 else "black",
            )
    ax.set_title("Pearson correlation heatmap (features and Outcome)", fontweight="bold")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Correlation coefficient")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_feature_distributions(df: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 8.5))
    classes = [(0, "No Diabetes (0)", "#4c72b0"), (1, "Diabetes (1)", "#c44e52")]
    for ax, feature in zip(axes.ravel(), FEATURE_COLUMNS):
        combined = df[feature].dropna().astype(float)
        bins = np.histogram_bin_edges(combined, bins=30)
        for label, name, color in classes:
            values = df.loc[df[TARGET_COLUMN] == label, feature].dropna().astype(float)
            ax.hist(values, bins=bins, alpha=0.55, label=name, color=color, edgecolor="white")
        ax.set_title(feature, fontweight="bold", fontsize=11)
        ax.set_xlabel(feature)
        ax.set_ylabel("Count")
        ax.grid(axis="y", alpha=0.25)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.suptitle("Feature distributions by diabetes outcome", fontweight="bold", y=1.055)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_data_reports(df: pd.DataFrame, audit: dict) -> None:
    """Write machine-readable dataset audit tables/JSON."""
    ensure_directories()
    (METRICS_DIR / "data_quality_report.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    class_df = pd.DataFrame({
        "Outcome": [0, 1],
        "label": ["No Diabetes", "Diabetes"],
        "count": [audit["class_distribution"].get("0", 0), audit["class_distribution"].get("1", 0)],
    })
    class_df["proportion"] = class_df["count"] / max(int(class_df["count"].sum()), 1)
    class_df.to_csv(METRICS_DIR / "class_distribution.csv", index=False, float_format="%.6f")

    summary = df[FEATURE_COLUMNS + [TARGET_COLUMN]].describe().T
    summary = summary.reset_index().rename(columns={"index": "feature"})
    summary.to_csv(METRICS_DIR / "feature_summary.csv", index=False, float_format="%.6f")

    zero_rows = []
    for feature in MEDICAL_FEATURES:
        count = int((df[feature] == 0).sum())
        zero_rows.append({
            "feature": feature,
            "zero_count": count,
            "zero_proportion": float((df[feature] == 0).mean()),
            "min_observed": float(df[feature].min()),
            "treatment": (
                "zero treated as missing -> training-fitted median imputation"
                if count == 0 else
                "zero observed; treated as missing -> training-fitted median imputation"
            ),
        })
    pd.DataFrame(zero_rows).to_csv(METRICS_DIR / "zero_value_audit.csv", index=False, float_format="%.6f")


def run_eda(df: pd.DataFrame | None = None) -> dict:
    """Run dataset audit, write reports and generate Phase A figures."""
    ensure_directories()
    if df is None:
        df = load_dataset()
    audit = audit_dataset(df)
    write_data_reports(df, audit)
    _plot_target_distribution(df, FIG_DIR / "target_class_distribution.png")
    _plot_correlation_heatmap(df, FIG_DIR / "correlation_heatmap.png")
    _plot_feature_distributions(df, FIG_DIR / "feature_distributions.png")
    return audit


def main() -> int:
    df = load_dataset()
    audit = run_eda(df)
    print("=== Phase A: Data audit and preprocessing preparation ===")
    print(f"Dataset: {audit['dataset_file']} | rows={audit['n_rows']} | columns={audit['n_columns']}")
    print(f"Missing values total: {audit['total_missing_values']}")
    print(f"Duplicate rows: {audit['duplicate_rows']}")
    print(f"Target values: {audit['target_values']}")
    print(
        "Class counts: "
        f"0={audit['class_distribution'].get('0', 0)}, 1={audit['class_distribution'].get('1', 0)}"
    )
    print("Zero counts in medical features:")
    for feature in MEDICAL_FEATURES:
        print(f"  {feature}: {audit['zero_counts_medical_features'][feature]}")
    print(f"Pregnancies == 0 (valid count): {audit['pregnancies_zero_count']}")
    print(f"Negative feature values total: {audit['invalid_value_summary']['negative_feature_values_total']}")
    print("Reports written to results/metrics/ and figures to results/figures/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
