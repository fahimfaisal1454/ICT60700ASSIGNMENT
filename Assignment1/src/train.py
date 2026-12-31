"""Phase B: train Logistic Regression, Random Forest and SVM models.

Preprocessing is embedded inside each model's scikit-learn Pipeline, so imputation
medians and scaler statistics are fitted on X_train only and applied to X_test.
Trained pipelines are saved under models/, then Phase C evaluation is run.
"""
from __future__ import annotations

import json
import platform
import time

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

import evaluate
from preprocess import (
    DATA_PATH,
    FEATURE_COLUMNS,
    FIG_DIR,
    MEDICAL_FEATURES,
    METRICS_DIR,
    MODELS_DIR,
    SEED,
    TEST_SIZE,
    build_preprocessor,
    ensure_directories,
    load_dataset,
    run_eda,
    split_dataset,
)


def build_model_specs() -> dict:
    """Create the three comparison models with their own leakage-safe pipelines."""
    return {
        "logistic_regression": {
            "display_name": evaluate.MODEL_DISPLAY_NAMES["logistic_regression"],
            "pipeline": Pipeline([
                ("preprocessor", build_preprocessor(scale=True)),
                (
                    "classifier",
                    LogisticRegression(
                        alpha=1.0,
                        max_iter=5000,
                        solver="lbfgs",
                        random_state=SEED,
                    ),
                ),
            ]),
            "uses_scaling": True,
            "hyperparameters": {
                "solver": "lbfgs",
                "alpha": 1.0,
                "max_iter": 5000,
                "random_state": SEED,
            },
        },
        "random_forest": {
            "display_name": evaluate.MODEL_DISPLAY_NAMES["random_forest"],
            "pipeline": Pipeline([
                ("preprocessor", build_preprocessor(scale=False)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_features="sqrt",
                        random_state=SEED,
                        n_jobs=1,
                    ),
                ),
            ]),
            "uses_scaling": False,
            "hyperparameters": {
                "n_estimators": 300,
                "max_features": "sqrt",
                "random_state": SEED,
                "n_jobs": 1,
            },
        },
        "svm": {
            "display_name": evaluate.MODEL_DISPLAY_NAMES["svm"],
            "pipeline": Pipeline([
                ("preprocessor", build_preprocessor(scale=True)),
                (
                    "classifier",
                    SVC(
                        kernel="rbf",
                        C=1.0,
                        gamma="scale",
                        random_state=SEED,
                    ),
                ),
            ]),
            "uses_scaling": True,
            "hyperparameters": {
                "kernel": "rbf",
                "C": 1.0,
                "gamma": "scale",
                "probability_calibration": "disabled (decision_function score used for ROC-AUC)",
                "random_state": SEED,
            },
        },
    }


def _ensure_eda_outputs(df: pd.DataFrame) -> None:
    required = [
        METRICS_DIR / "data_quality_report.json",
        FIG_DIR / "target_class_distribution.png",
        FIG_DIR / "correlation_heatmap.png",
        FIG_DIR / "feature_distributions.png",
    ]
    if not all(path.is_file() for path in required):
        print("EDA outputs missing; running Phase A reports/figures first.")
        run_eda(df)


def train_and_save() -> dict:
    ensure_directories()
    df = load_dataset()
    _ensure_eda_outputs(df)
    X_train, X_test, y_train, y_test = split_dataset(df)
    specs = build_model_specs()

    metadata = {
        "dataset_file": DATA_PATH.name,
        "random_seed": SEED,
        "test_size": TEST_SIZE,
        "stratified_split": True,
        "n_total": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "train_class_counts": {
            str(int(label)): int(count) for label, count in y_train.value_counts().sort_index().items()
        },
        "test_class_counts": {
            str(int(label)): int(count) for label, count in y_test.value_counts().sort_index().items()
        },
        "models": {},
    }

    for key, spec in specs.items():
        pipeline = spec["pipeline"]
        start = time.perf_counter()
        pipeline.fit(X_train, y_train)
        train_time = time.perf_counter() - start
        model_path = MODELS_DIR / evaluate.MODEL_FILE_NAMES[key]
        joblib.dump(pipeline, model_path, compress=3)
        metadata["models"][key] = {
            "display_name": spec["display_name"],
            "model_file": model_path.name,
            "uses_scaling": spec["uses_scaling"],
            "preprocessor_steps": [
                name for name, _ in pipeline.named_steps["preprocessor"].steps
            ],
            "hyperparameters": spec["hyperparameters"],
            "train_time_s": float(train_time),
        }
        print(
            f"Trained {spec['display_name']} on {len(X_train)} rows "
            f"in {train_time:.4f} s -> {model_path}"
        )

    (MODELS_DIR / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    config = {
        "assignment": "Assignment 1 - Disease Prediction Using Machine Learning",
        "dataset_file": DATA_PATH.name,
        "target_column": "Outcome",
        "positive_class": 1,
        "feature_columns": FEATURE_COLUMNS,
        "medical_features_where_zero_is_missing": MEDICAL_FEATURES,
        "random_seed": SEED,
        "test_size": TEST_SIZE,
        "train_test_split": "train_test_split(..., stratify=y, random_state=42)",
        "preprocessing": {
            "zero_to_missing": "ZeroAsMissingTransformer on medical features",
            "imputation": "SimpleImputer(strategy='median') fitted on training split only",
            "scaling": "StandardScaler for Logistic Regression and SVM; not used for Random Forest",
        },
        "n_total": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "train_class_counts": metadata["train_class_counts"],
        "test_class_counts": metadata["test_class_counts"],
        "models": {
            key: {
                "display_name": spec["display_name"],
                "model_class": spec["pipeline"].named_steps["classifier"].__class__.__name__,
                "preprocessor_steps": [
                    name for name, _ in spec["pipeline"].named_steps["preprocessor"].steps
                ],
                "uses_scaling": spec["uses_scaling"],
                "hyperparameters": spec["hyperparameters"],
            }
            for key, spec in specs.items()
        },
        "evaluation": {
            "positive_class_metrics": ["accuracy", "precision", "recall", "f1_score", "roc_auc"],
            "best_model_criterion": (
                "Highest positive-class F1-score; tie-breakers: ROC-AUC, accuracy."
            ),
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
            "joblib": joblib.__version__,
        },
    }
    (METRICS_DIR / "run_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    return metadata


def main() -> int:
    train_and_save()
    print("\nTraining completed. Running evaluation...")
    return evaluate.main()


if __name__ == "__main__":
    raise SystemExit(main())
