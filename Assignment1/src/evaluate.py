"""Phase C: evaluate saved models, generate metrics, reports and figures."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from preprocess import (
    FIG_DIR,
    METRICS_DIR,
    MODELS_DIR,
    ensure_directories,
    load_dataset,
    split_dataset,
)

MODEL_KEYS = ["logistic_regression", "random_forest", "svm"]
MODEL_DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "svm": "SVM (RBF)",
}
MODEL_FILE_NAMES = {key: f"{key}.joblib" for key in MODEL_KEYS}
METRIC_COLUMNS = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1_score": "F1-score",
    "roc_auc": "ROC-AUC",
}


def load_models(models_dir: Path = MODELS_DIR) -> dict:
    """Load the trained model pipelines saved by train.py."""
    models = {}
    missing = []
    for key in MODEL_KEYS:
        path = Path(models_dir) / MODEL_FILE_NAMES[key]
        if not path.is_file():
            missing.append(str(path))
            continue
        models[key] = joblib.load(path)
    if missing:
        raise FileNotFoundError(
            "Trained model file(s) not found: "
            + ", ".join(missing)
            + ". Run `python src/train.py` first."
        )
    return models


def load_training_metadata(models_dir: Path = MODELS_DIR) -> dict:
    path = Path(models_dir) / "training_metadata.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _plot_confusion_matrix(cm: np.ndarray, model_name: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    image = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ticks = [0, 1]
    labels = ["No Diabetes (0)", "Diabetes (1)"]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{int(cm[i, j])}",
                ha="center",
                va="center",
                fontsize=14,
                fontweight="bold",
                color="white" if cm[i, j] > cm.max() / 2.0 else "black",
            )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"Confusion matrix - {model_name} (test set)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_roc_curves(roc_data: list[dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    colors = {"logistic_regression": "#4c72b0", "random_forest": "#55a868", "svm": "#c44e52"}
    for entry in roc_data:
        key = entry["model_key"]
        ax.plot(
            entry["fpr"],
            entry["tpr"],
            color=colors.get(key, None),
            linewidth=2.0,
            label=f"{entry['model']} (AUC = {entry['auc']:.4f})",
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.0, label="Random classifier")
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.01])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC curves - test set", fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_model_comparison(comparison: pd.DataFrame, path: Path) -> None:
    models = comparison["model"].tolist()
    x = np.arange(len(models))
    width = 0.15
    colors = {
        "accuracy": "#4c72b0",
        "precision": "#dd8452",
        "recall": "#55a868",
        "f1_score": "#c44e52",
        "roc_auc": "#8172b3",
    }
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    for idx, metric in enumerate(METRIC_COLUMNS):
        values = comparison[metric].to_numpy(dtype=float)
        offset = (idx - (len(METRIC_COLUMNS) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            values,
            width=width,
            label=METRIC_LABELS[metric],
            color=colors[metric],
            edgecolor="white",
        )
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                value + 0.012,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=90,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Model performance comparison - test set", fontweight="bold")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.02), frameon=False, fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def evaluate_saved_models() -> tuple[pd.DataFrame, dict]:
    """Evaluate saved pipelines on the held-out test split and save all outputs."""
    ensure_directories()
    df = load_dataset()
    X_train, X_test, y_train, y_test = split_dataset(df)
    models = load_models()
    metadata = load_training_metadata()

    comparison_rows = []
    confusion_rows = []
    per_class_rows = []
    report_sections = []
    prediction_columns = {"row_index": X_test.index.to_numpy(), "y_true": y_test.to_numpy()}
    roc_data = []
    roc_rows = []

    for key in MODEL_KEYS:
        model = models[key]
        display_name = MODEL_DISPLAY_NAMES[key]
        prediction = model.predict(X_test)
        try:
            score = model.predict_proba(X_test)[:, 1]
        except (AttributeError, NotImplementedError):
            # SVC is used without probability calibration; its decision-function
            # score is a valid ranking score for ROC-AUC and ROC curves.
            score = model.decision_function(X_test)

        accuracy = accuracy_score(y_test, prediction)
        precision = precision_score(y_test, prediction, pos_label=1, zero_division=0)
        recall = recall_score(y_test, prediction, pos_label=1, zero_division=0)
        f1 = f1_score(y_test, prediction, pos_label=1, zero_division=0)
        roc_auc = roc_auc_score(y_test, score)
        train_time = metadata.get("models", {}).get(key, {}).get("train_time_s", np.nan)

        comparison_rows.append({
            "model_key": key,
            "model": display_name,
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "roc_auc": float(roc_auc),
            "train_time_s": float(train_time) if pd.notna(train_time) else np.nan,
        })
        prediction_columns[f"{key}_prediction"] = prediction
        prediction_columns[f"{key}_score"] = score

        cm = confusion_matrix(y_test, prediction, labels=[0, 1])
        confusion_rows.append({
            "model_key": key,
            "model": display_name,
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        })
        _plot_confusion_matrix(cm, display_name, FIG_DIR / f"confusion_matrix_{key}.png")

        report_text = classification_report(
            y_test,
            prediction,
            labels=[0, 1],
            target_names=["No Diabetes (0)", "Diabetes (1)"],
            digits=4,
            zero_division=0,
        )
        report_sections.append(f"{'=' * 72}\n{display_name}\n{'=' * 72}\n{report_text}\n")
        report_dict = classification_report(
            y_test,
            prediction,
            labels=[0, 1],
            target_names=["No Diabetes (0)", "Diabetes (1)"],
            digits=4,
            zero_division=0,
            output_dict=True,
        )
        for group in ["No Diabetes (0)", "Diabetes (1)", "macro avg", "weighted avg"]:
            entry = report_dict[group]
            per_class_rows.append({
                "model_key": key,
                "model": display_name,
                "class_or_average": group,
                "precision": float(entry["precision"]),
                "recall": float(entry["recall"]),
                "f1_score": float(entry["f1-score"]),
                "support": float(entry["support"]),
            })

        fpr, tpr, thresholds = roc_curve(y_test, score)
        roc_data.append({
            "model_key": key,
            "model": display_name,
            "fpr": fpr,
            "tpr": tpr,
            "auc": float(roc_auc),
        })
        for fpr_value, tpr_value, threshold in zip(fpr, tpr, thresholds):
            roc_rows.append({
                "model_key": key,
                "model": display_name,
                "fpr": float(fpr_value),
                "tpr": float(tpr_value),
                "threshold": float(threshold) if np.isfinite(threshold) else np.nan,
            })

    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(METRICS_DIR / "model_comparison.csv", index=False, float_format="%.6f")
    (METRICS_DIR / "classification_reports.txt").write_text("\n".join(report_sections), encoding="utf-8")
    pd.DataFrame(confusion_rows).to_csv(METRICS_DIR / "confusion_matrices.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(METRICS_DIR / "per_class_metrics.csv", index=False, float_format="%.6f")
    pd.DataFrame(roc_rows).to_csv(METRICS_DIR / "roc_curve_data.csv", index=False, float_format="%.6f")
    pd.DataFrame(prediction_columns).to_csv(METRICS_DIR / "test_predictions.csv", index=False, float_format="%.6f")

    _plot_roc_curves(roc_data, FIG_DIR / "roc_curves.png")
    _plot_model_comparison(comparison, FIG_DIR / "model_performance_comparison.png")

    ranked = comparison.sort_values(
        by=["f1_score", "roc_auc", "accuracy"], ascending=False
    ).reset_index(drop=True)
    best = ranked.iloc[0]
    best_payload = {
        "selection_criterion": (
            "Highest F1-score for the positive class (Outcome=1); tie-breakers are "
            "ROC-AUC and accuracy."
        ),
        "best_model_key": str(best["model_key"]),
        "best_model": str(best["model"]),
        "metrics": {
            "accuracy": float(best["accuracy"]),
            "precision": float(best["precision"]),
            "recall": float(best["recall"]),
            "f1_score": float(best["f1_score"]),
            "roc_auc": float(best["roc_auc"]),
        },
        "ranking": [
            {
                "model_key": str(row["model_key"]),
                "model": str(row["model"]),
                "f1_score": float(row["f1_score"]),
                "roc_auc": float(row["roc_auc"]),
                "accuracy": float(row["accuracy"]),
            }
            for _, row in ranked.iterrows()
        ],
    }
    (METRICS_DIR / "best_model.json").write_text(
        json.dumps(best_payload, indent=2), encoding="utf-8"
    )
    return comparison, best_payload


def main() -> int:
    try:
        comparison, best = evaluate_saved_models()
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        return 1
    print("=== Phase C: Evaluation on held-out test set ===")
    display = comparison.copy()
    for column in METRIC_COLUMNS + ["train_time_s"]:
        display[column] = display[column].map(lambda value: f"{value:.4f}" if pd.notna(value) else "N/A")
    print(display.to_string(index=False))
    print(f"\nBest model by F1-score (tie-breakers ROC-AUC, accuracy): {best['best_model']}")
    print("Metrics, reports and figures written to results/metrics/ and results/figures/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
