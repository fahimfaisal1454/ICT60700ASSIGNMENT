"""Run the three experiments (FL IID, FL Non-IID, Centralized), save CSV results,
model checkpoints, graphs and table images.

Usage:  python src/run_experiments.py
"""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_curve, roc_curve

from federated import (evaluate, run_centralized, run_federated, to_tensor_x,
                       to_tensor_y)
from model import (ECGCNN, class_weights_from_labels, count_parameters,
                   partition_iid, partition_noniid, set_seed,
                   stratified_split_indices)

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "processed"
RESULTS = ROOT / "results"
FIG = RESULTS / "figures"
CKPT = RESULTS / "checkpoints"

# ---------------------------------------------------------------- configuration
CONFIG = {
    "seed": 42,
    "n_clients": 5,
    "participation": 1.0,       # all 5 clients participate every round
    "n_rounds": 20,             # communication rounds
    "local_epochs": 2,          # local epochs per round
    "batch_size": 256,
    "lr": 5e-4,                 # cosine-decayed over rounds/epochs
    "weight_decay": 1e-3,
    "dropout": 0.2,
    "val_frac": 0.15,           # local/global validation fraction of training pool
    "noniid_alpha": 0.3,        # Dirichlet concentration for label-skew Non-IID
    "n_classes": 5,
    "torch_threads": 4,
    "class_weight_power": 0.5,  # w_c ~ (1/n_c)^power; 0.5 = sqrt-inverse, 0 = none
}
EXP_NAMES = {
    "iid": "FL IID (FedAvg)",
    "noniid": "FL Non-IID (FedAvg)",
    "centralized": "Centralized",
}
METRIC_COLS = ["accuracy", "precision_macro", "precision_weighted", "recall_macro",
               "recall_weighted", "f1_macro", "f1_weighted", "roc_auc_macro", "pr_auc_macro"]
PRETTY_METRICS = {
    "accuracy": "Accuracy", "precision_macro": "Precision (Macro)",
    "precision_weighted": "Precision (Weighted)", "recall_macro": "Recall (Macro)",
    "recall_weighted": "Recall (Weighted)", "f1_macro": "F1 (Macro)",
    "f1_weighted": "F1 (Weighted)", "roc_auc_macro": "ROC-AUC (Macro OvR)",
    "pr_auc_macro": "PR-AUC (Macro OvR)",
}
COLORS = {"iid": "#1f77b4", "noniid": "#d62728", "centralized": "#2ca02c"}
MARKERS = {"iid": "o", "noniid": "s", "centralized": "^"}


# ---------------------------------------------------------------- helpers
def build_clients(y_train: np.ndarray, shards: list, val_frac: float, seed: int):
    """Split every client shard into local train / local validation (stratified)."""
    clients, dist_rows = [], []
    for k, shard in enumerate(shards):
        tr_local, va_local = stratified_split_indices(y_train[shard], val_frac, seed + 100 + k)
        clients.append({"train_idx": shard[tr_local], "val_idx": shard[va_local]})
        counts = np.bincount(y_train[shard], minlength=5)
        dist_rows.append({"client": k + 1, "n_shard": len(shard), "n_local_train": len(tr_local),
                          "n_local_val": len(va_local),
                          **{f"class_{c}": int(counts[i]) for i, c in enumerate("NSVFQ")}})
    return clients, dist_rows


def history_df(history: list, experiment: str) -> pd.DataFrame:
    df = pd.DataFrame(history)
    df.insert(0, "experiment", experiment)
    cols = ["experiment", "round", "lr", "train_loss", "val_loss", "val_accuracy"] + METRIC_COLS
    return df[cols]


def save_table_png(df: pd.DataFrame, path: Path, title: str, figsize,
                   fontsize: int = 11, header_color: str = "#1f3a5f"):
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis("off")
    table = ax.table(cellText=df.astype(str).values, colLabels=list(df.columns),
                     loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(fontsize)
    table.auto_set_column_width(col=list(range(len(df.columns))))
    table.scale(1.0, 1.75)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#b8c4d0")
        if r == 0:
            cell.set_facecolor(header_color)
            cell.set_text_props(color="white", weight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#eef3f8")
        if c == 0 and r > 0:
            cell.set_text_props(weight="bold")
    ax.set_title(title, fontsize=fontsize + 4, weight="bold", pad=14)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight", pad_inches=0.3, facecolor="white")
    plt.close(fig)


def plot_curve(ax, histories: dict, metric: str, ylabel: str, title: str):
    for name in ("centralized", "iid", "noniid"):
        df = histories[name]
        ax.plot(df["round"], df[metric], color=COLORS[name], marker=MARKERS[name],
                markersize=4, linewidth=1.8, label=EXP_NAMES[name],
                markevery=max(1, len(df) // 10))
    ax.set_xlabel("Communication round (FL)  /  Epoch (Centralized)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, weight="bold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="lower right")


def gap_table(histories: dict, metric: str) -> pd.DataFrame:
    a = histories["iid"][["round", metric]].rename(columns={metric: "iid"})
    b = histories["noniid"][["round", metric]].rename(columns={metric: "noniid"})
    m = a.merge(b, on="round")
    m["gap"] = m["iid"] - m["noniid"]
    return m


def plot_gap(ax, histories: dict, metric: str, ylabel: str, title: str):
    m = gap_table(histories, metric)
    ax.plot(m["round"], m["gap"], color="#6a3d9a", marker="o", markersize=4, linewidth=1.8)
    ax.axhline(0.0, color="black", linewidth=1, linestyle="--")
    ax.fill_between(m["round"], 0, m["gap"], where=m["gap"] >= 0, color="#6a3d9a", alpha=0.15)
    ax.fill_between(m["round"], 0, m["gap"], where=m["gap"] < 0, color="#ff7f0e", alpha=0.2)
    ax.set_xlabel("Communication round")
    ax.set_ylabel(ylabel)
    ax.set_title(title, weight="bold")
    ax.grid(alpha=0.3)
    return m


def plot_confusion(cm, classes, title, path: Path):
    from sklearn.metrics import ConfusionMatrixDisplay
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ConfusionMatrixDisplay(confusion_matrix=np.asarray(cm), display_labels=classes).plot(
        ax=ax, cmap="Blues", values_format="d", colorbar=True)
    ax.set_title(title, fontsize=13, weight="bold")
    ax.set_xlabel("Predicted AAMI class")
    ax.set_ylabel("True AAMI class")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_roc_pr(results: dict, classes, path: Path):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    for col, key in enumerate(("iid", "noniid", "centralized")):
        y_true = results[key]["final"]["y_true"]
        probs = results[key]["final"]["probs"]
        ax_roc, ax_pr = axes[0, col], axes[1, col]
        for c, cls in enumerate(classes):
            y_bin = (y_true == c).astype(int)
            fpr, tpr, _ = roc_curve(y_bin, probs[:, c])
            ax_roc.plot(fpr, tpr, linewidth=1.4, label=cls)
            prec, rec, _ = precision_recall_curve(y_bin, probs[:, c])
            ax_pr.plot(rec, prec, linewidth=1.4, label=cls)
        ax_roc.plot([0, 1], [0, 1], "k--", linewidth=0.8)
        ax_roc.set_title(f"{EXP_NAMES[key]} - ROC (macro AUC={results[key]['final']['roc_auc_macro']:.3f})",
                         fontsize=10, weight="bold")
        ax_roc.set_xlabel("False positive rate")
        ax_roc.set_ylabel("True positive rate")
        ax_roc.grid(alpha=0.3)
        ax_roc.legend(fontsize=8, loc="lower right")
        ax_pr.set_title(f"{EXP_NAMES[key]} - PR (macro AP={results[key]['final']['pr_auc_macro']:.3f})",
                        fontsize=10, weight="bold")
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.grid(alpha=0.3)
        ax_pr.legend(fontsize=8, loc="upper right")
    fig.suptitle("One-vs-Rest ROC and Precision-Recall curves on the held-out patient test set",
                 fontsize=14, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


BAR_LABELS = ["Accuracy", "Prec (M)", "Prec (W)", "Rec (M)", "Rec (W)",
              "F1 (M)", "F1 (W)", "ROC-AUC", "PR-AUC"]


def plot_comparison_bar(ax, summary: pd.DataFrame):
    x = np.arange(len(METRIC_COLS))
    width = 0.26
    for i, (_, row) in enumerate(summary.iterrows()):
        key = row["experiment"]
        vals = [float(row[m]) for m in METRIC_COLS]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=EXP_NAMES[key],
                      color=COLORS[key], edgecolor="white")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(BAR_LABELS, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score on test set")
    ax.set_title("Final test performance comparison", weight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")


def plot_overview(summary: pd.DataFrame, summary_pretty: pd.DataFrame, histories: dict,
                  gap_acc: pd.DataFrame, gap_f1: pd.DataFrame, path: Path):
    fig = plt.figure(figsize=(20, 15))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.85, 1.25, 1.25], hspace=0.38, wspace=0.18)
    fig.suptitle("Privacy-Preserving Federated Learning for ECG Arrhythmia Classification - Results Overview",
                 fontsize=17, weight="bold", y=0.985)

    ax = fig.add_subplot(gs[0, :])
    ax.axis("off")
    tab = ax.table(cellText=summary_pretty.astype(str).values,
                   colLabels=list(summary_pretty.columns), loc="center", cellLoc="center")
    tab.auto_set_font_size(False)
    tab.set_fontsize(10.5)
    tab.scale(1.0, 1.75)
    for (r, c), cell in tab.get_celld().items():
        cell.set_edgecolor("#b8c4d0")
        if r == 0:
            cell.set_facecolor("#1f3a5f")
            cell.set_text_props(color="white", weight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#eef3f8")
    ax.set_title("Final test metrics (held-out patients, 5 AAMI classes)", fontsize=12, weight="bold", pad=6)

    ax1 = fig.add_subplot(gs[1, 0])
    plot_curve(ax1, histories, "accuracy", "Test accuracy", "Test accuracy vs. communication round")
    ax2 = fig.add_subplot(gs[1, 1])
    plot_curve(ax2, histories, "f1_macro", "Test Macro F1-score", "Test Macro F1 vs. communication round")
    ax3 = fig.add_subplot(gs[2, 0])
    plot_comparison_bar(ax3, summary)
    ax4 = fig.add_subplot(gs[2, 1])
    ax4.plot(gap_acc["round"], gap_acc["gap"], color="#1f77b4", marker="o", markersize=4,
             linewidth=1.8, label="Accuracy gap (IID - Non-IID)")
    ax4.plot(gap_f1["round"], gap_f1["gap"], color="#d62728", marker="s", markersize=4,
             linewidth=1.8, label="Macro F1 gap (IID - Non-IID)")
    ax4.axhline(0, color="black", linestyle="--", linewidth=1)
    ax4.set_xlabel("Communication round")
    ax4.set_ylabel("Gap (positive = IID better)")
    ax4.set_title("IID vs. Non-IID performance gap across rounds", weight="bold")
    ax4.grid(alpha=0.3)
    ax4.legend(fontsize=8, loc="best")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    t_start = time.time()
    for d in (RESULTS, FIG, CKPT):
        d.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(CONFIG["torch_threads"])
    set_seed(CONFIG["seed"])

    meta = json.loads((PROCESSED / "meta.json").read_text())
    classes = meta["classes"]
    data = np.load(PROCESSED / "beats.npz")
    X, y, is_test = data["X"], data["y"], data["is_test"]
    X_train, y_train = X[~is_test], y[~is_test]
    X_test, y_test = X[is_test], y[is_test]
    X_test_t, y_test_t = to_tensor_x(X_test), to_tensor_y(y_test)

    base_weights = class_weights_from_labels(y_train, CONFIG["n_classes"])
    power = CONFIG["class_weight_power"]
    class_weights = base_weights ** power
    class_weights = class_weights / class_weights.mean()
    pd.DataFrame({"class": classes, "train_beats": np.bincount(y_train, minlength=5),
                  "balanced_weight": base_weights, "used_weight": class_weights}).to_csv(
        RESULTS / "class_weights.csv", index=False)

    model_probe = ECGCNN(n_classes=CONFIG["n_classes"], dropout=CONFIG["dropout"])
    n_params = count_parameters(model_probe)
    print(f"Model: ECGCNN, trainable parameters = {n_params}")
    print("Class weights used:", dict(zip(classes, np.round(class_weights, 4))))
    print(f"Train beats: {len(y_train)} | Test beats: {len(y_test)} | "
          f"Train patients: {len(meta['train_records'])} | Test patients: {len(meta['test_records'])}")

    # ---------------- client partitions (IID and Non-IID) ----------------
    K = CONFIG["n_clients"]
    shards_iid = partition_iid(y_train, K, CONFIG["seed"])
    shards_noniid = partition_noniid(y_train, K, CONFIG["noniid_alpha"], CONFIG["seed"])
    clients, dist_rows = {}, []
    for name, shards in (("iid", shards_iid), ("noniid", shards_noniid)):
        clients[name], rows = build_clients(y_train, shards, CONFIG["val_frac"], CONFIG["seed"])
        for r in rows:
            r["partition"] = name
        dist_rows.extend(rows)
    dist_df = pd.DataFrame(dist_rows)[["partition", "client", "n_shard", "n_local_train",
                                       "n_local_val", "class_N", "class_S", "class_V",
                                       "class_F", "class_Q"]]
    dist_df.to_csv(RESULTS / "client_distributions.csv", index=False)
    print("\nClient class distributions (total beats per client shard):")
    print(dist_df.to_string(index=False))

    train_data = {"X": X_train, "y": y_train, "class_weights": class_weights}

    # ---------------- run experiments ----------------
    results, histories = {}, {}
    run_order = ["iid", "noniid", "centralized"]
    for key in run_order:
        print(f"\n=== Running {EXP_NAMES[key]} ===", flush=True)
        t0 = time.time()
        if key in ("iid", "noniid"):
            model, history, final = run_federated(
                train_data, clients[key], X_test_t, y_test_t,
                {**CONFIG, "class_weights": class_weights})
        else:
            tr_idx, va_idx = stratified_split_indices(y_train, CONFIG["val_frac"], CONFIG["seed"])
            central_train = {"X": X_train[tr_idx], "y": y_train[tr_idx],
                             "class_weights": class_weights}
            central_val = {"X": X_train[va_idx], "y": y_train[va_idx]}
            model, history, final = run_centralized(
                central_train, central_val, X_test_t, y_test_t, CONFIG)
        torch.save(model.state_dict(), CKPT / f"model_{key}.pt")
        histories[key] = history_df(history, EXP_NAMES[key])
        histories[key].to_csv(RESULTS / f"history_{key}.csv", index=False)
        results[key] = {"final": final, "epochs": time.time() - t0}
        np.savez_compressed(RESULTS / f"predictions_{key}.npz",
                            y_true=final["y_true"], y_pred=final["y_pred"], probs=final["probs"])
        print(f"Finished {EXP_NAMES[key]} in {(time.time() - t0) / 60:.1f} min", flush=True)

    # ---------------- tables / CSVs ----------------
    summary_rows, per_class_rows, cm_rows = [], [], []
    for key in run_order:
        final = results[key]["final"]
        summary_rows.append({"experiment": key, "Experiment": EXP_NAMES[key],
                             **{m: final[m] for m in METRIC_COLS},
                             "n_params": n_params,
                             "train_time_min": round(results[key]["epochs"] / 60, 2)})
        for pc in final["per_class"]:
            per_class_rows.append({"experiment": key, "Experiment": EXP_NAMES[key],
                                   "class": classes[pc["class_id"]],
                                   "precision": pc["precision"], "recall": pc["recall"],
                                   "f1": pc["f1"], "support": pc["support"]})
        cm = np.asarray(final["confusion_matrix"])
        for i, cls in enumerate(classes):
            cm_rows.append({"experiment": key, "Experiment": EXP_NAMES[key], "true_class": cls,
                            **{f"pred_{c}": int(cm[i, j]) for j, c in enumerate(classes)}})

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(RESULTS / "metrics_summary.csv", index=False, float_format="%.6f")
    per_class = pd.DataFrame(per_class_rows)
    per_class.to_csv(RESULTS / "per_class_metrics.csv", index=False, float_format="%.6f")
    cm_df = pd.DataFrame(cm_rows)
    cm_df.to_csv(RESULTS / "confusion_matrices.csv", index=False)
    all_history = pd.concat([histories[k] for k in run_order], ignore_index=True)
    all_history.to_csv(RESULTS / "training_history.csv", index=False, float_format="%.6f")

    gap_acc = gap_table(histories, "accuracy")
    gap_f1 = gap_table(histories, "f1_macro")
    gap_out = gap_acc.rename(columns={"iid": "accuracy_iid", "noniid": "accuracy_noniid",
                                      "gap": "accuracy_gap"})
    gap_out["f1_macro_iid"] = gap_f1["iid"]
    gap_out["f1_macro_noniid"] = gap_f1["noniid"]
    gap_out["f1_macro_gap"] = gap_f1["gap"]
    gap_out.to_csv(RESULTS / "iid_noniid_gap.csv", index=False, float_format="%.6f")

    config_out = {**CONFIG, "test_records": meta["test_records"],
                  "train_records": meta["train_records"], "model": "ECGCNN",
                  "n_params": n_params, "classes": classes,
                  "total_epochs_centralized": CONFIG["n_rounds"] * CONFIG["local_epochs"],
                  "class_weights": dict(zip(classes, class_weights.tolist()))}
    (RESULTS / "experiment_config.json").write_text(json.dumps(config_out, indent=2))

    # Pretty tables
    summary_pretty = pd.DataFrame({
        "Experiment": summary["Experiment"],
        "Accuracy": summary["accuracy"].map("{:.4f}".format),
        "Precision (M)": summary["precision_macro"].map("{:.4f}".format),
        "Precision (W)": summary["precision_weighted"].map("{:.4f}".format),
        "Recall (M)": summary["recall_macro"].map("{:.4f}".format),
        "Recall (W)": summary["recall_weighted"].map("{:.4f}".format),
        "F1 (M)": summary["f1_macro"].map("{:.4f}".format),
        "F1 (W)": summary["f1_weighted"].map("{:.4f}".format),
        "ROC-AUC": summary["roc_auc_macro"].map("{:.4f}".format),
        "PR-AUC": summary["pr_auc_macro"].map("{:.4f}".format),
    })
    per_class_pretty = pd.DataFrame({
        "Experiment": per_class["Experiment"], "Class": per_class["class"],
        "Precision": per_class["precision"].map("{:.4f}".format),
        "Recall": per_class["recall"].map("{:.4f}".format),
        "F1": per_class["f1"].map("{:.4f}".format), "Support": per_class["support"],
    })
    save_table_png(summary_pretty, FIG / "table_metrics_summary.png",
                   "Final Test Metrics - IID FedAvg vs. Non-IID FedAvg vs. Centralized",
                   figsize=(16, 2.9), fontsize=11)
    save_table_png(per_class_pretty, FIG / "table_per_class_metrics.png",
                   "Per-Class Test Metrics (AAMI classes)", figsize=(10, 7.4), fontsize=10)

    # ---------------- figures ----------------
    for key in run_order:
        final = results[key]["final"]
        plot_confusion(final["confusion_matrix"], classes,
                       f"{EXP_NAMES[key]} - Confusion Matrix (Test)\n"
                       f"Accuracy={final['accuracy']:.4f}, Macro F1={final['f1_macro']:.4f}",
                       FIG / f"confusion_matrix_{key}.png")

    for metric, ylabel, title, fname in (
        ("accuracy", "Test accuracy", "Test accuracy vs. communication round", "curve_accuracy.png"),
        ("f1_macro", "Test Macro F1-score", "Test Macro F1-score vs. communication round", "curve_macro_f1.png"),
        ("f1_weighted", "Test Weighted F1-score", "Test Weighted F1-score vs. communication round", "curve_weighted_f1.png"),
    ):
        fig, ax = plt.subplots(figsize=(8.6, 5.4))
        plot_curve(ax, histories, metric, ylabel, title)
        fig.tight_layout()
        fig.savefig(FIG / fname, dpi=180, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    tmp = plot_gap(ax, histories, "accuracy", "Accuracy gap (IID - Non-IID)", "IID vs. Non-IID accuracy gap")
    fig.tight_layout()
    fig.savefig(FIG / "gap_accuracy.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    tmp = plot_gap(ax, histories, "f1_macro", "Macro F1 gap (IID - Non-IID)", "IID vs. Non-IID macro F1 gap")
    fig.tight_layout()
    fig.savefig(FIG / "gap_macro_f1.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13.5, 5.8))
    plot_comparison_bar(ax, summary)
    fig.tight_layout()
    fig.savefig(FIG / "comparison_bars.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    plot_roc_pr(results, classes, FIG / "roc_pr_curves.png")
    plot_overview(summary, summary_pretty, histories, gap_acc, gap_f1,
                  FIG / "results_overview.png")

    # Console summary
    print("\n================ FINAL TEST RESULTS ================")
    print(summary_pretty.to_string(index=False))
    print("\nPer-class metrics:")
    print(per_class_pretty.to_string(index=False))
    print("\nClient shard distributions:")
    print(dist_df.to_string(index=False))
    for key in ("iid", "noniid"):
        df = histories[key]
        last = df.iloc[-1]
        print(f"{EXP_NAMES[key]}: round {int(last['round'])} "
              f"acc={last['accuracy']:.4f} macro-F1={last['f1_macro']:.4f} "
              f"weighted-F1={last['f1_weighted']:.4f}")
    print(f"\nAll outputs saved under: {RESULTS}")
    print(f"Total runtime: {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
