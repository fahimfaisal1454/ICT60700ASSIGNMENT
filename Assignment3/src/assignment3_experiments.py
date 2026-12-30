"""Assignment 3 experiments: Plain FedAvg, FedAvg + ZKP, FedAvg + ZKP + OT.

Reuses Assignment 2's MIT-BIH preprocessing output, ECGCNN, local training,
FedAvg aggregation and IID client partition (seed 42). All three configurations
use the same data, model initialisation, client partition, hyperparameters,
20 communication rounds (2 local epochs each) and held-out test patients.

Security layers are wrappers around the same federated mathematics:
  * ZKP: every client commits to its local state_dict with SHA-256 and submits
    a Schnorr proof (src/zkp.py) bound to client_id, round and commitment.
    The server verifies proof + commitment + state structure BEFORE adding a
    submission to the FedAvg aggregation list.
  * OT: the server delivers the global model to each client as 5 layer-block
    slices via 5 independent 1-out-of-5 Chou-Orlandi OTs (src/oblivious_transfer.py)
    in a client-chosen secret order. Messages are protected with HKDF-SHA256
    derived AES-256-GCM keys (nonce + session/index AAD). The client reconstructs
    the exact global state_dict before local training; FedAvg math is unchanged.

Run:  python src/assignment3_experiments.py
"""
import copy
import json
import secrets
import time
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from federated import (class_weight_tensor, cosine_lr, evaluate, fedavg,
                       local_validation, to_tensor_x, to_tensor_y, train_local)
from model import (ECGCNN, class_weights_from_labels, count_parameters,
                   merge_state_dict_slices, partition_iid, set_seed,
                   split_state_dict_slices, state_dict_to_bytes,
                   stratified_split_indices)
from oblivious_transfer import (OTReceiver, OTSender, ot_communication_bytes)
from zkp import (SchnorrProof, commit_state_dict_hex, generate_keypair,
                 prove_update, verify_update_proof)

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "processed"
RESULTS = ROOT / "results"
METRICS_DIR = RESULTS / "metrics"
FIG_DIR = RESULTS / "figures"
LOG_DIR = RESULTS / "logs"
SEC_DIR = RESULTS / "security_tests"
CKPT_DIR = RESULTS / "checkpoints"

# Same FL configuration as Assignment 2 (IID FedAvg run), so Plain FedAvg here
# reproduces Assignment 2's IID experiment.
CONFIG = {
    "seed": 42,
    "n_clients": 5,
    "participation": 1.0,
    "n_rounds": 20,
    "local_epochs": 2,
    "batch_size": 256,
    "lr": 5e-4,
    "weight_decay": 1e-3,
    "dropout": 0.2,
    "val_frac": 0.15,
    "n_classes": 5,
    "torch_threads": 4,
    "class_weight_power": 0.5,
    "ot_slices": 5,
}
MODES = [("plain", "Plain FedAvg"), ("zkp", "FedAvg + ZKP"), ("zkp_ot", "FedAvg + ZKP + OT")]
MODE_NAMES = dict(MODES)
METRIC_COLS = ["accuracy", "precision_macro", "precision_weighted", "recall_macro",
               "recall_weighted", "f1_macro", "f1_weighted", "roc_auc_macro", "pr_auc_macro"]
ATTACK_TYPES = ["forged_proof", "modified_update", "tampered_commitment", "malformed_state"]
COLORS = {"plain": "#4c72b0", "zkp": "#55a868", "zkp_ot": "#c44e52"}
MARKERS = {"plain": "o", "zkp": "s", "zkp_ot": "^"}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def validate_state_dict_structure(candidate, template):
    """Check keys, shapes, dtypes and finiteness before accepting a model update."""
    if not isinstance(candidate, dict):
        return False, "not a state_dict mapping"
    if list(candidate.keys()) != list(template.keys()):
        return False, "state_dict keys mismatch"
    for key, ref in template.items():
        tensor = candidate[key]
        if not torch.is_tensor(tensor):
            return False, f"{key} is not a tensor"
        if tuple(tensor.shape) != tuple(ref.shape) or tensor.dtype != ref.dtype:
            return False, f"{key} shape/dtype mismatch"
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
            return False, f"{key} contains non-finite values"
    return True, "ok"


def _clone_with_delta(state_dict, delta=0.01) -> OrderedDict:
    """Copy a state_dict and perturb the first floating-point entry (attack helper)."""
    out = OrderedDict()
    changed = False
    for key, value in state_dict.items():
        clone = value.detach().clone()
        if not changed and clone.is_floating_point():
            clone.view(-1)[0] += delta
            changed = True
        out[key] = clone
    return out


def _malformed_state(state_dict) -> OrderedDict:
    """Drop the last tensor (valid proof can still be made, structure is invalid)."""
    items = list(state_dict.items())[:-1]
    return OrderedDict((k, v.detach().clone()) for k, v in items)


def _flip_hex(value: str) -> str:
    return ("0" if value[0] != "0" else "1") + value[1:]


def build_clients(y_train: np.ndarray, shards: list, val_frac: float, seed: int):
    """Stratified 85/15 local train/val split per client (same as Assignment 2)."""
    clients, dist_rows = [], []
    for k, shard in enumerate(shards):
        tr_local, va_local = stratified_split_indices(y_train[shard], val_frac, seed + 100 + k)
        clients.append({"train_idx": shard[tr_local], "val_idx": shard[va_local]})
        counts = np.bincount(y_train[shard], minlength=5)
        dist_rows.append({"client": k + 1, "n_shard": len(shard), "n_local_train": len(tr_local),
                          "n_local_val": len(va_local),
                          **{f"class_{c}": int(counts[i]) for i, c in enumerate("NSVFQ")}})
    return clients, dist_rows


def _initial_eval_row(model, X_test, y_test, n_classes):
    m = evaluate(model, X_test, y_test, n_classes)
    m.update({"round": 0, "lr": np.nan, "train_loss": np.nan, "val_loss": np.nan,
              "val_accuracy": np.nan, "round_time_s": 0.0, "accepted_clients": 0,
              "zkp_prove_ms_mean": np.nan, "zkp_verify_ms_mean": np.nan,
              "ot_ms_round": 0.0, "ot_bytes_round": 0, "invalid_attempts": 0,
              "invalid_rejected": 0})
    return m


# --------------------------------------------------------------------------- #
# Core FL loop for one configuration
# --------------------------------------------------------------------------- #
def run_fl_experiment(mode: str, train_data: dict, clients: list, X_test: torch.Tensor,
                      y_test: torch.Tensor, config: dict, verbose: bool = True) -> dict:
    """Run one federated configuration ('plain', 'zkp', 'zkp_ot') and collect metrics."""
    if mode not in ("plain", "zkp", "zkp_ot"):
        raise ValueError(f"unknown mode {mode}")
    use_zkp = mode in ("zkp", "zkp_ot")
    use_ot = mode == "zkp_ot"
    set_seed(config["seed"])
    n_classes = config["n_classes"]
    n_rounds, local_epochs = config["n_rounds"], config["local_epochs"]
    cw = class_weight_tensor(train_data["class_weights"])

    client_data = []
    for c in clients:
        tr, va = c["train_idx"], c["val_idx"]
        client_data.append({
            "X_tr": to_tensor_x(train_data["X"][tr]), "y_tr": to_tensor_y(train_data["y"][tr]),
            "X_va": to_tensor_x(train_data["X"][va]), "y_va": to_tensor_y(train_data["y"][va]),
        })
    client_ids = [f"client_{k + 1}" for k in range(len(clients))]

    # Client long-term Schnorr key pairs; only public keys go to the server registry.
    key_pairs = {cid: generate_keypair() for cid in client_ids} if use_zkp else {}
    registry = {cid: y for cid, (x, y) in key_pairs.items()}
    secret_keys = {cid: x for cid, (x, y) in key_pairs.items()}

    t_run_start = time.perf_counter()
    global_model = ECGCNN(n_classes=n_classes, dropout=config["dropout"]).to("cpu")
    template_sd = OrderedDict((k, v.detach().clone()) for k, v in global_model.state_dict().items())
    history = [_initial_eval_row(global_model, X_test, y_test, n_classes)]
    if verbose:
        print(f"[{mode}] round 0 (init): test acc={history[0]['accuracy']:.4f} "
              f"macro-F1={history[0]['f1_macro']:.4f}", flush=True)

    proof_rows, ot_rows, attack_rows = [], [], []
    zkp_prove_ms_total = zkp_verify_ms_total = 0.0
    n_valid_proofs = 0
    ot_ms_total = 0.0
    ot_count = 0
    ot_bytes_total = 0
    invalid_attempts = invalid_rejected = 0
    n_slices = config.get("ot_slices", 5)

    for r in range(1, n_rounds + 1):
        t_round = time.perf_counter()
        lr_r = cosine_lr(config["lr"], r, n_rounds)
        global_sd = OrderedDict((k, v.detach().clone()) for k, v in global_model.state_dict().items())

        # Server-side OT payload: 5 serialized layer-block slices of the global model.
        slices, slice_names = ([], [])
        if use_ot:
            slices, slice_names = split_state_dict_slices(global_sd, expected_slices=n_slices)
            slice_bytes_per_ot = ot_communication_bytes(n_slices, slices)

        submissions = []          # valid submissions only (verified before aggregation)
        tr_losses, val_losses, val_accs, sizes = [], [], [], []
        round_prove_ms, round_verify_ms = [], []
        round_ot_ms, round_ot_bytes = 0.0, 0

        for k, cd in enumerate(client_data):
            cid = client_ids[k]
            client_ot_ms, client_ot_bytes = 0.0, 0
            if use_ot:
                # Receiver-chosen secret order; for each slice run a 1-out-of-N OT.
                secret_order = list(range(n_slices))
                secrets.SystemRandom().shuffle(secret_order)
                retrieved = {}
                for step, chosen in enumerate(secret_order):
                    t0 = time.perf_counter()
                    sender = OTSender(slices)
                    A = sender.first_message()
                    t1 = time.perf_counter()
                    receiver = OTReceiver(n_slices, chosen)
                    B = receiver.choose_message(A)
                    t2 = time.perf_counter()
                    ciphertexts = sender.encrypt(B)
                    t3 = time.perf_counter()
                    message = receiver.decrypt(ciphertexts)
                    t4 = time.perf_counter()
                    if message != slices[chosen]:
                        raise RuntimeError("OT correctness failure: wrong slice recovered")
                    retrieved[chosen] = message
                    nbytes = slice_bytes_per_ot
                    total_ms = (t4 - t0) * 1000.0
                    sender_ms = ((t1 - t0) + (t3 - t2)) * 1000.0
                    receiver_ms = ((t2 - t1) + (t4 - t3)) * 1000.0
                    client_ot_ms += total_ms
                    client_ot_bytes += nbytes
                    ot_rows.append({"round": r, "client": cid, "retrieval_step": step,
                                    "selected_slice_index": chosen, "selected_slice": slice_names[chosen],
                                    "sender_ms": sender_ms, "receiver_ms": receiver_ms,
                                    "ot_total_ms": total_ms, "ot_bytes": nbytes})
                reconstructed = merge_state_dict_slices([retrieved[i] for i in range(n_slices)])
                if state_dict_to_bytes(reconstructed) != state_dict_to_bytes(global_sd):
                    raise RuntimeError("OT slice reconstruction mismatch")
                # deepcopy preserves the model object (and torch RNG state); weights are
                # overwritten with the exact OT-reconstructed global state below.
                local = copy.deepcopy(global_model)
                local.load_state_dict(reconstructed)
                round_ot_ms += client_ot_ms
                round_ot_bytes += client_ot_bytes
                ot_count += n_slices
                ot_ms_total += client_ot_ms
                ot_bytes_total += client_ot_bytes
            else:
                local = copy.deepcopy(global_model)

            tr_loss = train_local(local, cd["X_tr"], cd["y_tr"], cw,
                                  epochs=local_epochs, batch_size=config["batch_size"],
                                  lr=lr_r, weight_decay=config["weight_decay"],
                                  seed=int(config["seed"]) + 1000 * r + k)
            va_loss, va_acc = local_validation(local, cd["X_va"], cd["y_va"], cw)
            tr_losses.append(tr_loss)
            val_losses.append(va_loss)
            val_accs.append(va_acc)

            update_sd = OrderedDict((key, val.detach().clone()) for key, val in local.state_dict().items())
            proof = None
            prove_ms = np.nan
            if use_zkp:
                t0 = time.perf_counter()
                proof = prove_update(secret_keys[cid], cid, r, update_sd)
                prove_ms = (time.perf_counter() - t0) * 1000.0
            submissions.append({"client_id": cid, "state_dict": update_sd, "proof": proof,
                                "n_train": len(cd["X_tr"]), "prove_ms": prove_ms})

        # ---------------- server verification BEFORE aggregation ----------------
        accepted_sds, accepted_sizes = [], []
        for sub in submissions:
            cid = sub["client_id"]
            if use_zkp:
                t0 = time.perf_counter()
                struct_ok, struct_reason = validate_state_dict_structure(sub["state_dict"], template_sd)
                if not struct_ok:
                    ok, reason = False, f"malformed state: {struct_reason}"
                else:
                    ok, reason = verify_update_proof(registry[cid], sub["proof"], sub["state_dict"],
                                                     expected_round=r, expected_client_id=cid)
                verify_ms = (time.perf_counter() - t0) * 1000.0
                proof_rows.append({"round": r, "client": cid, "prove_ms": sub["prove_ms"],
                                   "verify_ms": verify_ms, "accepted": bool(ok), "reason": reason})
                if not ok:
                    raise RuntimeError(f"honest client {cid} rejected in round {r}: {reason}")
                zkp_prove_ms_total += sub["prove_ms"]
                zkp_verify_ms_total += verify_ms
                n_valid_proofs += 1
                round_prove_ms.append(sub["prove_ms"])
                round_verify_ms.append(verify_ms)
            else:
                ok, reason = True, "accepted (no verification in plain FedAvg)"
            if ok:
                accepted_sds.append(sub["state_dict"])
                accepted_sizes.append(sub["n_train"])

            # ---------------- simulated invalid submissions (ZKP modes) ----------------
            if use_zkp and cid == client_ids[0]:
                victim_pk = registry[cid]
                attacker_sk, _ = generate_keypair()
                valid_proof = sub["proof"]
                attacks = [
                    ("forged_proof", sub["state_dict"], valid_proof,
                     None),  # replaced below with attacker-signed proof
                    ("modified_update", _clone_with_delta(sub["state_dict"], 0.01), valid_proof, None),
                    ("tampered_commitment", sub["state_dict"],
                     replace(valid_proof, commitment=_flip_hex(valid_proof.commitment)), None),
                    ("malformed_state", _malformed_state(sub["state_dict"]),
                     prove_update(secret_keys[cid], cid, r, _malformed_state(sub["state_dict"])), None),
                ]
                attacks[0] = ("forged_proof", sub["state_dict"],
                              prove_update(attacker_sk, cid, r, sub["state_dict"]), None)
                for attack_type, cand_sd, cand_proof, _ in attacks:
                    t0 = time.perf_counter()
                    struct_ok, struct_reason = validate_state_dict_structure(cand_sd, template_sd)
                    if not struct_ok:
                        a_ok, a_reason = False, f"malformed state: {struct_reason}"
                    else:
                        a_ok, a_reason = verify_update_proof(victim_pk, cand_proof, cand_sd,
                                                             expected_round=r, expected_client_id=cid)
                    a_ms = (time.perf_counter() - t0) * 1000.0
                    invalid_attempts += 1
                    if not a_ok:
                        invalid_rejected += 1
                    attack_rows.append({"round": r, "client": cid, "attack_type": attack_type,
                                        "rejected": bool(not a_ok), "verify_ms": a_ms,
                                        "reason": a_reason})

        if not accepted_sds:
            raise RuntimeError(f"round {r}: no accepted updates")
        global_model.load_state_dict(fedavg(accepted_sds, accepted_sizes))
        row = evaluate(global_model, X_test, y_test, n_classes)
        row.update({
            "round": r, "lr": lr_r,
            "train_loss": float(np.average(tr_losses, weights=[len(cd["X_tr"]) for cd in client_data])),
            "val_loss": float(np.nanmean(val_losses)), "val_accuracy": float(np.nanmean(val_accs)),
            "round_time_s": time.perf_counter() - t_round,
            "accepted_clients": len(accepted_sds),
            "zkp_prove_ms_mean": float(np.mean(round_prove_ms)) if round_prove_ms else np.nan,
            "zkp_verify_ms_mean": float(np.mean(round_verify_ms)) if round_verify_ms else np.nan,
            "ot_ms_round": round_ot_ms if use_ot else 0.0,
            "ot_bytes_round": round_ot_bytes if use_ot else 0,
            "invalid_attempts": len(ATTACK_TYPES) if use_zkp else 0,
            "invalid_rejected": sum(1 for a in attack_rows if a["round"] == r and a["rejected"]) if use_zkp else 0,
        })
        history.append(row)
        if verbose:
            extra = ""
            if use_zkp:
                extra += (f" zkp(prove={row['zkp_prove_ms_mean']:.1f}ms, "
                          f"verify={row['zkp_verify_ms_mean']:.1f}ms)")
            if use_ot:
                extra += f" ot={round_ot_ms / 1000:.2f}s/{round_ot_bytes} B"
            if use_zkp:
                extra += f" attacks_rejected={row['invalid_rejected']}/{row['invalid_attempts']}"
            print(f"[{mode}] round {r:02d}: acc={row['accuracy']:.4f} "
                  f"macro-F1={row['f1_macro']:.4f} weighted-F1={row['f1_weighted']:.4f} "
                  f"round={row['round_time_s']:.1f}s{extra}", flush=True)

    final = evaluate(global_model, X_test, y_test, n_classes, detailed=True)
    total_time_s = time.perf_counter() - t_run_start
    summary = {
        "mode": mode, "experiment": MODE_NAMES[mode],
        "total_execution_time_s": total_time_s,
        "total_execution_time_min": total_time_s / 60.0,
        "zkp_prove_total_ms": zkp_prove_ms_total,
        "zkp_verify_total_ms": zkp_verify_ms_total,
        "zkp_prove_mean_ms": zkp_prove_ms_total / n_valid_proofs if n_valid_proofs else np.nan,
        "zkp_verify_mean_ms": zkp_verify_ms_total / n_valid_proofs if n_valid_proofs else np.nan,
        "zkp_proofs_verified": n_valid_proofs,
        "ot_total_ms": ot_ms_total,
        "ot_mean_ms": ot_ms_total / ot_count if ot_count else np.nan,
        "ot_count": ot_count,
        "ot_total_bytes": ot_bytes_total,
        "ot_bytes_per_ot": ot_bytes_total / ot_count if ot_count else np.nan,
        "ot_bytes_per_client_round": ot_bytes_total / (len(clients) * n_rounds) if ot_count else np.nan,
        "ot_total_mb": ot_bytes_total / (1024.0 * 1024.0),
        "invalid_attempts": invalid_attempts,
        "invalid_rejected": invalid_rejected,
        "invalid_update_rejection_rate": (invalid_rejected / invalid_attempts) if invalid_attempts else np.nan,
        "round_time_mean_s": float(pd.DataFrame(history)["round_time_s"].iloc[1:].mean()),
    }
    return {
        "mode": mode, "final": final, "history": pd.DataFrame(history), "summary": summary,
        "proof_rows": pd.DataFrame(proof_rows), "ot_rows": pd.DataFrame(ot_rows),
        "attack_rows": pd.DataFrame(attack_rows),
        "state_dict": OrderedDict((k, v.detach().clone()) for k, v in global_model.state_dict().items()),
        "total_slices": n_slices,
    }


# --------------------------------------------------------------------------- #
# Tables and figures
# --------------------------------------------------------------------------- #
def save_table_png(df: pd.DataFrame, path: Path, title: str, figsize, fontsize: int = 11):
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
            cell.set_facecolor("#1f3a5f")
            cell.set_text_props(color="white", weight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#eef3f8")
        if c == 0 and r > 0:
            cell.set_text_props(weight="bold")
    ax.set_title(title, fontsize=fontsize + 4, weight="bold", pad=14)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight", pad_inches=0.3, facecolor="white")
    plt.close(fig)


def plot_curves(histories: dict, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    for ax, metric, label in ((axes[0], "accuracy", "Test accuracy"),
                              (axes[1], "f1_macro", "Test Macro F1-score")):
        for mode, display in MODES:
            h = histories[mode]
            ax.plot(h["round"], h[metric], color=COLORS[mode], marker=MARKERS[mode],
                    markersize=4, linewidth=1.8, label=display,
                    markevery=max(1, len(h) // 10))
        ax.set_xlabel("Communication round")
        ax.set_ylabel(label)
        ax.set_title(f"{label} vs. communication round", weight="bold")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_comparison(summary: pd.DataFrame, path: Path):
    metrics = [("accuracy", "Accuracy"), ("precision_macro", "Precision (Macro)"),
               ("recall_macro", "Recall (Macro)"), ("f1_macro", "F1 (Macro)"),
               ("f1_weighted", "F1 (Weighted)"), ("roc_auc_macro", "ROC-AUC (Macro)")]
    x = np.arange(len(metrics))
    width = 0.26
    fig, ax = plt.subplots(figsize=(12.5, 5.6))
    for i, (_, row) in enumerate(summary.iterrows()):
        vals = [float(row[m]) for m, _ in metrics]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=row["experiment"],
                      color=COLORS[row["mode"]], edgecolor="white")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics], rotation=15, ha="right", fontsize=9)
    ax.set_ylim(0, 1.14)
    ax.set_ylabel("Score on held-out test set")
    ax.set_title("Final classification performance: Plain vs. +ZKP vs. +ZKP+OT", weight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_overhead(summary: pd.DataFrame, path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.0))
    modes = list(summary["mode"])
    labels = list(summary["experiment"])
    colors = [COLORS[m] for m in modes]

    # (a) total execution time (seconds)
    ax = axes[0]
    vals = summary["total_execution_time_s"].astype(float).to_numpy()
    bars = ax.bar(labels, vals, color=colors, edgecolor="white")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.01, f"{v:.0f}s\n({v/60:.1f} min)",
                ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Wall-clock seconds")
    ax.set_ylim(0, max(vals) * 1.18)
    ax.set_title("Total execution time", weight="bold")
    ax.tick_params(axis="x", rotation=12)
    ax.grid(axis="y", alpha=0.3)

    # (b) protocol overhead times (seconds)
    ax = axes[1]
    x = np.arange(len(modes))
    w = 0.35
    zkp_prove = (summary["zkp_prove_total_ms"].fillna(0).astype(float) / 1000.0).to_numpy()
    zkp_verify = (summary["zkp_verify_total_ms"].fillna(0).astype(float) / 1000.0).to_numpy()
    ot_time = (summary["ot_total_ms"].fillna(0).astype(float) / 1000.0).to_numpy()
    b1 = ax.bar(x - w / 2, zkp_prove + zkp_verify, w, label="ZKP prove + verify", color="#55a868", edgecolor="white")
    b2 = ax.bar(x + w / 2, ot_time, w, label="OT execution", color="#c44e52", edgecolor="white")
    for bars, vals_ in ((b1, zkp_prove + zkp_verify), (b2, ot_time)):
        for b, v in zip(bars, vals_):
            if v > 0:
                ax.text(b.get_x() + b.get_width() / 2, v + max(max(zkp_prove + zkp_verify), max(ot_time)) * 0.015,
                        f"{v:.1f}s", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12)
    ax.set_ylabel("Protocol time (seconds)")
    ax.set_ylim(0, max(max(zkp_prove + zkp_verify), max(ot_time), 1e-9) * 1.22)
    ax.set_title("Measured protocol overhead", weight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # (c) OT communication overhead
    ax = axes[2]
    mb = (summary["ot_total_bytes"].fillna(0).astype(float) / (1024.0 * 1024.0)).to_numpy()
    bars = ax.bar(labels, mb, color=colors, edgecolor="white")
    for b, v in zip(bars, mb):
        ax.text(b.get_x() + b.get_width() / 2, v + max(mb) * 0.015,
                (f"{v:.1f} MB" if v > 0 else "0 MB"), ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("OT bytes sent (MiB)")
    ax.set_ylim(0, max(mb) * 1.18 if max(mb) > 0 else 1)
    ax.set_title("OT communication overhead", weight="bold")
    ax.tick_params(axis="x", rotation=12)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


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


def plot_overview(summary_pretty: pd.DataFrame, overhead_pretty: pd.DataFrame, histories: dict,
                  path: Path):
    fig = plt.figure(figsize=(20, 13.5))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.8, 1.2, 1.25], hspace=0.42, wspace=0.18)
    fig.suptitle("Assignment 3 - ZKP & Oblivious Transfer in Federated ECG Learning: Results Overview",
                 fontsize=17, weight="bold", y=0.985)

    for row, (df, title) in enumerate((
            (summary_pretty, "Final classification metrics on held-out patient test set"),
            (overhead_pretty, "Protocol overhead, rejection rate and execution time"))):
        ax = fig.add_subplot(gs[row, :])
        ax.axis("off")
        tab = ax.table(cellText=df.astype(str).values, colLabels=list(df.columns),
                       loc="center", cellLoc="center")
        tab.auto_set_font_size(False)
        tab.set_fontsize(9.5 if row == 0 else 9.0)
        tab.auto_set_column_width(col=list(range(len(df.columns))))
        tab.scale(1.0, 1.65)
        for (r, c), cell in tab.get_celld().items():
            cell.set_edgecolor("#b8c4d0")
            if r == 0:
                cell.set_facecolor("#1f3a5f")
                cell.set_text_props(color="white", weight="bold")
            elif r % 2 == 0:
                cell.set_facecolor("#eef3f8")
        ax.set_title(title, fontsize=11.5, weight="bold", pad=6)

    ax1 = fig.add_subplot(gs[2, 0])
    for mode, display in MODES:
        h = histories[mode]
        ax1.plot(h["round"], h["accuracy"], color=COLORS[mode], marker=MARKERS[mode],
                 markersize=4, linewidth=1.8, label=display, markevery=2)
        ax1.plot(h["round"], h["f1_macro"], color=COLORS[mode], marker=MARKERS[mode],
                 markersize=4, linewidth=1.8, linestyle="--", alpha=0.65, markevery=2)
    ax1.set_xlabel("Communication round")
    ax1.set_ylabel("Score (solid = accuracy, dashed = macro F1)")
    ax1.set_title("Test accuracy and Macro F1 across rounds", weight="bold")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8, loc="lower right")

    ax2 = fig.add_subplot(gs[2, 1])
    modes = list(summary_pretty["Experiment"])
    short = ["Plain", "+ZKP", "+ZKP+OT"]
    x = np.arange(3)
    ovh = overhead_pretty
    vals = ovh["Total time (min)"].astype(float).to_numpy()
    vals2 = ovh["Protocol overhead (s)"].astype(float).to_numpy()
    b1 = ax2.bar(x - 0.2, vals, 0.38, label="Total execution time (min)", color="#4c72b0", edgecolor="white")
    ax2.set_ylabel("Total execution time (min)", color="#4c72b0")
    ax2.set_ylim(0, max(vals) * 1.25)
    for b, v in zip(b1, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.015, f"{v:.1f} min",
                 ha="center", va="bottom", fontsize=8, color="#4c72b0")
    ax2b = ax2.twinx()
    b2 = ax2b.bar(x + 0.2, vals2, 0.38, label="Protocol overhead (s)", color="#c44e52", edgecolor="white")
    ax2b.set_ylabel("Protocol overhead (seconds)", color="#c44e52")
    ax2b.set_ylim(0, max(max(vals2), 1) * 1.3)
    for b, v in zip(b2, vals2):
        ax2b.text(b.get_x() + b.get_width() / 2, v + max(max(vals2), 1) * 0.02, f"{v:.1f} s",
                  ha="center", va="bottom", fontsize=8, color="#c44e52")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short)
    ax2.set_title("Execution time and protocol overhead", weight="bold")
    ax2.grid(axis="y", alpha=0.25)
    lines = [b1, b2]
    ax2.legend(lines, [l.get_label() for l in lines], fontsize=8, loc="upper left")

    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def pretty_summary(summary: pd.DataFrame) -> pd.DataFrame:
    def fmt(v):
        return "N/A" if pd.isna(v) else f"{float(v):.4f}"
    return pd.DataFrame({
        "Experiment": summary["experiment"],
        "Accuracy": summary["accuracy"].map(fmt),
        "Precision (M)": summary["precision_macro"].map(fmt),
        "Precision (W)": summary["precision_weighted"].map(fmt),
        "Recall (M)": summary["recall_macro"].map(fmt),
        "Recall (W)": summary["recall_weighted"].map(fmt),
        "F1 (M)": summary["f1_macro"].map(fmt),
        "F1 (W)": summary["f1_weighted"].map(fmt),
        "ROC-AUC": summary["roc_auc_macro"].map(fmt),
        "PR-AUC": summary["pr_auc_macro"].map(fmt),
    })


def pretty_overhead(summary: pd.DataFrame) -> pd.DataFrame:
    def fmt(v, nd=2):
        return "N/A" if pd.isna(v) else f"{float(v):.{nd}f}"
    zkp_total_s = (summary["zkp_prove_total_ms"].fillna(0) + summary["zkp_verify_total_ms"].fillna(0)) / 1000.0
    ot_total_s = summary["ot_total_ms"].fillna(0) / 1000.0
    return pd.DataFrame({
        "Experiment": summary["experiment"],
        "ZKP prove (ms/proof)": summary["zkp_prove_mean_ms"].map(lambda v: fmt(v, 1)),
        "ZKP verify (ms/proof)": summary["zkp_verify_mean_ms"].map(lambda v: fmt(v, 1)),
        "ZKP total (s)": zkp_total_s.map(lambda v: fmt(v, 1)),
        "OT total (s)": ot_total_s.map(lambda v: fmt(v, 1)),
        "Protocol overhead (s)": (zkp_total_s + ot_total_s).map(lambda v: fmt(v, 1)),
        "OT total (MiB)": summary["ot_total_mb"].fillna(0).map(lambda v: fmt(v, 2)),
        "Invalid rejected": [f"{int(r)}/{int(a)}" if int(a) > 0 else "N/A"
                             for r, a in zip(summary["invalid_rejected"].fillna(0), summary["invalid_attempts"].fillna(0))],
        "Rejection rate": summary["invalid_update_rejection_rate"].map(fmt),
        "Total time (min)": summary["total_execution_time_min"].map(lambda v: fmt(v, 2)),
    })


def main():
    t_all = time.perf_counter()
    for d in (PROCESSED, METRICS_DIR, FIG_DIR, LOG_DIR, SEC_DIR, CKPT_DIR):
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
    class_weights = base_weights ** CONFIG["class_weight_power"]
    class_weights = class_weights / class_weights.mean()
    pd.DataFrame({"class": classes, "train_beats": np.bincount(y_train, minlength=5),
                  "balanced_weight": base_weights, "used_weight": class_weights}).to_csv(
        METRICS_DIR / "class_weights.csv", index=False)

    n_params = count_parameters(ECGCNN(n_classes=CONFIG["n_classes"], dropout=CONFIG["dropout"]))
    print(f"Model: ECGCNN, trainable parameters = {n_params}")
    print("Class weights used:", dict(zip(classes, np.round(class_weights, 4))))
    print(f"Train beats: {len(y_train)} | Test beats: {len(y_test)} | "
          f"Train patients: {len(meta['train_records'])} | Test patients: {len(meta['test_records'])}")

    # Identical IID partition and local train/val split for all three configurations.
    shards = partition_iid(y_train, CONFIG["n_clients"], CONFIG["seed"])
    clients, dist_rows = build_clients(y_train, shards, CONFIG["val_frac"], CONFIG["seed"])
    dist_df = pd.DataFrame(dist_rows)
    dist_df.insert(0, "partition", "iid")
    dist_df.to_csv(METRICS_DIR / "client_distributions.csv", index=False)
    print("\nClient class distributions (IID, identical for all three configurations):")
    print(dist_df.to_string(index=False))
    train_data = {"X": X_train, "y": y_train, "class_weights": class_weights}

    results, histories = {}, {}
    for mode, display in MODES:
        print(f"\n=== Running {display} ===", flush=True)
        res = run_fl_experiment(mode, train_data, clients, X_test_t, y_test_t, CONFIG, verbose=True)
        results[mode] = res
        histories[mode] = res["history"]
        torch.save(res["state_dict"], CKPT_DIR / f"model_{mode}.pt")
        res["history"].to_csv(METRICS_DIR / f"history_{mode}.csv", index=False)
        np.savez_compressed(METRICS_DIR / f"predictions_{mode}.npz",
                            y_true=res["final"]["y_true"], y_pred=res["final"]["y_pred"],
                            probs=res["final"]["probs"])
        if len(res["proof_rows"]):
            res["proof_rows"].to_csv(METRICS_DIR / f"zkp_valid_proofs_{mode}.csv", index=False)
        if len(res["attack_rows"]):
            res["attack_rows"].to_csv(METRICS_DIR / f"zkp_attacks_in_loop_{mode}.csv", index=False)
        if len(res["ot_rows"]):
            res["ot_rows"].to_csv(METRICS_DIR / f"ot_transfers_{mode}.csv", index=False)
        s = res["summary"]
        print(f"Finished {display} in {s['total_execution_time_s']:.1f} s "
              f"({s['total_execution_time_min']:.2f} min) | final acc={res['final']['accuracy']:.4f} "
              f"macro-F1={res['final']['f1_macro']:.4f}", flush=True)

    # ---------------- summary / metrics CSVs ----------------
    summary_rows, per_class_rows, cm_rows = [], [], []
    for mode, display in MODES:
        final = results[mode]["final"]
        s = results[mode]["summary"]
        summary_rows.append({
            "mode": mode, "experiment": display,
            **{m: final[m] for m in METRIC_COLS},
            "n_params": n_params,
            **{k: s[k] for k in ("zkp_prove_total_ms", "zkp_verify_total_ms", "zkp_prove_mean_ms",
                                 "zkp_verify_mean_ms", "zkp_proofs_verified", "ot_total_ms",
                                 "ot_mean_ms", "ot_count", "ot_total_bytes", "ot_bytes_per_ot",
                                 "ot_bytes_per_client_round", "ot_total_mb", "invalid_attempts",
                                 "invalid_rejected", "invalid_update_rejection_rate",
                                 "total_execution_time_s", "total_execution_time_min",
                                 "round_time_mean_s")},
        })
        for pc in final["per_class"]:
            per_class_rows.append({"mode": mode, "experiment": display, "class": classes[pc["class_id"]],
                                   "precision": pc["precision"], "recall": pc["recall"],
                                   "f1": pc["f1"], "support": pc["support"]})
        cm = np.asarray(final["confusion_matrix"])
        for i, cls in enumerate(classes):
            cm_rows.append({"mode": mode, "experiment": display, "true_class": cls,
                            **{f"pred_{c}": int(cm[i, j]) for j, c in enumerate(classes)}})

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(METRICS_DIR / "metrics_summary.csv", index=False, float_format="%.6f")
    per_class = pd.DataFrame(per_class_rows)
    per_class.to_csv(METRICS_DIR / "per_class_metrics.csv", index=False, float_format="%.6f")
    pd.DataFrame(cm_rows).to_csv(METRICS_DIR / "confusion_matrices.csv", index=False)
    pd.concat([histories[m] for m, _ in MODES], ignore_index=True).to_csv(
        METRICS_DIR / "training_history_all.csv", index=False, float_format="%.6f")

    config_out = {
        **CONFIG, "experiments": [d for _, d in MODES],
        "dataset": "MIT-BIH Arrhythmia Database (reused from Assignment 2)",
        "partition": "IID (Assignment 2 seed-42 IID partition)", "model": "ECGCNN",
        "n_params": n_params, "classes": classes,
        "test_records": meta["test_records"], "train_records": meta["train_records"],
        "class_weights": dict(zip(classes, class_weights.tolist())),
        "zkp_group": "RFC 3526 Group 14 (2048-bit MODP), safe prime, g=2",
        "ot_protocol": "Chou-Orlandi 1-out-of-N OT (N=5 model slices, 5 retrievals/client/round)",
        "ot_encryption": ("AES-256-GCM AEAD; HKDF-SHA256 per-message key (salt=session_id, "
                          "info=domain||N||index); fresh 96-bit nonce; AAD=domain||session_id||N||index"),
        "attacks_per_round_in_loop": ATTACK_TYPES,
        "commitment": "SHA-256 over canonical state_dict serialization",
    }
    (METRICS_DIR / "experiment_config.json").write_text(json.dumps(config_out, indent=2))

    # ---------------- tables ----------------
    summary_pretty = pretty_summary(summary)
    overhead_pretty = pretty_overhead(summary)
    per_class_pretty = pd.DataFrame({
        "Experiment": per_class["experiment"], "Class": per_class["class"],
        "Precision": per_class["precision"].map("{:.4f}".format),
        "Recall": per_class["recall"].map("{:.4f}".format),
        "F1": per_class["f1"].map("{:.4f}".format), "Support": per_class["support"],
    })
    summary_pretty.to_csv(METRICS_DIR / "table_metrics_summary.csv", index=False)
    overhead_pretty.to_csv(METRICS_DIR / "table_overhead_summary.csv", index=False)
    save_table_png(summary_pretty, FIG_DIR / "table_metrics_summary.png",
                   "Final Test Metrics - Plain FedAvg vs. FedAvg + ZKP vs. FedAvg + ZKP + OT",
                   figsize=(16, 2.9), fontsize=10.5)
    save_table_png(overhead_pretty, FIG_DIR / "table_overhead_summary.png",
                   "ZKP / OT Overhead, Invalid-Update Rejection and Execution Time",
                   figsize=(17, 2.9), fontsize=10.5)
    save_table_png(per_class_pretty, FIG_DIR / "table_per_class_metrics.png",
                   "Per-Class Test Metrics (AAMI classes)", figsize=(10, 7.4), fontsize=10)

    # ---------------- figures ----------------
    plot_curves(histories, FIG_DIR / "curves_accuracy_macro_f1.png")
    plot_comparison(summary, FIG_DIR / "comparison_metrics.png")
    plot_overhead(summary, FIG_DIR / "overhead_breakdown.png")
    for mode, display in MODES:
        final = results[mode]["final"]
        plot_confusion(final["confusion_matrix"], classes,
                       f"{display} - Confusion Matrix (Test)\n"
                       f"Accuracy={final['accuracy']:.4f}, Macro F1={final['f1_macro']:.4f}",
                       FIG_DIR / f"confusion_matrix_{mode}.png")
    plot_overview(summary_pretty, overhead_pretty, histories, FIG_DIR / "results_overview.png")

    # ---------------- consistency check across modes ----------------
    ref_bytes = state_dict_to_bytes(results["plain"]["state_dict"])
    equal_zkp = ref_bytes == state_dict_to_bytes(results["zkp"]["state_dict"])
    equal_ot = ref_bytes == state_dict_to_bytes(results["zkp_ot"]["state_dict"])
    consistency = {"plain_equals_zkp_state_dict": bool(equal_zkp),
                   "plain_equals_zkp_ot_state_dict": bool(equal_ot)}

    print("\n================ FINAL TEST RESULTS ================")
    print(summary_pretty.to_string(index=False))
    print("\n================ OVERHEAD / SECURITY SUMMARY ================")
    print(overhead_pretty.to_string(index=False))
    print("\nPer-class metrics:")
    print(per_class_pretty.to_string(index=False))
    print(f"\nTrained model state_dicts identical across modes: plain==zkp {equal_zkp}, plain==zkp_ot {equal_ot}")
    print(f"All outputs saved under: {RESULTS}")
    print(f"Total wall time for all three experiments + plots: {(time.perf_counter() - t_all) / 60:.2f} min")


if __name__ == "__main__":
    main()
