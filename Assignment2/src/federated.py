"""Training and evaluation routines: local SGD, FedAvg, centralized baseline, metrics."""
import copy
import math
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from torch.utils.data import DataLoader, TensorDataset

from model import ECGCNN, set_seed

DEVICE = torch.device("cpu")


def to_tensor_x(X: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))


def to_tensor_y(y: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(y, dtype=np.int64))


def class_weight_tensor(weights: np.ndarray) -> torch.Tensor:
    return torch.tensor(weights, dtype=torch.float32, device=DEVICE)


@torch.no_grad()
def predict_proba(model: nn.Module, X: torch.Tensor, batch_size: int = 2048) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        logits = model(X[i:i + batch_size].to(DEVICE))
        out.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(out, axis=0)


def evaluate(model: nn.Module, X: torch.Tensor, y: torch.Tensor, n_classes: int = 5,
             detailed: bool = False):
    """Compute classification metrics on a held-out set from softmax probabilities."""
    probs = predict_proba(model, X)
    y_true = y.numpy()
    y_pred = probs.argmax(axis=1)
    labels = list(range(n_classes))
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "precision_weighted": precision_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0),
        "roc_auc_macro": float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro", labels=labels)),
        "pr_auc_macro": float(np.mean([
            average_precision_score((y_true == c).astype(int), probs[:, c]) for c in labels
        ])),
    }
    if not detailed:
        return metrics
    pc_precision = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    pc_recall = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    pc_f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_class = [
        {"class_id": c, "precision": float(pc_precision[c]), "recall": float(pc_recall[c]),
         "f1": float(pc_f1[c]), "support": int((y_true == c).sum())}
        for c in labels
    ]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    metrics.update({"per_class": per_class, "confusion_matrix": cm.tolist(),
                    "y_true": y_true, "y_pred": y_pred, "probs": probs})
    return metrics


def train_local(model: nn.Module, X: torch.Tensor, y: torch.Tensor, class_weights: torch.Tensor,
                epochs: int, batch_size: int, lr: float, weight_decay: float, seed: int) -> float:
    """Train a client copy for a few local epochs; returns mean training loss."""
    model.train()
    loader = DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(int(seed)), drop_last=False)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_loss, total_n = 0.0, 0
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(xb)
            total_n += len(xb)
    return total_loss / max(total_n, 1)


@torch.no_grad()
def local_validation(model: nn.Module, X_val: torch.Tensor, y_val: torch.Tensor,
                     class_weights: torch.Tensor) -> tuple:
    """Return (weighted validation loss, validation accuracy) on a client's local val set."""
    if len(X_val) == 0:
        return float("nan"), float("nan")
    model.eval()
    criterion = nn.CrossEntropyLoss(weight=class_weights, reduction="sum")
    loss_sum, correct = 0.0, 0
    for i in range(0, len(X_val), 2048):
        xb, yb = X_val[i:i + 2048].to(DEVICE), y_val[i:i + 2048].to(DEVICE)
        logits = model(xb)
        loss_sum += float(criterion(logits, yb))
        correct += int((logits.argmax(dim=1) == yb).sum())
    return loss_sum / len(X_val), correct / len(X_val)


def fedavg(state_dicts, weights) -> OrderedDict:
    """Weighted average of client state_dicts (weights = local training sample counts)."""
    weights = np.asarray(weights, dtype=np.float64)
    weights = weights / weights.sum()
    avg = OrderedDict()
    for key in state_dicts[0].keys():
        ref = state_dicts[0][key]
        if ref.is_floating_point():
            stacked = torch.stack([sd[key].detach().float() * float(w)
                                   for sd, w in zip(state_dicts, weights)], dim=0)
            avg[key] = stacked.sum(dim=0).to(ref.dtype)
        else:
            avg[key] = ref.clone()          # integer buffers (e.g. BN num_batches_tracked)
    return avg


def cosine_lr(base_lr: float, step: int, total_steps: int, min_lr: float = 1e-5) -> float:
    """Cosine decay from base_lr (step=1) towards min_lr (step=total_steps)."""
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(total_steps, 1))) + min_lr


def _initial_eval_row(model, X_test, y_test, n_classes, val_loss=np.nan, val_acc=np.nan, lr=0.0):
    m = evaluate(model, X_test, y_test, n_classes)
    m.update({"round": 0, "lr": lr, "train_loss": np.nan, "val_loss": val_loss,
              "val_accuracy": val_acc})
    return m


def run_federated(train_data: dict, clients: list, X_test: torch.Tensor, y_test: torch.Tensor,
                  config: dict, verbose: bool = True):
    """Simulate FedAvg: every client gets the global model each round, trains locally,
    and the server averages returned parameters weighted by local training-set size."""
    set_seed(config["seed"])
    n_classes, n_rounds, local_epochs = config["n_classes"], config["n_rounds"], config["local_epochs"]
    cw = class_weight_tensor(train_data["class_weights"])

    # Per-client tensors (local train / local validation)
    client_data = []
    for c in clients:
        tr, va = c["train_idx"], c["val_idx"]
        client_data.append({
            "X_tr": to_tensor_x(train_data["X"][tr]), "y_tr": to_tensor_y(train_data["y"][tr]),
            "X_va": to_tensor_x(train_data["X"][va]), "y_va": to_tensor_y(train_data["y"][va]),
        })

    global_model = ECGCNN(n_classes=n_classes, dropout=config["dropout"]).to(DEVICE)
    history = [_initial_eval_row(global_model, X_test, y_test, n_classes, lr=config["lr"])]
    if verbose:
        print(f"  round 0 (init): test acc={history[0]['accuracy']:.4f} "
              f"macro-F1={history[0]['f1_macro']:.4f}")

    n_clients = len(client_data)
    n_participate = max(1, int(round(config.get("participation", 1.0) * n_clients)))
    for r in range(1, n_rounds + 1):
        lr_r = cosine_lr(config["lr"], r, n_rounds)
        if n_participate >= n_clients:
            selected = np.arange(n_clients)               # C = 1.0: all clients
        else:
            part_rng = np.random.default_rng(config["seed"] + 77 * r)
            selected = np.sort(part_rng.choice(n_clients, n_participate, replace=False))
        state_dicts, sizes, tr_losses, val_losses, val_accs = [], [], [], [], []
        for k in selected:
            cd = client_data[k]
            local = copy.deepcopy(global_model)
            tr_loss = train_local(local, cd["X_tr"], cd["y_tr"], cw,
                                  epochs=local_epochs, batch_size=config["batch_size"],
                                  lr=lr_r, weight_decay=config["weight_decay"],
                                  seed=int(config["seed"]) + 1000 * r + int(k))
            va_loss, va_acc = local_validation(local, cd["X_va"], cd["y_va"], cw)
            state_dicts.append(copy.deepcopy(local.state_dict()))
            sizes.append(len(cd["X_tr"]))
            tr_losses.append(tr_loss)
            val_losses.append(va_loss)
            val_accs.append(va_acc)

        global_model.load_state_dict(fedavg(state_dicts, sizes))
        row = evaluate(global_model, X_test, y_test, n_classes)
        row.update({"round": r, "lr": lr_r,
                    "train_loss": float(np.average(tr_losses, weights=sizes)),
                    "val_loss": float(np.nanmean(val_losses)),
                    "val_accuracy": float(np.nanmean(val_accs))})
        history.append(row)
        if verbose:
            print(f"  round {r:02d}: test acc={row['accuracy']:.4f} "
                  f"macro-F1={row['f1_macro']:.4f} weighted-F1={row['f1_weighted']:.4f} "
                  f"loss={row['train_loss']:.4f} lr={lr_r:.2e}", flush=True)

    final = evaluate(global_model, X_test, y_test, n_classes, detailed=True)
    return global_model, history, final


def run_centralized(train_data: dict, val_data: dict, X_test: torch.Tensor, y_test: torch.Tensor,
                    config: dict, verbose: bool = True):
    """Centralized upper bound: pooled training data, same architecture/batch/lr,
    total epochs = n_rounds * local_epochs (same local-update budget as FedAvg)."""
    set_seed(config["seed"])
    n_classes = config["n_classes"]
    total_epochs = config["n_rounds"] * config["local_epochs"]
    cw = class_weight_tensor(train_data["class_weights"])
    model = ECGCNN(n_classes=n_classes, dropout=config["dropout"]).to(DEVICE)

    X_tr, y_tr = to_tensor_x(train_data["X"]), to_tensor_y(train_data["y"])
    X_va, y_va = to_tensor_x(val_data["X"]), to_tensor_y(val_data["y"])
    val_loss0, val_acc0 = local_validation(model, X_va, y_va, cw)
    history = [_initial_eval_row(model, X_test, y_test, n_classes, val_loss0, val_acc0,
                                 lr=config["lr"])]

    for epoch in range(1, total_epochs + 1):
        lr_e = cosine_lr(config["lr"], epoch, total_epochs)
        tr_loss = train_local(model, X_tr, y_tr, cw, epochs=1,
                              batch_size=config["batch_size"], lr=lr_e,
                              weight_decay=config["weight_decay"],
                              seed=int(config["seed"]) + epoch)
        va_loss, va_acc = local_validation(model, X_va, y_va, cw)
        row = evaluate(model, X_test, y_test, n_classes)
        row.update({"round": epoch, "lr": lr_e, "train_loss": tr_loss,
                    "val_loss": va_loss, "val_accuracy": va_acc})
        history.append(row)
        if verbose and (epoch % 5 == 0 or epoch == 1 or epoch == total_epochs):
            print(f"  epoch {epoch:02d}: test acc={row['accuracy']:.4f} "
                  f"macro-F1={row['f1_macro']:.4f} weighted-F1={row['f1_weighted']:.4f} "
                  f"loss={row['train_loss']:.4f} lr={lr_e:.2e}", flush=True)

    final = evaluate(model, X_test, y_test, n_classes, detailed=True)
    return model, history, final
