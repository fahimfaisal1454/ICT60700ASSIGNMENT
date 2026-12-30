"""Lightweight 1D-CNN for ECG heartbeat classification and data partitioning helpers."""
import random

import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class ECGCNN(nn.Module):
    """Lightweight 4-block 1D-CNN: input (B, 1, 144) -> 5 class logits (~21k params)."""

    def __init__(self, n_classes: int = 5, channels=(8, 16, 32, 32),
                 kernels=(9, 7, 5, 3), in_len: int = 144, dropout: float = 0.2):
        super().__init__()

        def block(c_in, c_out, k):
            return nn.Sequential(
                nn.Conv1d(c_in, c_out, kernel_size=k, padding=k // 2),
                nn.BatchNorm1d(c_out),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(2),
            )

        blocks, c_in = [], 1
        for c_out, k in zip(channels, kernels):
            blocks.append(block(c_in, c_out, k))   # each block halves the length
            c_in = c_out
        self.features = nn.Sequential(*blocks)
        flat = channels[-1] * (in_len // (2 ** len(channels)))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat, 48),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(48, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def stratified_split_indices(y: np.ndarray, val_frac: float, seed: int):
    """Split indices into train/val keeping class proportions (handles tiny classes)."""
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_val = int(round(val_frac * len(idx)))
        if len(idx) >= 2:
            n_val = min(max(n_val, 1), len(idx) - 1)
        else:
            n_val = 0
        val_idx.extend(idx[:n_val].tolist())
        train_idx.extend(idx[n_val:].tolist())
    return np.sort(np.asarray(train_idx)), np.sort(np.asarray(val_idx))


def partition_iid(y: np.ndarray, n_clients: int = 5, seed: int = 42):
    """IID: shuffle all training beats and split into equal-sized shards."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    return [np.sort(p) for p in np.array_split(idx, n_clients)]


def partition_noniid(y: np.ndarray, n_clients: int = 5, alpha: float = 0.3, seed: int = 42):
    """Non-IID label skew: per-class Dirichlet(alpha) allocation of beats to clients."""
    rng = np.random.default_rng(seed)
    parts = [[] for _ in range(n_clients)]
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        props = rng.dirichlet(np.full(n_clients, alpha))
        cuts = (np.cumsum(props) * len(idx)).astype(int)[:-1]
        for k, chunk in enumerate(np.split(idx, cuts)):
            parts[k].extend(chunk.tolist())
    return [np.sort(np.asarray(p, dtype=int)) for p in parts]


def class_weights_from_labels(y: np.ndarray, n_classes: int = 5) -> np.ndarray:
    """Balanced class weights N / (K * n_c), normalized to mean 1."""
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    w = len(y) / (n_classes * counts)
    return w / w.mean()
