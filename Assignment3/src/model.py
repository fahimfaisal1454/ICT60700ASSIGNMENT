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


# ---------------------------------------------------------------------------
# Canonical state_dict serialization + layer slicing (used by ZKP commitments
# and by the OT-based model-slice delivery in Assignment 3).
# ---------------------------------------------------------------------------
_SD_MAGIC = b"ECGSD1"
_TORCH_TO_NP = {
    "torch.float32": np.float32,
    "torch.float64": np.float64,
    "torch.int64": np.int64,
    "torch.int32": np.int32,
}


def state_dict_to_bytes(state_dict) -> bytes:
    """Deterministic byte serialization of a state_dict (keys, dtypes, shapes, raw data)."""
    import io
    import struct

    buf = io.BytesIO()
    buf.write(_SD_MAGIC)
    items = list(state_dict.items())
    buf.write(struct.pack("<I", len(items)))
    for key, tensor in items:
        t = tensor.detach().cpu().contiguous()
        key_b = key.encode("utf-8")
        dtype_s = str(t.dtype)
        dtype_b = dtype_s.encode("ascii")
        if dtype_s not in _TORCH_TO_NP:
            raise ValueError(f"Unsupported dtype in state_dict: {dtype_s}")
        buf.write(struct.pack("<H", len(key_b)))
        buf.write(key_b)
        buf.write(struct.pack("<B", len(dtype_b)))
        buf.write(dtype_b)
        buf.write(struct.pack("<B", t.dim()))
        for dim in t.shape:
            buf.write(struct.pack("<I", int(dim)))
        raw = t.numpy().tobytes(order="C")
        buf.write(struct.pack("<Q", len(raw)))
        buf.write(raw)
    return buf.getvalue()


def bytes_to_state_dict(blob: bytes):
    """Inverse of state_dict_to_bytes; returns an OrderedDict of tensors."""
    import io
    import struct

    from collections import OrderedDict

    buf = io.BytesIO(blob)
    if buf.read(len(_SD_MAGIC)) != _SD_MAGIC:
        raise ValueError("Invalid state_dict blob (bad magic)")
    (count,) = struct.unpack("<I", buf.read(4))
    out = OrderedDict()
    for _ in range(count):
        (klen,) = struct.unpack("<H", buf.read(2))
        key = buf.read(klen).decode("utf-8")
        (dlen,) = struct.unpack("<B", buf.read(1))
        dtype_s = buf.read(dlen).decode("ascii")
        (ndim,) = struct.unpack("<B", buf.read(1))
        shape = tuple(struct.unpack("<I", buf.read(4))[0] for _ in range(ndim))
        (nbytes,) = struct.unpack("<Q", buf.read(8))
        raw = buf.read(nbytes)
        if len(raw) != nbytes:
            raise ValueError("Truncated data in state_dict blob")
        np_dtype = _TORCH_TO_NP[dtype_s]
        arr = np.frombuffer(raw, dtype=np_dtype).reshape(shape).copy()
        out[key] = torch.from_numpy(arr)
    if buf.read(1) != b"":
        raise ValueError("Trailing bytes in state_dict blob")
    return out


def group_state_dict(state_dict) -> "OrderedDict[str, OrderedDict]":
    """Split state_dict into layer-block groups (features.0 ... features.3, classifier)."""
    from collections import OrderedDict

    groups = OrderedDict()
    for key, tensor in state_dict.items():
        parts = key.split(".")
        group = ".".join(parts[:2]) if parts[0] == "features" else parts[0]
        groups.setdefault(group, OrderedDict())[key] = tensor
    return groups


def split_state_dict_slices(state_dict, expected_slices: int = None):
    """Serialize each layer block to its own byte slice (ECGCNN -> 5 slices)."""
    groups = group_state_dict(state_dict)
    if expected_slices is not None and len(groups) != expected_slices:
        raise ValueError(f"Expected {expected_slices} slices, got {len(groups)}: {list(groups)}")
    return [state_dict_to_bytes(g) for g in groups.values()], list(groups.keys())


def merge_state_dict_slices(slices) -> "OrderedDict":
    """Deserialize and merge OT-retrieved slices back into one state_dict (exact bits)."""
    from collections import OrderedDict

    merged = OrderedDict()
    for blob in slices:
        merged.update(bytes_to_state_dict(blob))
    return merged
