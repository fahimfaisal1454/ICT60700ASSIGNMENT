"""Preprocess MIT-BIH Arrhythmia Database into AAMI heartbeat segments.

Pipeline: read local WFDB records -> handle invalid samples -> 0.5-40 Hz
bandpass filter -> decimate 360 Hz to 180 Hz -> segment 0.8 s beats around
R-peaks -> per-beat z-score -> map annotations to AAMI classes (N,S,V,F,Q)
-> patient-independent train/test record split.

Outputs (processed/):
  beats.npz        X (n,1,144) float32, y int8, record_id int16
  meta.json        class names, record lists, split, counts
  record_counts.csv
"""
import glob
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from scipy.signal import butter, resample_poly, sosfiltfilt

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = str(ROOT / "mit-bih-arrhythmia-database-1.0.0")
OUT_DIR = str(ROOT / "processed")
FS_RAW = 360
DECIM = 2
FS = FS_RAW // DECIM            # 180 Hz
PRE_S = 0.35                    # seconds before R-peak
POST_S = 0.45                   # seconds after R-peak
SEG_LEN = int(round((PRE_S + POST_S) * FS))   # 144 samples
PRE_N = int(round(PRE_S * FS))                # 63 samples
CLASSES = ["N", "S", "V", "F", "Q"]
AAMI = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
    "F": "F",
    "/": "Q", "f": "Q", "Q": "Q",
}
TEST_FRAC_RECORDS = 0.25        # 12 of 48 patients held out for testing
SEED = 42


def fill_invalid(x: np.ndarray) -> np.ndarray:
    """Linearly interpolate NaN / +-inf samples; constant signal if all invalid."""
    x = x.astype(np.float64)
    bad = ~np.isfinite(x)
    if bad.all():
        return np.zeros_like(x)
    if bad.any():
        idx = np.arange(len(x))
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x


def list_records(data_dir: str):
    return sorted({os.path.splitext(os.path.basename(p))[0]
                   for p in glob.glob(os.path.join(data_dir, "*.dat"))})


def select_test_records(counts: pd.DataFrame, k: int = 12, n_trials: int = 30000):
    """Pick k whole records whose class mix approximates the full database."""
    rng = np.random.default_rng(SEED)
    recs = counts.index.to_numpy()
    mat = counts[CLASSES].to_numpy(dtype=np.float64)
    total = mat.sum(axis=0)
    p_all = total / total.sum()
    beat_all = mat.sum(axis=1)
    n = len(recs)
    best, best_score = None, np.inf
    for _ in range(n_trials):
        pick = rng.choice(n, size=k, replace=False)
        sub = mat[pick].sum(axis=0)
        if (sub == 0).any():                      # every class must appear in test
            continue
        share = sub.sum() / beat_all.sum()
        if not (0.20 <= share <= 0.30):            # keep ~25% of beats in test
            continue
        if not (1500 <= sub[4] <= 4500):           # keep Q minority in both train/test
            continue
        if sub[3] < 150:                           # keep enough F beats in test
            continue
        score = np.abs(sub / sub.sum() - p_all).sum() + abs(share - 0.25)
        if score < best_score:
            best_score, best = score, sorted(recs[pick])
    return best


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    records = list_records(DATA_DIR)
    print(f"Found {len(records)} records in {DATA_DIR}")

    # 1) Count mapped beats per record (used to choose a balanced patient-level test set)
    count_rows, raw_syms, n_invalid = [], {}, 0
    for rec in records:
        ann = wfdb.rdann(os.path.join(DATA_DIR, rec), "atr")
        for s in ann.symbol:
            raw_syms[s] = raw_syms.get(s, 0) + 1
        row = {"record": rec}
        for c in CLASSES:
            row[c] = sum(1 for s in ann.symbol if AAMI.get(s) == c)
        row["ignored"] = sum(1 for s in ann.symbol if s not in AAMI)
        count_rows.append(row)
    counts = pd.DataFrame(count_rows).set_index("record")
    test_records = select_test_records(counts, k=int(len(records) * TEST_FRAC_RECORDS))
    train_records = sorted(set(records) - set(test_records))
    print("Test records (patients):", test_records)
    print("Train records:", train_records)

    # 2) Filter, segment, normalize
    sos = butter(4, [0.5, 40.0], btype="bandpass", fs=FS_RAW, output="sos")
    X_list, y_list, rid_list = [], [], []
    rec_stats = []
    for rid, rec in enumerate(records):
        sig = wfdb.rdrecord(os.path.join(DATA_DIR, rec)).p_signal[:, 0]  # lead 1 (MLII/V5/V2)
        bad = ~np.isfinite(sig)
        n_invalid += int(bad.sum())
        sig = fill_invalid(sig)
        sig = sosfiltfilt(sos, sig)                    # zero-phase bandpass
        sig = resample_poly(sig, up=1, down=DECIM)     # 360 Hz -> 180 Hz
        ann = wfdb.rdann(os.path.join(DATA_DIR, rec), "atr")
        n_kept, n_drop_edge, n_drop_flat = 0, 0, 0
        for sample, sym in zip(ann.sample, ann.symbol):
            cls = AAMI.get(sym)
            if cls is None:
                continue
            r = int(round(sample / DECIM))
            a, b = r - PRE_N, r - PRE_N + SEG_LEN
            if a < 0 or b > len(sig):
                n_drop_edge += 1
                continue
            seg = sig[a:b].astype(np.float64)
            sd = seg.std()
            if not np.isfinite(seg).all() or sd < 1e-6:
                n_drop_flat += 1
                continue
            seg = (seg - seg.mean()) / sd
            X_list.append(seg.astype(np.float32))
            y_list.append(CLASSES.index(cls))
            rid_list.append(rid)
            n_kept += 1
        rec_stats.append({"record": rec, "beats_kept": n_kept, "dropped_edge": n_drop_edge,
                          "dropped_flat": n_drop_flat})

    X = np.stack(X_list)[:, None, :]
    y = np.asarray(y_list, dtype=np.int8)
    record_id = np.asarray(rid_list, dtype=np.int16)
    is_test = np.array([records[i] in test_records for i in record_id])

    np.savez_compressed(os.path.join(OUT_DIR, "beats.npz"), X=X, y=y,
                        record_id=record_id, is_test=is_test)
    counts.to_csv(os.path.join(OUT_DIR, "record_counts.csv"))
    pd.DataFrame(rec_stats).to_csv(os.path.join(OUT_DIR, "preprocess_stats.csv"), index=False)

    meta = {
        "classes": CLASSES,
        "aami_mapping": AAMI,
        "records": records,
        "train_records": train_records,
        "test_records": test_records,
        "fs_hz": FS,
        "segment_len": SEG_LEN,
        "pre_samples": PRE_N,
        "post_samples": SEG_LEN - PRE_N,
        "seed": SEED,
        "n_beats": int(len(y)),
        "n_train_beats": int((~is_test).sum()),
        "n_test_beats": int(is_test.sum()),
        "class_counts_total": {c: int((y == i).sum()) for i, c in enumerate(CLASSES)},
        "class_counts_train": {c: int(((y == i) & ~is_test).sum()) for i, c in enumerate(CLASSES)},
        "class_counts_test": {c: int(((y == i) & is_test).sum()) for i, c in enumerate(CLASSES)},
        "n_invalid_samples_fixed": n_invalid,
        "dropped_edge_beats": int(sum(r["dropped_edge"] for r in rec_stats)),
        "dropped_flat_beats": int(sum(r["dropped_flat"] for r in rec_stats)),
    }
    with open(os.path.join(OUT_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Kept beats: {len(y)} (train {(~is_test).sum()}, test {is_test.sum()})")
    print("Train class counts:", meta["class_counts_train"])
    print("Test class counts:", meta["class_counts_test"])
    print("Invalid samples fixed:", n_invalid,
          "| edge-dropped beats:", meta["dropped_edge_beats"],
          "| flat-dropped beats:", meta["dropped_flat_beats"])


if __name__ == "__main__":
    main()
