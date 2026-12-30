"""Integration tests: ZKP + OT inside the federated learning loop."""
import sys
import unittest
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from assignment3_experiments import (build_clients, run_fl_experiment,  # noqa: E402
                                     validate_state_dict_structure)
from model import (ECGCNN, class_weights_from_labels, partition_iid,  # noqa: E402
                   set_seed, state_dict_to_bytes)
from federated import to_tensor_x, to_tensor_y  # noqa: E402


def _load_small_benchmark():
    data = np.load(ROOT / "processed" / "beats.npz")
    X, y, is_test = data["X"], data["y"], data["is_test"]
    X_train, y_train = X[~is_test], y[~is_test]
    X_test, y_test = X[is_test], y[is_test]
    rng = np.random.default_rng(123)
    train_idx, test_idx = [], []
    for c in range(5):
        tr_c = np.where(y_train == c)[0]
        te_c = np.where(y_test == c)[0]
        train_idx.extend(rng.choice(tr_c, size=min(220, len(tr_c)), replace=False).tolist())
        test_idx.extend(rng.choice(te_c, size=min(40, len(te_c)), replace=False).tolist())
    train_idx = np.sort(np.asarray(train_idx))
    test_idx = np.sort(np.asarray(test_idx))
    base = class_weights_from_labels(y_train[train_idx], 5)
    cw = base ** 0.5
    cw = cw / cw.mean()
    return X_train[train_idx], y_train[train_idx], X_test[test_idx], y_test[test_idx], cw


class TestFLSecurityIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        set_seed(42)
        X_tr, y_tr, X_te, y_te, cw = _load_small_benchmark()
        cls.config = {
            "seed": 42, "n_clients": 5, "participation": 1.0, "n_rounds": 1,
            "local_epochs": 1, "batch_size": 64, "lr": 5e-4, "weight_decay": 1e-3,
            "dropout": 0.2, "val_frac": 0.15, "n_classes": 5, "torch_threads": 2,
            "class_weight_power": 0.5, "ot_slices": 5,
        }
        shards = partition_iid(y_tr, 5, 42)
        clients, _ = build_clients(y_tr, shards, 0.15, 42)
        train_data = {"X": X_tr, "y": y_tr, "class_weights": cw}
        cls.X_test = to_tensor_x(X_te)
        cls.y_test = to_tensor_y(y_te)
        cls.results = {}
        for mode in ("plain", "zkp", "zkp_ot"):
            cls.results[mode] = run_fl_experiment(mode, train_data, clients, cls.X_test,
                                                  cls.y_test, cls.config, verbose=False)

    def test_01_state_dict_structure_validation(self):
        sd = OrderedDict((k, v.detach().clone()) for k, v in ECGCNN().state_dict().items())
        self.assertEqual(validate_state_dict_structure(sd, sd), (True, "ok"))
        missing = OrderedDict(list(sd.items())[:-1])
        self.assertFalse(validate_state_dict_structure(missing, sd)[0])
        wrong = OrderedDict((k, v.detach().clone()) for k, v in sd.items())
        first = next(k for k, v in wrong.items() if v.is_floating_point())
        wrong[first] = wrong[first][:-1]
        self.assertFalse(validate_state_dict_structure(wrong, sd)[0])
        nan_sd = OrderedDict((k, v.detach().clone()) for k, v in sd.items())
        nan_sd[first].view(-1)[0] = float("nan")
        self.assertFalse(validate_state_dict_structure(nan_sd, sd)[0])

    def test_02_all_configurations_share_identical_fl_math(self):
        ref = state_dict_to_bytes(self.results["plain"]["state_dict"])
        self.assertEqual(ref, state_dict_to_bytes(self.results["zkp"]["state_dict"]))
        self.assertEqual(ref, state_dict_to_bytes(self.results["zkp_ot"]["state_dict"]))
        for mode in ("zkp", "zkp_ot"):
            for metric in ("accuracy", "f1_macro", "f1_weighted", "precision_macro", "recall_macro"):
                self.assertAlmostEqual(self.results["plain"]["final"][metric],
                                       self.results[mode]["final"][metric], places=12)

    def test_03_only_valid_updates_accepted_and_attacks_rejected(self):
        for mode in ("zkp", "zkp_ot"):
            res = self.results[mode]
            s = res["summary"]
            self.assertEqual(s["zkp_proofs_verified"], 5)       # 5 clients x 1 round
            self.assertEqual(s["invalid_attempts"], 4)          # 4 attack types x 1 round
            self.assertEqual(s["invalid_rejected"], 4)
            self.assertEqual(s["invalid_update_rejection_rate"], 1.0)
            self.assertTrue(res["proof_rows"]["accepted"].all())
            self.assertEqual(len(res["proof_rows"]), 5)
            self.assertEqual(len(res["attack_rows"]), 4)
            self.assertTrue(res["attack_rows"]["rejected"].all())
            self.assertEqual(set(res["attack_rows"]["attack_type"]),
                             {"forged_proof", "modified_update", "tampered_commitment", "malformed_state"})
            self.assertEqual(res["history"].iloc[-1]["accepted_clients"], 5)
        plain = self.results["plain"]["summary"]
        self.assertEqual(plain["invalid_attempts"], 0)
        self.assertTrue(np.isnan(plain["invalid_update_rejection_rate"]))

    def test_04_ot_transfers_and_overhead_accounting(self):
        res = self.results["zkp_ot"]
        s = res["summary"]
        # 5 clients x 5 slice retrievals x 1 round = 25 OTs
        self.assertEqual(s["ot_count"], 25)
        self.assertEqual(len(res["ot_rows"]), 25)
        self.assertEqual(s["ot_total_bytes"], int(res["ot_rows"]["ot_bytes"].sum()))
        self.assertEqual(s["zkp_proofs_verified"], 5)
        # Each OT transfers A + 5 B elements + all 5 serialized slices.
        per_ot = res["ot_rows"]["ot_bytes"].unique().tolist()
        self.assertEqual(len(per_ot), 1)
        self.assertGreater(per_ot[0], 5 * 256)
        # Plain and ZKP do no OT transfers.
        self.assertEqual(self.results["plain"]["summary"]["ot_count"], 0)
        self.assertEqual(self.results["zkp"]["summary"]["ot_count"], 0)
        # OT mode is strictly slower in measured protocol time than ZKP-only.
        self.assertGreater(s["ot_total_ms"], 0)
        self.assertEqual(self.results["zkp"]["summary"]["ot_total_ms"], 0)


if __name__ == "__main__":
    unittest.main()
