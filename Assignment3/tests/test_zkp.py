"""Unit tests for the Schnorr Sigma protocol and update-commitment binding."""
import sys
import unittest
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from model import ECGCNN  # noqa: E402
from zkp import (G, P, Q, SchnorrProof, commit_state_dict, commit_state_dict_hex,  # noqa: E402
                 generate_keypair,
                 is_valid_public_key, prove_update, schnorr_challenge, schnorr_commit,
                 schnorr_respond, schnorr_verify_response, verify_update_proof)


def _is_probable_prime(n: int, bases=(2, 3, 5, 7, 11, 13, 17, 19)) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in bases:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


class TestSchnorrZKP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = ECGCNN()
        cls.sd = OrderedDict((k, v.detach().clone()) for k, v in cls.model.state_dict().items())
        cls.alice_x, cls.alice_y = generate_keypair()
        cls.bob_x, cls.bob_y = generate_keypair()
        cls.proof = prove_update(cls.alice_x, "alice", 1, cls.sd)

    def test_group_parameters_are_safe_prime_subgroup(self):
        self.assertEqual(P.bit_length(), 2048)
        self.assertEqual(Q, (P - 1) // 2)
        self.assertTrue(_is_probable_prime(P))
        self.assertTrue(_is_probable_prime(Q))
        self.assertEqual(pow(G, Q, P), 1)
        self.assertNotEqual(G, 1)
        self.assertLess(G, P)

    def test_honest_interactive_sigma_protocol(self):
        x, y = generate_keypair()
        commitment = commit_state_dict(self.sd)
        k, r = schnorr_commit()
        c = schnorr_challenge(y, r, commitment, "client_a", 7)
        s = schnorr_respond(x, k, c)
        self.assertTrue(schnorr_verify_response(y, r, s, c))
        # Wrong challenge / response / public key fail.
        self.assertFalse(schnorr_verify_response(y, r, (s + 1) % Q, c))
        self.assertFalse(schnorr_verify_response(y, r, s, (c + 1) % Q))
        self.assertFalse(schnorr_verify_response(pow(G, (x + 1) % Q, P), r, s, c))
        # Malformed values fail.
        for bad_r, bad_s in ((1, s), (P - 1, s), (r, 0), (r, Q)):
            self.assertFalse(schnorr_verify_response(y, bad_r, bad_s, c))

    def test_honest_fiat_shamir_proof_verifies(self):
        ok, reason = verify_update_proof(self.alice_y, self.proof, self.sd,
                                         expected_round=1, expected_client_id="alice")
        self.assertTrue(ok, reason)
        self.assertEqual(reason, "ok")
        # Proof serialization round-trip.
        proof2 = SchnorrProof.from_dict(self.proof.to_dict())
        self.assertEqual(proof2, self.proof)
        self.assertTrue(verify_update_proof(self.alice_y, proof2, self.sd, 1, "alice")[0])

    def test_commitment_binding_fields(self):
        p = self.proof
        cases = [
            ("wrong_round", self.alice_y, replace(p, round_id=2), self.sd, 1, "alice"),
            ("stale_expected_round", self.alice_y, p, self.sd, 2, "alice"),
            # Re-labelling the proof's round does not bypass the challenge binding:
            # the server expects round 2 and the proof claims round 2, yet fails.
            ("tampered_round_claim", self.alice_y, replace(p, round_id=2), self.sd, 2, "alice"),
            ("wrong_client", self.alice_y, p, self.sd, 1, "bob"),
            ("wrong_public_key", self.bob_y, p, self.sd, 1, "alice"),
            ("tampered_commitment", self.alice_y,
             replace(p, commitment=("0" if p.commitment[0] != "0" else "1") + p.commitment[1:]),
             self.sd, 1, "alice"),
        ]
        for name, pk, cand, sd, rnd, cid in cases:
            with self.subTest(case=name):
                ok, reason = verify_update_proof(pk, cand, sd, expected_round=rnd, expected_client_id=cid)
                self.assertFalse(ok, name)
                self.assertNotEqual(reason, "ok")

    def test_modified_model_update_rejected(self):
        # Modify one floating-point weight.
        sd_mod = OrderedDict((k, v.detach().clone()) for k, v in self.sd.items())
        first_float = next(k for k, v in sd_mod.items() if v.is_floating_point())
        sd_mod[first_float].view(-1)[0] += 0.01
        ok, reason = verify_update_proof(self.alice_y, self.proof, sd_mod, 1, "alice")
        self.assertFalse(ok)
        self.assertIn("commitment mismatch", reason)
        self.assertNotEqual(commit_state_dict(sd_mod), commit_state_dict(self.sd))
        # Modify an integer BatchNorm buffer (num_batches_tracked).
        sd_buf = OrderedDict((k, v.detach().clone()) for k, v in self.sd.items())
        buf_key = next(k for k, v in sd_buf.items() if not v.is_floating_point())
        sd_buf[buf_key] += 1
        self.assertFalse(verify_update_proof(self.alice_y, self.proof, sd_buf, 1, "alice")[0])
        # Adding a key or removing a key must also break the commitment.
        sd_extra = OrderedDict(sd_mod)
        sd_extra["extra"] = torch.zeros(1)
        self.assertFalse(verify_update_proof(self.alice_y, self.proof, sd_extra, 1, "alice")[0])
        sd_missing = OrderedDict(list(sd_mod.items())[:-1])
        self.assertFalse(verify_update_proof(self.alice_y, self.proof, sd_missing, 1, "alice")[0])

    def test_forged_proofs_rejected(self):
        # Attacker signs the victim's update/client_id with the attacker's own key.
        forged = prove_update(self.bob_x, "alice", 1, self.sd)
        ok, reason = verify_update_proof(self.alice_y, forged, self.sd, 1, "alice")
        self.assertFalse(ok)
        self.assertIn("Schnorr", reason)
        # Random response, zero response, r = 1, out-of-range values.
        bad_proofs = [
            replace(self.proof, s=(self.proof.s + 1) % Q),
            replace(self.proof, s=0),
            replace(self.proof, s=Q),
            replace(self.proof, r=1),
            replace(self.proof, r=P - 1),
            replace(self.proof, r=0),
        ]
        for i, bad in enumerate(bad_proofs):
            with self.subTest(case=i):
                self.assertFalse(verify_update_proof(self.alice_y, bad, self.sd, 1, "alice")[0])
        # Invalid / unregistered public keys.
        for bad_pk in (0, 1, P, P - 1, -5, "not-an-int"):
            with self.subTest(pk=str(bad_pk)[:10]):
                self.assertFalse(is_valid_public_key(bad_pk))
                self.assertFalse(verify_update_proof(bad_pk, self.proof, self.sd, 1, "alice")[0])

    def test_malformed_proof_objects_handled(self):
        bad = replace(self.proof, commitment="not-hex")
        self.assertFalse(verify_update_proof(self.alice_y, bad, self.sd, 1, "alice")[0])
        bad = replace(self.proof, commitment="abcd")
        self.assertFalse(verify_update_proof(self.alice_y, bad, self.sd, 1, "alice")[0])
        self.assertFalse(verify_update_proof(self.alice_y, "not-a-proof", self.sd, 1, "alice")[0])
        for data in ({}, {"client_id": "a"}, [], {"client_id": "a", "round_id": "x",
                                                   "commitment": "00", "r": 1, "s": 1}):
            with self.assertRaises(ValueError):
                SchnorrProof.from_dict(data)

    def test_csprng_nonces_are_unique_and_valid(self):
        commitments = [schnorr_commit()[1] for _ in range(25)]
        self.assertEqual(len(set(commitments)), len(commitments))
        for r in commitments:
            self.assertTrue(1 < r < P)
            self.assertEqual(pow(r, Q, P), 1)
        self.assertNotEqual(self.alice_x, self.bob_x)

    def test_commitment_is_canonical_and_deterministic(self):
        self.assertEqual(commit_state_dict_hex(self.sd), commit_state_dict_hex(self.sd))
        self.assertEqual(len(commit_state_dict(self.sd)), 32)
        sd2 = OrderedDict((k, v.detach().clone()) for k, v in self.sd.items())
        self.assertEqual(commit_state_dict(self.sd), commit_state_dict(sd2))


if __name__ == "__main__":
    unittest.main()
