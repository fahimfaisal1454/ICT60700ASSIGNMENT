"""Unit tests for 1-out-of-N Chou-Orlandi Oblivious Transfer with AES-GCM AEAD."""
import random
import secrets
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from model import (ECGCNN, merge_state_dict_slices, split_state_dict_slices,  # noqa: E402
                   state_dict_to_bytes)
from oblivious_transfer import (AEAD_KEY_BYTES, AEAD_NONCE_BYTES,  # noqa: E402
                                AEAD_PACKAGE_OVERHEAD, DEFAULT_GROUP, DEFAULT_P,
                                OTAuthenticationError, OTReceiver, OTSender,
                                _build_aad, aead_decrypt, aead_encrypt,
                                group_element, ot_communication_bytes, transfer_item)

# Toy safe-prime group for an exact statistical receiver-privacy test (p=23, q=11, g=2).
TOY_GROUP = (23, 11, 2)


class TestObliviousTransfer(unittest.TestCase):
    def test_all_selection_indices_correct(self):
        messages = [b"slice-E", b"slice-A", secrets.token_bytes(777), b"\x00" * 64, b"classifier-weights"]
        for choice in range(len(messages)):
            with self.subTest(choice=choice):
                recovered, stats = transfer_item(messages, choice)
                self.assertEqual(recovered, messages[choice])
                self.assertEqual(stats["bytes"], ot_communication_bytes(5, messages))
                self.assertEqual(stats["ciphertext_bytes"],
                                 sum(len(m) + AEAD_PACKAGE_OVERHEAD for m in messages))
                # Full protocol: receiver's chosen key cannot open any unchosen ciphertext.
                sender = OTSender(messages)
                receiver = OTReceiver(len(messages), choice)
                A = sender.first_message()
                B = receiver.choose_message(A)
                ct = sender.encrypt(B)
                self.assertEqual(receiver.decrypt(ct), messages[choice])
                self.assertEqual(len(ct), len(messages))
                for j in range(len(messages)):
                    self.assertEqual(len(ct[j]), len(messages[j]) + AEAD_PACKAGE_OVERHEAD)
                    if j != choice:
                        # Wrong key (chosen key) under the correct j-index AAD.
                        with self.assertRaises(OTAuthenticationError):
                            aead_decrypt(receiver._key, ct[j],
                                         _build_aad(receiver._session_id, len(messages), j))
                        # Chosen key under the j-index AAD as well.
                        with self.assertRaises(OTAuthenticationError):
                            aead_decrypt(receiver._key, ct[j],
                                         _build_aad(receiver._session_id, len(messages), choice))
                # All per-index sender keys are distinct; nonces are unique within the session.
                self.assertEqual(len(set(sender._last_keys)), len(messages))
                self.assertEqual(len(set(sender._nonces)), len(messages))
                self.assertEqual([c[:AEAD_NONCE_BYTES] for c in ct], sender._nonces)

    def test_key_agreement_and_sender_privacy(self):
        messages = [b"m0", b"m1", b"m2", b"m3"]
        for choice in range(4):
            with self.subTest(choice=choice):
                sender = OTSender(messages)
                receiver = OTReceiver(4, choice)
                A = sender.first_message()
                B = receiver.choose_message(A)
                ct = sender.encrypt(B)
                # Only the chosen index shares a derived AEAD key between receiver and sender.
                self.assertEqual(receiver._key, sender._last_keys[choice])
                self.assertEqual(len(receiver._key), AEAD_KEY_BYTES)
                for j in range(4):
                    if j != choice:
                        self.assertNotEqual(receiver._key, sender._last_keys[j])
                        with self.assertRaises(OTAuthenticationError):
                            aead_decrypt(receiver._key, ct[j],
                                         _build_aad(receiver._session_id, 4, j))
                self.assertEqual(receiver.decrypt(ct), messages[choice])

    def test_aead_authenticated_encryption_roundtrip(self):
        key = secrets.token_bytes(AEAD_KEY_BYTES)
        session_id = secrets.token_bytes(16)
        aad = _build_aad(session_id, 5, 2)
        for plaintext in (b"", b"hello authenticated world", secrets.token_bytes(4096)):
            with self.subTest(length=len(plaintext)):
                package = aead_encrypt(key, plaintext, aad)
                self.assertEqual(len(package), len(plaintext) + AEAD_PACKAGE_OVERHEAD)
                self.assertEqual(aead_decrypt(key, package, aad), plaintext)
        # Fresh random nonce per encryption; no reuse in this sample.
        packages = [aead_encrypt(key, b"same plaintext", aad) for _ in range(64)]
        nonces = [p[:AEAD_NONCE_BYTES] for p in packages]
        self.assertEqual(len(set(nonces)), len(nonces))
        self.assertEqual(len(set(packages)), len(packages))

    def test_aead_tampering_wrong_key_and_wrong_aad_rejected(self):
        key = secrets.token_bytes(AEAD_KEY_BYTES)
        session_id = secrets.token_bytes(16)
        aad = _build_aad(session_id, 5, 2)
        plaintext = b"authenticated model slice payload" * 8
        package = aead_encrypt(key, plaintext, aad)
        self.assertEqual(aead_decrypt(key, package, aad), plaintext)
        # Wrong key.
        with self.assertRaises(OTAuthenticationError):
            aead_decrypt(secrets.token_bytes(AEAD_KEY_BYTES), package, aad)
        with self.assertRaises(OTAuthenticationError):
            aead_decrypt(bytes(AEAD_KEY_BYTES), package, aad)
        # Wrong AAD: different index, different session, different N, or arbitrary label.
        for bad_aad in (_build_aad(session_id, 5, 3), _build_aad(session_id, 4, 2),
                        _build_aad(secrets.token_bytes(16), 5, 2), b"wrong-aad"):
            with self.subTest(bad_aad=bad_aad[:8]):
                with self.assertRaises(OTAuthenticationError):
                    aead_decrypt(key, package, bad_aad)
        # Tamper nonce bytes, ciphertext body, and tag bytes.
        positions = {0, AEAD_NONCE_BYTES - 1, AEAD_NONCE_BYTES,
                     AEAD_NONCE_BYTES + len(plaintext) // 2,
                     len(package) - 1, len(package) - 16}
        for pos in sorted(positions):
            tampered = bytearray(package)
            tampered[pos] ^= 0x01
            with self.subTest(pos=pos):
                with self.assertRaises(OTAuthenticationError):
                    aead_decrypt(key, bytes(tampered), aad)
        # Truncated / extra-byte packages fail authentication without returning plaintext.
        for bad_package in (package[:AEAD_NONCE_BYTES], package[:AEAD_PACKAGE_OVERHEAD - 1],
                            package[:-1], package + b"\x00"):
            with self.subTest(bad_len=len(bad_package)):
                with self.assertRaises(OTAuthenticationError):
                    aead_decrypt(key, bad_package, aad)
        with self.assertRaises(OTAuthenticationError):
            aead_decrypt(key, "not-bytes", aad)

    def test_invalid_nonces_and_malformed_aead_parameters_rejected(self):
        key = secrets.token_bytes(AEAD_KEY_BYTES)
        aad = b"aad"
        plaintext = b"payload"
        valid = aead_encrypt(key, plaintext, aad)
        for bad_len in (0, 1, 11, 13, 16, 32):
            with self.subTest(bad_nonce_len=bad_len):
                with self.assertRaises(ValueError):
                    aead_encrypt(key, plaintext, aad, nonce=b"\x00" * bad_len)
        with self.assertRaises(ValueError):
            aead_encrypt(key, plaintext, aad, nonce="twelve-bytes")
        for bad_len in (0, 1, 16, 31, 33):
            with self.subTest(bad_key_len=bad_len):
                bad_key = b"\x00" * bad_len
                with self.assertRaises(ValueError):
                    aead_encrypt(bad_key, plaintext, aad)
                with self.assertRaises(ValueError):
                    aead_decrypt(bad_key, valid, aad)
        # A valid 12-byte explicit nonce works (and authenticates any nonce modification).
        pkg = aead_encrypt(key, plaintext, aad, nonce=b"\x01" * AEAD_NONCE_BYTES)
        self.assertEqual(aead_decrypt(key, pkg, aad), plaintext)
        tampered_nonce = bytearray(pkg)
        tampered_nonce[0] ^= 0xFF
        with self.assertRaises(OTAuthenticationError):
            aead_decrypt(key, bytes(tampered_nonce), aad)

    def test_ot_ciphertext_tampering_and_aad_binding_rejected(self):
        messages = [b"slice-0", b"slice-1-longer", secrets.token_bytes(64), b"slice-3", b"classifier"]
        for choice in range(len(messages)):
            with self.subTest(choice=choice):
                sender = OTSender(messages)
                receiver = OTReceiver(len(messages), choice)
                A = sender.first_message()
                B = receiver.choose_message(A)
                ct = sender.encrypt(B)
                self.assertEqual(receiver.decrypt(ct), messages[choice])
                chosen_len = len(ct[choice])
                for pos in (0, AEAD_NONCE_BYTES - 1, AEAD_NONCE_BYTES,
                            AEAD_NONCE_BYTES + len(messages[choice]) // 2, chosen_len - 1):
                    tampered = bytearray(ct[choice])
                    tampered[pos] ^= 0x80
                    bad = list(ct)
                    bad[choice] = bytes(tampered)
                    with self.subTest(pos=pos):
                        with self.assertRaises(OTAuthenticationError):
                            receiver.decrypt(bad)
                # Wrong key.
                with self.assertRaises(OTAuthenticationError):
                    aead_decrypt(secrets.token_bytes(AEAD_KEY_BYTES), ct[choice],
                                 _build_aad(receiver._session_id, len(messages), choice))
                # Correct key but wrong index in AAD (as if replayed as another message slot).
                other = (choice + 1) % len(messages)
                with self.assertRaises(OTAuthenticationError):
                    aead_decrypt(receiver._key, ct[choice],
                                 _build_aad(receiver._session_id, len(messages), other))
                # Correct key and index but wrong session in AAD.
                with self.assertRaises(OTAuthenticationError):
                    aead_decrypt(receiver._key, ct[choice],
                                 _build_aad(secrets.token_bytes(16), len(messages), choice))
                # Too-short selected package is rejected.
                bad = list(ct)
                bad[choice] = ct[choice][:-1]
                with self.assertRaises(OTAuthenticationError):
                    receiver.decrypt(bad)

    def test_ot_repeated_sessions_do_not_reuse_cryptographic_material(self):
        messages = [b"slice-0", b"slice-1", secrets.token_bytes(128), b"slice-3", b"slice-4"]
        seen_A, seen_B, seen_sender_keys, seen_receiver_keys, seen_nonces, seen_session_ids = (
            set(), set(), set(), set(), set(), set())
        n_sessions = 10
        for session in range(n_sessions):
            choice = session % len(messages)
            sender = OTSender(messages)
            receiver = OTReceiver(len(messages), choice)
            A = sender.first_message()
            B = receiver.choose_message(A)
            ct = sender.encrypt(B)
            self.assertEqual(receiver.decrypt(ct), messages[choice])
            seen_A.add(A)
            seen_B.add(tuple(B))
            seen_session_ids.add(sender._session_id)
            self.assertEqual(sender._session_id, receiver._session_id)
            self.assertEqual(len(sender._last_keys), len(messages))
            self.assertEqual(len(set(sender._last_keys)), len(messages))
            seen_sender_keys.update(sender._last_keys)
            seen_receiver_keys.add(receiver._key)
            nonces = [c[:AEAD_NONCE_BYTES] for c in ct]
            self.assertEqual(len(set(nonces)), len(messages))
            seen_nonces.update(nonces)
        self.assertEqual(len(seen_A), n_sessions)
        self.assertEqual(len(seen_B), n_sessions)
        self.assertEqual(len(seen_session_ids), n_sessions)
        self.assertEqual(len(seen_receiver_keys), n_sessions)
        self.assertEqual(len(seen_sender_keys), n_sessions * len(messages))
        self.assertEqual(len(seen_nonces), n_sessions * len(messages))
        # Guard rails: a sender encrypts once and a receiver chooses once per fresh session.
        sender = OTSender(messages)
        receiver = OTReceiver(len(messages), 0)
        A = sender.first_message()
        B = receiver.choose_message(A)
        sender.encrypt(B)
        with self.assertRaises(RuntimeError):
            sender.encrypt(B)
        with self.assertRaises(RuntimeError):
            receiver.choose_message(A)

    def test_receiver_privacy_toy_group_statistical(self):
        """Sender's view B has (empirically) the same distribution for choice 0 and 1."""
        p, q, g = TOY_GROUP
        rng = random.Random(20240517)
        # Fixed sender exponent a=5 -> A = g^5 mod 23.
        sender = OTSender([b"0", b"1"], group=TOY_GROUP, randbelow=lambda n: 4)
        A = sender.first_message()
        self.assertTrue(group_element(A, p, q, g))
        subgroup = {pow(g, e, p) for e in range(q)}
        support = subgroup - {1}
        trials = 4000
        dists = {}
        for choice in (0, 1):
            counts = [{v: 0 for v in support} for _ in range(2)]
            for _ in range(trials):
                receiver = OTReceiver(2, choice, group=TOY_GROUP, randbelow=rng.randrange)
                B = receiver.choose_message(A)
                self.assertEqual(len(B), 2)
                for pos, element in enumerate(B):
                    self.assertIn(element, support)
                    counts[pos][element] += 1
            dists[choice] = counts
        # Each position's marginal is close to uniform over the 10 non-identity elements.
        for choice in (0, 1):
            for pos in range(2):
                self.assertEqual(sum(dists[choice][pos].values()), trials)
                probs = [c / trials for c in dists[choice][pos].values()]
                self.assertLess(max(abs(pr - 0.1) for pr in probs), 0.04)
        # Empirical total-variation distance between sender views for choice 0 vs 1 is tiny.
        for pos in range(2):
            tv = 0.5 * sum(abs(dists[0][pos][v] - dists[1][pos][v]) / trials for v in support)
            self.assertLess(tv, 0.06, f"choice distinguishable at position {pos}: TV={tv:.4f}")

    def test_receiver_message_is_valid_and_choice_independent_in_real_group(self):
        p, q, g = DEFAULT_GROUP
        messages = [b"a", b"b", b"c", b"d", b"e"]
        for choice in range(5):
            sender = OTSender(messages)
            receiver = OTReceiver(5, choice)
            A = sender.first_message()
            B = receiver.choose_message(A)
            self.assertTrue(group_element(A, p, q, g))
            self.assertEqual(len(B), 5)
            self.assertTrue(all(isinstance(element, int) for element in B))
            for element in B:
                self.assertTrue(group_element(element, p, q, g))
            self.assertNotIn(1, B)                       # no degenerate identity element
            ct = sender.encrypt(B)
            self.assertEqual(receiver.decrypt(ct), messages[choice])

    def test_malformed_inputs_rejected(self):
        messages = [b"x", b"y", b"z"]
        with self.assertRaises(ValueError):
            OTSender([b"only-one"])
        with self.assertRaises(ValueError):
            OTReceiver(3, 3)
        with self.assertRaises(ValueError):
            OTReceiver(3, -1)
        sender = OTSender(messages)
        with self.assertRaises(RuntimeError):
            sender.encrypt([2, 2, 2])
        A = sender.first_message()
        receiver = OTReceiver(3, 1)
        with self.assertRaises(RuntimeError):
            receiver.decrypt([b"a", b"b", b"c"])
        with self.assertRaises(ValueError):
            OTReceiver(3, 1).choose_message(1)           # identity element
        with self.assertRaises(ValueError):
            OTReceiver(3, 1).choose_message(0)
        with self.assertRaises(ValueError):
            OTReceiver(3, 1).choose_message(DEFAULT_P - 1)   # order-2 element, not in subgroup
        B = receiver.choose_message(A)
        with self.assertRaises(ValueError):
            sender.encrypt(B[:2])
        bad_B = list(B)
        bad_B[0] = 1
        with self.assertRaises(ValueError):
            sender.encrypt(bad_B)
        with self.assertRaises(ValueError):
            receiver.decrypt([b"a", b"b"])
        ct = sender.encrypt(B)
        with self.assertRaises(RuntimeError):
            sender.encrypt(B)                            # one encryption per session
        with self.assertRaises(RuntimeError):
            receiver.choose_message(A)                   # one receiver move per session
        with self.assertRaises(OTAuthenticationError):
            receiver.decrypt([ct[0], ct[1][:-1], ct[2]])  # malformed chosen package

    def test_model_slices_transfer_and_exact_reconstruction(self):
        model = ECGCNN()
        sd = model.state_dict()
        slices, names = split_state_dict_slices(sd, expected_slices=5)
        self.assertEqual(len(slices), 5)
        self.assertEqual(names, ["features.0", "features.1", "features.2", "features.3", "classifier"])
        # Retrieve all five slices in a secret shuffled order via 5 independent 1-out-of-5 OTs.
        order = list(range(5))
        secrets.SystemRandom().shuffle(order)
        received = {}
        for chosen in order:
            recovered, stats = transfer_item(slices, chosen)
            self.assertEqual(recovered, slices[chosen])
            self.assertEqual(stats["bytes"], ot_communication_bytes(5, slices))
            self.assertEqual(stats["ciphertext_bytes"],
                             sum(len(s) + AEAD_PACKAGE_OVERHEAD for s in slices))
            received[chosen] = recovered
        merged = merge_state_dict_slices([received[i] for i in range(5)])
        self.assertEqual(state_dict_to_bytes(merged), state_dict_to_bytes(sd))
        for key, value in sd.items():
            self.assertTrue(merged[key].dtype == value.dtype and merged[key].shape == value.shape)
            self.assertTrue((merged[key] == value).all())


if __name__ == "__main__":
    unittest.main()
