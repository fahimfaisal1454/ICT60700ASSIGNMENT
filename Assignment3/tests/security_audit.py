"""Structured security audit for ZKP and OT modules (run after unit tests).

Writes:
  results/security_tests/security_tests.csv
  results/security_tests/security_summary.csv
and prints a summary table. All trials are executed live; nothing is fabricated.
"""
import random
import secrets
import sys
import time
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from assignment3_experiments import validate_state_dict_structure  # noqa: E402
from model import ECGCNN, merge_state_dict_slices, split_state_dict_slices, state_dict_to_bytes  # noqa: E402
from oblivious_transfer import (AEAD_KEY_BYTES, AEAD_NONCE_BYTES,  # noqa: E402
                                DEFAULT_GROUP, DEFAULT_P, OTAuthenticationError,
                                OTReceiver, OTSender, _build_aad, aead_decrypt,
                                aead_encrypt, group_element, ot_communication_bytes,
                                transfer_item)
from zkp import (P, Q, generate_keypair, prove_update, verify_update_proof)  # noqa: E402

SEC_DIR = ROOT / "results" / "security_tests"
TOY_GROUP = (23, 11, 2)


def _modified(sd, delta=0.01):
    out = OrderedDict()
    changed = False
    for k, v in sd.items():
        c = v.detach().clone()
        if not changed and c.is_floating_point():
            c.view(-1)[0] += delta
            changed = True
        out[k] = c
    return out


def _modified_buffer(sd):
    out = OrderedDict((k, v.detach().clone()) for k, v in sd.items())
    key = next(k for k, v in out.items() if not v.is_floating_point())
    out[key] += 1
    return out


def _missing_key(sd):
    return OrderedDict((k, v.detach().clone()) for k, v in list(sd.items())[:-1])


def run_zkp_audit(n_trials: int = 10):
    rows = []
    model = ECGCNN()
    sd = OrderedDict((k, v.detach().clone()) for k, v in model.state_dict().items())
    alice_x, alice_y = generate_keypair()
    bob_x, bob_y = generate_keypair()
    t0 = time.perf_counter()
    for _ in range(n_trials):
        proof = prove_update(alice_x, "alice", 5, sd)
        # 1. Valid proof verifies (positive control)
        rows.append(("ZKP", "valid_honest_proof", "accept", 5,
                     int(verify_update_proof(alice_y, proof, sd, 5, "alice")[0])))
        # 2. Forged response
        bad = replace(proof, s=(proof.s + 1) % Q)
        rows.append(("ZKP", "forged_response", "reject", 5,
                     int(not verify_update_proof(alice_y, bad, sd, 5, "alice")[0])))
        # 3. Forged proof signed by attacker key under victim identity
        forged = prove_update(bob_x, "alice", 5, sd)
        rows.append(("ZKP", "forged_proof_attacker_key", "reject", 5,
                     int(not verify_update_proof(alice_y, forged, sd, 5, "alice")[0])))
        # 4. Modified model weights after proof
        rows.append(("ZKP", "modified_update_weights", "reject", 5,
                     int(not verify_update_proof(alice_y, proof, _modified(sd), 5, "alice")[0])))
        # 5. Modified integer BN buffer after proof
        rows.append(("ZKP", "modified_update_bn_buffer", "reject", 5,
                     int(not verify_update_proof(alice_y, proof, _modified_buffer(sd), 5, "alice")[0])))
        # 6. Commitment tampering in the proof
        tampered = replace(proof, commitment=("0" if proof.commitment[0] != "0" else "1") + proof.commitment[1:])
        rows.append(("ZKP", "tampered_commitment", "reject", 5,
                     int(not verify_update_proof(alice_y, tampered, sd, 5, "alice")[0])))
        # 7. Replay into another round
        rows.append(("ZKP", "stale_round_replay", "reject", 5,
                     int(not verify_update_proof(alice_y, proof, sd, 6, "alice")[0])))
        # 8. Client identity substitution
        rows.append(("ZKP", "wrong_client_identity", "reject", 5,
                     int(not verify_update_proof(alice_y, proof, sd, 5, "bob")[0])))
        # 9. Wrong registered public key
        rows.append(("ZKP", "wrong_public_key", "reject", 5,
                     int(not verify_update_proof(bob_y, proof, sd, 5, "alice")[0])))
        # 10. Valid proof over a structurally malformed update (structure gate)
        mal = _missing_key(sd)
        mal_proof = prove_update(alice_x, "alice", 5, mal)
        struct_ok, _ = validate_state_dict_structure(mal, sd)
        proof_ok, _ = verify_update_proof(alice_y, mal_proof, mal, 5, "alice")
        rows.append(("ZKP", "malformed_state_structure_gate", "reject", 5,
                     int(not (struct_ok and proof_ok))))
        # 11. Modified proof commitment r (still a subgroup element, wrong response)
        bad_r = replace(proof, r=(proof.r * 4) % P)
        rows.append(("ZKP", "modified_proof_r", "reject", 5,
                     int(not verify_update_proof(alice_y, bad_r, sd, 5, "alice")[0])))
        # 12. Re-labelled round claim verified against the claimed round (challenge binding)
        relabeled = replace(proof, round_id=6)
        rows.append(("ZKP", "tampered_round_claim", "reject", 5,
                     int(not verify_update_proof(alice_y, relabeled, sd, 6, "alice")[0])))
    elapsed = time.perf_counter() - t0
    return rows, elapsed


def run_ot_audit(n_trials: int = 5, model_trials: int = 1):
    rows = []
    p, q, g = DEFAULT_GROUP
    messages = [b"item-0", b"item-1-longer", secrets.token_bytes(256), b"item-3", b"item-4"]
    t0 = time.perf_counter()
    for _ in range(n_trials):
        for choice in range(len(messages)):
            rec, stats = transfer_item(messages, choice)
            rows.append(("OT", "correctness_all_selection_indices", "accept", 5,
                         int(rec == messages[choice])))
    # Model slices via all 5 selection indices (each trial retrieves all 5 slices via OT).
    model = ECGCNN()
    sd = model.state_dict()
    slices, _ = split_state_dict_slices(sd, 5)
    for _ in range(model_trials):
        order = list(range(5))
        secrets.SystemRandom().shuffle(order)
        received = {}
        for chosen in order:
            rec, stats = transfer_item(slices, chosen)
            rows.append(("OT", "model_slice_transfer_correctness", "accept", 5,
                         int(rec == slices[chosen])))
            rows.append(("OT", "communication_accounting", "accept", 5,
                         int(stats["bytes"] == ot_communication_bytes(5, slices))))
            received[chosen] = rec
        merged = merge_state_dict_slices([received[i] for i in range(5)])
        rows.append(("OT", "model_slice_exact_reconstruction", "accept", 5,
                     int(state_dict_to_bytes(merged) == state_dict_to_bytes(sd))))
    # Sender privacy: receiver cannot decrypt unchosen items.
    for _ in range(n_trials):
        for choice in range(len(messages)):
            sender = OTSender(messages)
            receiver = OTReceiver(len(messages), choice)
            A = sender.first_message()
            B = receiver.choose_message(A)
            ct = sender.encrypt(B)
            ok_chosen = (receiver.decrypt(ct) == messages[choice]
                         and receiver._key == sender._last_keys[choice])
            unchosen_ok = True
            for j in range(len(messages)):
                if j == choice:
                    continue
                try:
                    aead_decrypt(receiver._key, ct[j],
                                 _build_aad(receiver._session_id, len(messages), j))
                    unchosen_ok = False
                except OTAuthenticationError:
                    pass
            rows.append(("OT", "sender_privacy_unchosen_not_recovered", "accept", 5,
                         int(ok_chosen and unchosen_ok)))
    # AEAD ciphertext tampering (nonce, ciphertext body, authentication tag).
    for _ in range(n_trials):
        for choice in range(len(messages)):
            sender = OTSender(messages)
            receiver = OTReceiver(len(messages), choice)
            A = sender.first_message()
            B = receiver.choose_message(A)
            ct = sender.encrypt(B)
            ok = receiver.decrypt(ct) == messages[choice]
            for pos in (0, AEAD_NONCE_BYTES, AEAD_NONCE_BYTES + 1, len(ct[choice]) - 1):
                tampered = bytearray(ct[choice])
                tampered[pos] ^= 0x01
                bad = list(ct)
                bad[choice] = bytes(tampered)
                try:
                    receiver.decrypt(bad)
                    ok = False
                except OTAuthenticationError:
                    pass
            rows.append(("OT", "aead_ciphertext_tampering_rejected", "reject", 5, int(ok)))
    # Wrong AEAD key / wrong session-index AAD binding.
    for _ in range(n_trials):
        for choice in range(len(messages)):
            sender = OTSender(messages)
            receiver = OTReceiver(len(messages), choice)
            A = sender.first_message()
            B = receiver.choose_message(A)
            ct = sender.encrypt(B)
            aad = _build_aad(receiver._session_id, receiver.n, choice)
            ok = True
            try:
                aead_decrypt(secrets.token_bytes(AEAD_KEY_BYTES), ct[choice], aad)
                ok = False
            except OTAuthenticationError:
                pass
            try:
                other_aad = _build_aad(receiver._session_id, receiver.n,
                                       (choice + 1) % receiver.n)
                aead_decrypt(receiver._key, ct[choice], other_aad)
                ok = False
            except OTAuthenticationError:
                pass
            try:
                wrong_session = _build_aad(secrets.token_bytes(16), receiver.n, choice)
                aead_decrypt(receiver._key, ct[choice], wrong_session)
                ok = False
            except OTAuthenticationError:
                pass
            rows.append(("OT", "aead_wrong_key_and_aad_binding_rejected", "reject", 5, int(ok)))
    # Invalid nonce lengths, tampered nonce, truncated/extended package rejection.
    for _ in range(n_trials):
        key = secrets.token_bytes(AEAD_KEY_BYTES)
        aad = _build_aad(secrets.token_bytes(16), 5, 2)
        msg = b"authenticated-payload"
        ok = True
        for bad_len in (0, 11, 13, 16):
            try:
                aead_encrypt(key, msg, aad, nonce=b"\x00" * bad_len)
                ok = False
            except ValueError:
                pass
        pkg = aead_encrypt(key, msg, aad)
        for bad_pkg in (pkg[:AEAD_NONCE_BYTES], pkg[:-1], pkg + b"\x00"):
            try:
                aead_decrypt(key, bad_pkg, aad)
                ok = False
            except OTAuthenticationError:
                pass
        tampered = bytearray(pkg)
        tampered[0] ^= 0x01
        try:
            aead_decrypt(key, bytes(tampered), aad)
            ok = False
        except OTAuthenticationError:
            pass
        rows.append(("OT", "aead_invalid_nonce_malformed_package_rejected", "reject", 5, int(ok)))
    # Repeated sessions must not reuse A, B vectors, derived keys, session ids or nonces.
    for _ in range(n_trials):
        seen_A, seen_B, seen_keys, seen_rkeys = set(), set(), set(), set()
        seen_nonces, seen_sids = set(), set()
        ok = True
        for _session in range(5):
            choice = secrets.randbelow(len(messages))
            sender = OTSender(messages)
            receiver = OTReceiver(len(messages), choice)
            A = sender.first_message()
            B = receiver.choose_message(A)
            ct = sender.encrypt(B)
            ok = ok and receiver.decrypt(ct) == messages[choice]
            seen_A.add(A)
            seen_B.add(tuple(B))
            seen_keys.update(sender._last_keys)
            seen_rkeys.add(receiver._key)
            seen_sids.add(sender._session_id)
            seen_nonces.update(c[:AEAD_NONCE_BYTES] for c in ct)
        ok = ok and (len(seen_A) == 5 and len(seen_B) == 5 and len(seen_keys) == 25
                     and len(seen_rkeys) == 5 and len(seen_nonces) == 25
                     and len(seen_sids) == 5)
        rows.append(("OT", "repeated_sessions_fresh_crypto_material", "accept", 5, int(ok)))
    # Sender single-encryption and receiver single-choice guard rails.
    for _ in range(n_trials):
        sender = OTSender(messages)
        receiver = OTReceiver(len(messages), 0)
        A = sender.first_message()
        B = receiver.choose_message(A)
        sender.encrypt(B)
        ok = True
        try:
            sender.encrypt(B)
            ok = False
        except RuntimeError:
            pass
        try:
            receiver.choose_message(A)
            ok = False
        except RuntimeError:
            pass
        rows.append(("OT", "single_use_key_and_receiver_guard", "reject", 5, int(ok)))
    # Receiver privacy: sender view B only consists of valid subgroup elements for every choice.
    for choice in range(len(messages)):
        sender = OTSender(messages)
        receiver = OTReceiver(len(messages), choice)
        A = sender.first_message()
        B = receiver.choose_message(A)
        ok = group_element(A, p, q, g) and len(B) == len(messages) and all(
            group_element(x, p, q, g) and x != 1 for x in B)
        rows.append(("OT", "receiver_privacy_view_valid_group_elements", "accept", 5, int(ok)))
    # Statistical receiver privacy in toy safe-prime group (TV between choice-0 and choice-1 views).
    rng = random.Random(20240517)
    tp, tq, tg = TOY_GROUP
    sender = OTSender([b"0", b"1"], group=TOY_GROUP, randbelow=lambda n: 4)
    A = sender.first_message()
    trials = 3000
    subgroup = {pow(tg, e, tp) for e in range(tq)} - {1}
    dists = {}
    for choice in (0, 1):
        counts = [{v: 0 for v in subgroup} for _ in range(2)]
        for _ in range(trials):
            recv = OTReceiver(2, choice, group=TOY_GROUP, randbelow=rng.randrange)
            B = recv.choose_message(A)
            for pos, x in enumerate(B):
                counts[pos][x] += 1
        dists[choice] = counts
    tv_max = 0.0
    for pos in range(2):
        tv = 0.5 * sum(abs(dists[0][pos][v] - dists[1][pos][v]) / trials for v in subgroup)
        tv_max = max(tv_max, tv)
    rows.append(("OT", "receiver_privacy_toy_group_tv_lt_0.05", "accept", 5, int(tv_max < 0.05)))
    # Malformed inputs rejected.
    sender = OTSender(messages)
    A = sender.first_message()
    malformed_cases = [
        lambda: OTReceiver(5, 5),
        lambda: OTReceiver(5, -1),
        lambda: OTReceiver(5, 1).choose_message(1),
        lambda: OTReceiver(5, 1).choose_message(DEFAULT_P - 1),
        lambda: sender.encrypt([1] * 5),
        lambda: sender.encrypt([A] * 4),
    ]
    for fn in malformed_cases:
        try:
            fn()
            passed = 0
        except (ValueError, RuntimeError):
            passed = 1
        rows.append(("OT", "malformed_input_rejected", "reject", 5, passed))
    elapsed = time.perf_counter() - t0
    return rows, elapsed, tv_max


def main():
    SEC_DIR.mkdir(parents=True, exist_ok=True)
    print("Running structured ZKP security audit...", flush=True)
    zkp_rows, zkp_elapsed = run_zkp_audit(n_trials=10)
    print(f"  ZKP audit trials completed in {zkp_elapsed:.1f}s", flush=True)
    print("Running structured OT security audit...", flush=True)
    ot_rows, ot_elapsed, tv_max = run_ot_audit(n_trials=5, model_trials=1)
    print(f"  OT audit trials completed in {ot_elapsed:.1f}s", flush=True)

    raw = zkp_rows + ot_rows
    # Rows are (category, test_name, expectation, _unused, passed_single_trial); aggregate per test.
    data = pd.DataFrame(raw, columns=["category", "test_name", "expectation", "_unit", "passed"])
    grouped = data.groupby(["category", "test_name", "expectation"], as_index=False).agg(
        trials=("passed", "size"), passed=("passed", "sum"))
    grouped["success_rate"] = grouped["passed"] / grouped["trials"]
    grouped["all_passed"] = grouped["passed"] == grouped["trials"]
    grouped["description"] = grouped.apply(
        lambda r: ("all outcomes as expected" if r["all_passed"]
                   else f"{int(r['trials'] - r['passed'])} unexpected outcomes"), axis=1)
    grouped.to_csv(SEC_DIR / "security_tests.csv", index=False, float_format="%.6f")

    summary_rows = []
    for cat in ("ZKP", "OT"):
        sub = data[data["category"] == cat]
        summary_rows.append({
            "category": cat, "total_trials": len(sub), "passed": int(sub["passed"].sum()),
            "failed": int(len(sub) - sub["passed"].sum()),
            "success_rate": sub["passed"].sum() / len(sub),
            "tests": grouped[grouped["category"] == cat]["test_name"].nunique(),
        })
    all_sub = data
    summary_rows.append({
        "category": "ALL", "total_trials": len(all_sub), "passed": int(all_sub["passed"].sum()),
        "failed": int(len(all_sub) - all_sub["passed"].sum()),
        "success_rate": all_sub["passed"].sum() / len(all_sub),
        "tests": grouped["test_name"].nunique(),
    })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(SEC_DIR / "security_summary.csv", index=False, float_format="%.6f")
    print("\n=== SECURITY TEST DETAIL ===")
    print(grouped[["category", "test_name", "expectation", "trials", "passed", "success_rate"]].to_string(index=False))
    print("\n=== SECURITY AUDIT SUMMARY ===")
    print(summary.to_string(index=False))
    print(f"\nToy-group receiver-privacy max total-variation distance = {tv_max:.4f}")
    print(f"Audit written to: {SEC_DIR}")


if __name__ == "__main__":
    main()
