"""Genuine Schnorr Sigma protocol bound to client model-update commitments.

What this module proves
-----------------------
Each client owns a long-term Schnorr key pair (x, y = g^x mod p). For every
local model update it computes a SHA-256 binding commitment to the canonical
serialized state_dict and a Fiat-Shamir (non-interactive) Schnorr proof of
knowledge of x, where the challenge hash binds:

    (domain, group, y, r, update_commitment, client_id, round_id).

An honest verifier checks the commitment against the received update and the
Schnorr equation g^s == r * y^c (mod p). Therefore a valid proof demonstrates
that the sender knows the secret key registered for `client_id` and that the
proof was created for exactly this round and this update payload.

What this module does NOT prove
-------------------------------
A basic Schnorr proof only proves knowledge of a discrete logarithm. It does
NOT prove that the update has bounded L2 norm, that it was produced by honest
training, or that its weights are non-poisoned. A registered malicious client
can create a valid proof for an arbitrary (finite, correctly shaped) update.
Proving a norm bound requires a different proof system (e.g. lattice-based or
range proofs over committed integers), which is outside this implementation.

Group: RFC 3526 2048-bit MODP Group 14 (safe prime p, q = (p-1)/2, g = 2),
which gives a prime-order subgroup of order q. Randomness comes from the
`secrets` module (operating-system CSPRNG). Fiat-Shamir makes the Sigma
protocol non-interactive in the random-oracle model (SHA-256).
"""
import hashlib
import hmac
import secrets
from dataclasses import dataclass
from typing import Optional, Tuple, Union

from model import state_dict_to_bytes

# RFC 3526 Group 14: 2048-bit MODP group, safe prime p, q = (p-1)/2 is prime.
P = int(
    "FFFFFFFFFFFFFFFFC90FDAA22168C234C4C6628B80DC1CD1"
    "29024E088A67CC74020BBEA63B139B22514A08798E3404DD"
    "EF9519B3CD3A431B302B0A6DF25F14374FE1356D6D51C245"
    "E485B576625E7EC6F44C42E9A637ED6B0BFF5CB6F406B7ED"
    "EE386BFB5A899FA5AE9F24117C4B1FE649286651ECE45B3D"
    "C2007CB8A163BF0598DA48361C55D39A69163FA8FD24CF5F"
    "83655D23DCA3AD961C62F356208552BB9ED529077096966D"
    "670C354E4ABC9804F1746C08CA18217C32905E462E36CE3B"
    "E39E772C180E86039B2783A2EC07A28FB5C55DF06F4C52C9"
    "DE2BCBF6955817183995497CEA956AE515D2261898FA0510"
    "15728E5A8AACAA68FFFFFFFFFFFFFFFF", 16,
)
Q = (P - 1) // 2
G = 2
P_BYTES = (P.bit_length() + 7) // 8          # 256 bytes for hashing group elements

DOMAIN = b"ECG-FL-Schnorr-Update-Proof-v1"
COMMIT_DOMAIN = b"ECG-FL-Update-Commitment-v1"


# --------------------------------------------------------------------------- #
# Group helpers and interactive Sigma protocol primitives
# --------------------------------------------------------------------------- #
def random_scalar(randbelow=secrets.randbelow) -> int:
    """Uniform non-zero exponent in [1, q-1] from a CSPRNG (or supplied source)."""
    return randbelow(Q - 1) + 1


def is_valid_public_key(public_key: int) -> bool:
    """Check that y is a non-identity element of the order-q subgroup."""
    return (
        isinstance(public_key, int)
        and 1 < public_key < P
        and pow(public_key, Q, P) == 1
    )


def generate_keypair(randbelow=secrets.randbelow) -> Tuple[int, int]:
    """Generate a Schnorr key pair (secret x, public y = g^x mod p)."""
    secret = random_scalar(randbelow)
    return secret, pow(G, secret, P)


def schnorr_commit(nonce: Optional[int] = None, randbelow=secrets.randbelow) -> Tuple[int, int]:
    """Sigma move 1 (prover): pick nonce k, return (k, r = g^k mod p)."""
    k = random_scalar(randbelow) if nonce is None else int(nonce)
    if not 0 < k < Q:
        raise ValueError("nonce must be in [1, q-1]")
    return k, pow(G, k, P)


def _commitment_bytes(commitment: Union[bytes, str]) -> bytes:
    if isinstance(commitment, str):
        return bytes.fromhex(commitment)
    return bytes(commitment)


def schnorr_challenge(public_key: int, r: int, commitment: Union[bytes, str],
                      client_id: str, round_id: int, domain: bytes = DOMAIN) -> int:
    """Sigma challenge / Fiat-Shamir hash c = H(transcript) mod q."""
    h = hashlib.sha256()
    h.update(domain)
    h.update(b"|p=" + str(P).encode())
    h.update(b"|g=" + str(G).encode())
    h.update(b"|y=" + int(public_key).to_bytes(P_BYTES, "big"))
    h.update(b"|r=" + int(r).to_bytes(P_BYTES, "big"))
    h.update(b"|commit=" + _commitment_bytes(commitment))
    h.update(b"|client=" + str(client_id).encode("utf-8"))
    h.update(b"|round=" + str(int(round_id)).encode("ascii"))
    return int.from_bytes(h.digest(), "big") % Q


def schnorr_respond(secret_key: int, nonce: int, challenge: int) -> int:
    """Sigma move 3 (prover): s = (k + c * x) mod q."""
    if not (0 < secret_key < Q and 0 < nonce < Q and 0 <= challenge < Q):
        raise ValueError("invalid secret, nonce or challenge")
    return (nonce + challenge * secret_key) % Q


def schnorr_verify_response(public_key: int, r: int, s: int, challenge: int) -> bool:
    """Verify g^s == r * y^c (mod p) with strict group-range checks."""
    if not is_valid_public_key(public_key):
        return False
    if not (isinstance(r, int) and isinstance(s, int) and isinstance(challenge, int)):
        return False
    if not (1 < r < P and pow(r, Q, P) == 1):
        return False
    if not (0 < s < Q and 0 <= challenge < Q):
        return False
    lhs = pow(G, s, P)
    rhs = (r * pow(public_key, challenge, P)) % P
    return lhs == rhs


# --------------------------------------------------------------------------- #
# Model-update commitment and non-interactive proof (Fiat-Shamir)
# --------------------------------------------------------------------------- #
def commit_state_dict(state_dict) -> bytes:
    """Binding commitment (SHA-256) to canonical state_dict bytes (32 raw bytes)."""
    return hashlib.sha256(COMMIT_DOMAIN + state_dict_to_bytes(state_dict)).digest()


def commit_state_dict_hex(state_dict) -> str:
    return commit_state_dict(state_dict).hex()


@dataclass(frozen=True)
class SchnorrProof:
    """Non-interactive Schnorr proof bound to an update commitment and context."""
    client_id: str
    round_id: int
    commitment: str          # 64-char hex SHA-256 of the update
    r: int                   # commitment g^k mod p
    s: int                   # response (k + c*x) mod q

    def to_dict(self) -> dict:
        return {"client_id": self.client_id, "round_id": self.round_id,
                "commitment": self.commitment, "r": self.r, "s": self.s}

    @classmethod
    def from_dict(cls, data: dict) -> "SchnorrProof":
        if not isinstance(data, dict):
            raise ValueError("proof must be a dict")
        try:
            proof = cls(client_id=str(data["client_id"]), round_id=int(data["round_id"]),
                        commitment=str(data["commitment"]), r=int(data["r"]), s=int(data["s"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"malformed proof: {exc}") from exc
        return proof


def prove_update(secret_key: int, client_id: str, round_id: int, state_dict,
                 nonce: Optional[int] = None) -> SchnorrProof:
    """Commit to `state_dict` and produce a Schnorr proof bound to it."""
    public_key = pow(G, secret_key, P)
    commitment = commit_state_dict(state_dict).hex()
    k, r = schnorr_commit(nonce=nonce)
    challenge = schnorr_challenge(public_key, r, commitment, client_id, round_id)
    s = schnorr_respond(secret_key, k, challenge)
    return SchnorrProof(client_id=client_id, round_id=int(round_id),
                        commitment=commitment, r=r, s=s)


def verify_update_proof(public_key: int, proof: SchnorrProof, state_dict,
                        expected_round: Optional[int] = None,
                        expected_client_id: Optional[str] = None) -> Tuple[bool, str]:
    """Verify proof + update commitment before aggregation.

    Returns (accepted, reason). This checks: proof structure, registered public
    key, client/round binding, SHA-256 commitment recomputed from the received
    update, and the Schnorr verification equation.
    """
    if not isinstance(proof, SchnorrProof):
        return False, "malformed proof object"
    if expected_client_id is not None and proof.client_id != expected_client_id:
        return False, "client_id mismatch"
    if expected_round is not None and proof.round_id != int(expected_round):
        return False, "round_id mismatch (stale or replayed proof)"
    try:
        commitment = bytes.fromhex(proof.commitment)
    except (ValueError, TypeError):
        return False, "malformed commitment hex"
    if len(commitment) != 32:
        return False, "malformed commitment length"
    if not is_valid_public_key(public_key):
        return False, "unregistered or invalid public key"
    recomputed = commit_state_dict(state_dict)
    if not hmac.compare_digest(recomputed, commitment):
        return False, "commitment mismatch (update modified after proof)"
    try:
        challenge = schnorr_challenge(public_key, proof.r, commitment,
                                      proof.client_id, proof.round_id)
        ok = schnorr_verify_response(public_key, proof.r, proof.s, challenge)
    except (ValueError, OverflowError, TypeError):
        return False, "malformed proof elements"
    if not ok:
        return False, "Schnorr response verification failed (forged proof)"
    return True, "ok"
