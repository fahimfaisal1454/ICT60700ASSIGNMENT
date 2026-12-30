"""Genuine 1-out-of-N Oblivious Transfer (Chou-Orlandi, 2015) with AEAD.

Protocol (cyclic group of prime order q, generator g; RFC 3526 Group 14 here)
-----------------------------------------------------------------------------
Sender holds N messages m_0 .. m_{N-1}; receiver holds a choice k in [0, N-1].

1. Sender picks a <- Z_q, sends A = g^a.  The implicit session identifier is
   session_id = SHA-256("ECG-FL-OT-Session-v2" || A_bytes)[:16].
2. Receiver picks b_k and, for every i != k, random b_i. It sends
       B_k = g^{b_k},      B_i = A * g^{b_i}  (i != k).
3. Sender computes shared_i = B_i^a mod p, derives a 256-bit AES key with
   HKDF-SHA256(ikm = shared_i bytes, salt = session_id,
               info = "ECG-FL-OT-AEAD-Key-v2" || n_be32 || i_be32),
   and encrypts every message with AES-256-GCM using a fresh 96-bit nonce and
   associated data AAD = "ECG-FL-OT-AEAD-AAD-v2" || session_id || n_be32 || i_be32.
   Wire ciphertext package: nonce (12 B) || AES-GCM ciphertext || tag (16 B).
4. Receiver derives the same key for k from shared_k = A^{b_k} = B_k^a and
   decrypts only ciphertext k, authenticating AAD for index k. Any tampering,
   wrong key, wrong session/index AAD or malformed package raises
   OTAuthenticationError.

Receiver privacy (sender cannot tell k): for every i, B_i is a uniformly random
group element (A * g^{b_i} is a uniform re-randomization because b_i is uniform).

Sender privacy (receiver learns only m_k): for i != k the receiver would need
the AEAD key derived from B_i^a = g^{a(a + b_i)} from A = g^a and
B_i = g^{a + b_i}; this is hard under the Computational Diffie-Hellman
assumption in the random-oracle model (Chou-Orlandi). AES-256-GCM provides
confidentiality and integrity/authenticity of each selected message under the
derived one-time key. Each derived key encrypts exactly one message in one OT
session (sender enforces single use), and nonces are fresh 96-bit CSPRNG values
unique within the session; therefore nonces are never reused with the same key.
This is a research prototype, not a production-hardened or UC-secure OT library
(no malicious-sender consistency proofs beyond structural/format validation).
"""
import hashlib
import secrets
from typing import List, Optional, Sequence, Tuple

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from zkp import P as DEFAULT_P, Q as DEFAULT_Q, G as DEFAULT_G

DEFAULT_GROUP: Tuple[int, int, int] = (DEFAULT_P, DEFAULT_Q, DEFAULT_G)
AEAD_KEY_BYTES = 32          # AES-256-GCM
AEAD_NONCE_BYTES = 12        # 96-bit GCM nonce
AEAD_TAG_BYTES = 16          # 128-bit GCM tag
AEAD_PACKAGE_OVERHEAD = AEAD_NONCE_BYTES + AEAD_TAG_BYTES
SESSION_DOMAIN = b"ECG-FL-OT-Session-v2"
HKDF_INFO_KEY = b"ECG-FL-OT-AEAD-Key-v2"
AAD_DOMAIN = b"ECG-FL-OT-AEAD-AAD-v2"


class OTAuthenticationError(Exception):
    """Raised when AEAD decryption fails or a ciphertext package is malformed."""


def _element_bytes(p: int) -> int:
    return (p.bit_length() + 7) // 8


def group_element(n: int, p: int, q: int, g: int) -> bool:
    """True iff n is a non-identity element of the order-q subgroup mod p."""
    return isinstance(n, int) and 1 < n < p and pow(n, q, p) == 1


def _session_id(first_message: int, p: int) -> bytes:
    """Derive a 16-byte public session identifier from the sender's A = g^a."""
    nb = _element_bytes(p)
    return hashlib.sha256(SESSION_DOMAIN + first_message.to_bytes(nb, "big")).digest()[:16]


def _derive_aead_key(shared_element: int, p: int, session_id: bytes, index: int, n: int) -> bytes:
    """HKDF-SHA256 derivation of an independent 256-bit AES-GCM key per message index."""
    nb = _element_bytes(p)
    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=AEAD_KEY_BYTES,
        salt=session_id,
        info=HKDF_INFO_KEY + int(n).to_bytes(4, "big") + int(index).to_bytes(4, "big"),
    )
    return hkdf.derive(shared_element.to_bytes(nb, "big"))


def _build_aad(session_id: bytes, n: int, index: int) -> bytes:
    """Associated data binds the OT session, total message count and message index."""
    return AAD_DOMAIN + session_id + int(n).to_bytes(4, "big") + int(index).to_bytes(4, "big")


def aead_encrypt(key: bytes, plaintext: bytes, aad: bytes, nonce: Optional[bytes] = None) -> bytes:
    """Encrypt with AES-256-GCM and return nonce || ciphertext || 16-byte tag.

    A fresh random 96-bit nonce is generated when `nonce` is None. Callers must
    never supply the same nonce twice under the same key; OT derives a unique
    one-time key per (session, message index) and encrypts one message per key.
    """
    if not isinstance(key, (bytes, bytearray)) or len(key) != AEAD_KEY_BYTES:
        raise ValueError(f"AES-256-GCM key must be exactly {AEAD_KEY_BYTES} bytes")
    if nonce is None:
        nonce = secrets.token_bytes(AEAD_NONCE_BYTES)
    if not isinstance(nonce, (bytes, bytearray)) or len(nonce) != AEAD_NONCE_BYTES:
        raise ValueError(f"AES-GCM nonce must be exactly {AEAD_NONCE_BYTES} bytes")
    ct = AESGCM(bytes(key)).encrypt(bytes(nonce), bytes(plaintext), bytes(aad))
    return bytes(nonce) + ct


def aead_decrypt(key: bytes, package: bytes, aad: bytes) -> bytes:
    """Authenticate and decrypt nonce || ciphertext || tag; raise OTAuthenticationError."""
    if not isinstance(key, (bytes, bytearray)) or len(key) != AEAD_KEY_BYTES:
        raise ValueError(f"AES-256-GCM key must be exactly {AEAD_KEY_BYTES} bytes")
    if not isinstance(package, (bytes, bytearray)) or len(package) < AEAD_PACKAGE_OVERHEAD:
        raise OTAuthenticationError("malformed AEAD package: too short for nonce + tag")
    nonce = bytes(package[:AEAD_NONCE_BYTES])
    ciphertext = bytes(package[AEAD_NONCE_BYTES:])
    try:
        return AESGCM(bytes(key)).decrypt(nonce, ciphertext, bytes(aad))
    except InvalidTag as exc:
        raise OTAuthenticationError("AES-GCM authentication failed") from exc


class OTSender:
    """1-out-of-N OT sender (holds N messages, learns nothing about the choice)."""

    def __init__(self, messages: Sequence[bytes], group: Tuple[int, int, int] = DEFAULT_GROUP,
                 randbelow=secrets.randbelow):
        if len(messages) < 2:
            raise ValueError("1-out-of-N OT requires N >= 2 messages")
        self.messages = [bytes(m) for m in messages]
        self.n = len(self.messages)
        self.p, self.q, self.g = group
        self._randbelow = randbelow
        self._a = None
        self._A = None
        self._session_id = None
        self._last_keys = None          # exposed only for tests/inspection
        self._nonces = None             # exposed only for tests/inspection

    def first_message(self) -> int:
        """Sender move 1: return A = g^a and establish the implicit session id."""
        self._a = self._randbelow(self.q - 1) + 1
        self._A = pow(self.g, self._a, self.p)
        self._session_id = _session_id(self._A, self.p)
        self._last_keys = None
        self._nonces = None
        return self._A

    def encrypt(self, receiver_message: Sequence[int]) -> List[bytes]:
        """Sender move 3: derive per-index AEAD keys and authenticate/encrypt all items."""
        if self._a is None or self._A is None or self._session_id is None:
            raise RuntimeError("call first_message() before encrypt()")
        if self._last_keys is not None:
            raise RuntimeError("encrypt() may only be called once per OT session (no key/nonce reuse)")
        if len(receiver_message) != self.n:
            raise ValueError("receiver message must contain exactly N group elements")
        keys = []
        for index, element in enumerate(receiver_message):
            if not group_element(element, self.p, self.q, self.g):
                raise ValueError("invalid receiver group element")
            shared = pow(element, self._a, self.p)
            keys.append(_derive_aead_key(shared, self.p, self._session_id, index, self.n))
        if len(set(keys)) != self.n:
            raise RuntimeError("derived duplicate AEAD keys for distinct indices")
        # Fresh nonces, unique within this session and used once per derived key.
        nonces, used = [], set()
        while len(nonces) < self.n:
            nonce = secrets.token_bytes(AEAD_NONCE_BYTES)
            if nonce not in used:
                used.add(nonce)
                nonces.append(nonce)
        self._last_keys = keys
        self._nonces = nonces
        ciphertexts = []
        for index, (key, msg, nonce) in enumerate(zip(keys, self.messages, nonces)):
            aad = _build_aad(self._session_id, self.n, index)
            ciphertexts.append(aead_encrypt(key, msg, aad, nonce=nonce))
        return ciphertexts


class OTReceiver:
    """1-out-of-N OT receiver for a single secret choice index."""

    def __init__(self, n: int, choice: int, group: Tuple[int, int, int] = DEFAULT_GROUP,
                 randbelow=secrets.randbelow):
        if n < 2:
            raise ValueError("1-out-of-N OT requires N >= 2 messages")
        if not (isinstance(choice, int) and 0 <= choice < n):
            raise ValueError("choice must be an integer in [0, N-1]")
        self.n = n
        self.choice = choice
        self.p, self.q, self.g = group
        self._randbelow = randbelow
        self._key = None
        self._B = None
        self._session_id = None

    def choose_message(self, first_message: int) -> List[int]:
        """Receiver move 2: build B_k = g^{b_k} and B_i = A * g^{b_i} for i != k."""
        if self._B is not None:
            raise RuntimeError("choose_message() may only be called once per receiver session")
        A = first_message
        if not group_element(A, self.p, self.q, self.g):
            raise ValueError("invalid sender group element A")
        self._session_id = _session_id(A, self.p)
        # b_k uniform in [0, q-1]; require shared secret A^{b_k} != 1.
        for _ in range(128):
            b_k = self._randbelow(self.q)
            shared = pow(A, b_k, self.p)
            if shared != 1:
                break
        else:                                   # pragma: no cover - probability ~ 2^-2047
            raise RuntimeError("failed to sample receiver exponent")
        self._key = _derive_aead_key(shared, self.p, self._session_id, self.choice, self.n)
        B = []
        for i in range(self.n):
            if i == self.choice:
                element = pow(self.g, b_k, self.p)
            else:
                while True:
                    b_i = self._randbelow(self.q)
                    element = (A * pow(self.g, b_i, self.p)) % self.p
                    if element != 1:            # avoid degenerate B_i = 1 (prob 1/q)
                        break
            B.append(element)
        self._B = B
        return B

    def decrypt(self, ciphertexts: Sequence[bytes]) -> bytes:
        """Receiver move 4: authenticate and decrypt only the chosen ciphertext."""
        if self._key is None or self._session_id is None:
            raise RuntimeError("call choose_message() before decrypt()")
        if len(ciphertexts) != self.n:
            raise ValueError("expected exactly N ciphertexts")
        aad = _build_aad(self._session_id, self.n, self.choice)
        return aead_decrypt(self._key, ciphertexts[self.choice], aad)


# --------------------------------------------------------------------------- #
# Communication accounting helpers
# --------------------------------------------------------------------------- #
def ot_communication_bytes(n: int, messages: Sequence[bytes], p: int = DEFAULT_P) -> int:
    """Wire bytes for one 1-out-of-N OT: A + N receiver elements + N AEAD packages.

    Each AEAD package is nonce (12 B) || ciphertext (same length as plaintext) || tag (16 B).
    """
    elem = _element_bytes(p)
    return elem + n * elem + sum(len(bytes(m)) + AEAD_PACKAGE_OVERHEAD for m in messages)


def transfer_item(messages: Sequence[bytes], choice: int, group: Tuple[int, int, int] = DEFAULT_GROUP):
    """Convenience one-shot OT execution (sender and receiver simulated in one process).

    Returns (recovered_message, stats). Used by experiments and tests; the actual
    protocol steps are the same OTSender/OTReceiver methods above.
    """
    sender = OTSender(messages, group=group)
    receiver = OTReceiver(len(messages), choice, group=group)
    A = sender.first_message()
    B = receiver.choose_message(A)
    ciphertexts = sender.encrypt(B)
    recovered = receiver.decrypt(ciphertexts)
    stats = {"n": len(messages), "choice": choice,
             "bytes": ot_communication_bytes(len(messages), messages, group[0]),
             "ciphertext_bytes": sum(len(c) for c in ciphertexts),
             "session_id": sender._session_id.hex()}
    return recovered, stats
