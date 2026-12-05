"""Gateway API keys: generation, lookup prefix and peppered hashing.

Format: ``rty-live-<43 base62 chars>`` or ``rty-test-<...>`` (32 random bytes from ``secrets``).
Only ``prefix`` (the first 8 random characters, for lookup) and ``HMAC-SHA256(pepper, key)`` are
stored; the plaintext is returned exactly once, at creation. Verification is constant time.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import secrets
from dataclasses import dataclass

log = logging.getLogger(__name__)

KEY_PREFIX = "rty-"
ENVIRONMENTS = ("live", "test")
SCOPES = ("inference", "route_only", "admin")
PROJECT_SCOPES = frozenset({"inference", "route_only"})
_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
_BODY_LEN = 43            # ceil(256 / log2(62))
_LOOKUP_LEN = 8


def _base62(data: bytes, length: int) -> str:
    n = int.from_bytes(data, "big")
    out = []
    for _ in range(length):
        n, r = divmod(n, 62)
        out.append(_ALPHABET[r])
    return "".join(out)


@dataclass(frozen=True)
class GeneratedKey:
    plaintext: str
    prefix: str
    environment: str


def generate_key(environment: str = "live") -> GeneratedKey:
    if environment not in ENVIRONMENTS:
        raise ValueError(f"environment must be one of {ENVIRONMENTS}")
    body = _base62(secrets.token_bytes(32), _BODY_LEN)
    plaintext = f"{KEY_PREFIX}{environment}-{body}"
    return GeneratedKey(plaintext=plaintext, prefix=lookup_prefix(plaintext) or "", environment=environment)


def lookup_prefix(token: str) -> str | None:
    """``rty-live-AbCdEfGh`` for a well-formed key, else None (cheap rejection before any DB work)."""
    if not token.startswith(KEY_PREFIX):
        return None
    head, _, body = token[len(KEY_PREFIX):].partition("-")
    if head not in ENVIRONMENTS or len(body) != _BODY_LEN or any(c not in _ALPHABET for c in body):
        return None
    return f"{KEY_PREFIX}{head}-{body[:_LOOKUP_LEN]}"


class KeyHasher:
    """HMAC-SHA256 with a server-side pepper, so a database dump alone cannot verify guesses."""

    def __init__(self, pepper: bytes):
        if len(pepper) < 16:
            raise ValueError("key pepper must be at least 16 bytes")
        self._pepper = pepper

    @classmethod
    def from_settings(cls, pepper: str | None, admin_key: str | None) -> KeyHasher:
        if pepper:
            return cls(pepper.encode("utf-8"))
        if not admin_key:
            raise ValueError("ROUTY_KEY_PEPPER or ROUTY_ADMIN_API_KEY is required to hash API keys")
        log.warning("ROUTY_KEY_PEPPER is not set: deriving the API-key pepper from ROUTY_ADMIN_API_KEY. "
                    "Set ROUTY_KEY_PEPPER before rotating the admin key, or existing API keys stop working.")
        return cls(hmac.new(admin_key.encode("utf-8"), b"routy-api-key-pepper-v1", hashlib.sha256).digest())

    def hash(self, plaintext: str) -> str:
        return hmac.new(self._pepper, plaintext.encode("utf-8"), hashlib.sha256).hexdigest()

    def verify(self, plaintext: str, hashed: str) -> bool:
        return hmac.compare_digest(self.hash(plaintext), hashed)


def new_id(kind: str) -> str:
    """Opaque resource id, e.g. ``org_3f9c...`` (20 hex chars of randomness)."""
    return f"{kind}_{secrets.token_hex(10)}"
