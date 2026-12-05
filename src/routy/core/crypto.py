"""Envelope encryption for BYOK provider credentials (AES-256-GCM).

Blob layout (versioned so keys can rotate without a schema change):

    b"RTY1" | len(version) (1 byte) | version (ascii) | nonce (12 bytes) | ciphertext || tag (16 bytes)

* A fresh random 96-bit nonce per encryption (never reused with the same key).
* Associated data binds a ciphertext to its row: ``org_id|credential_id|provider``. Copying a
  ciphertext into another organization's row (or another provider) fails authentication.
* Master keys come from a ``KeyProvider``. ``EnvKeyProvider`` reads ``ROUTY_MASTER_KEYS``
  (``v2:<base64>,v1:<base64>``; the first entry encrypts, every entry can decrypt). A cloud KMS is
  a different ``KeyProvider`` implementation; nothing else changes.
* Decrypted secrets live only in memory (provider instances) and are never logged or returned.
"""

from __future__ import annotations

import base64
import binascii
import os
from typing import Protocol

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

MAGIC = b"RTY1"
NONCE_LEN = 12


class CryptoError(ValueError):
    """Wrong key, wrong associated data, tampering or an unknown key version."""


class KeyProvider(Protocol):
    def active_version(self) -> str: ...

    def key(self, version: str) -> bytes: ...

    def versions(self) -> list[str]: ...


class EnvKeyProvider:
    def __init__(self, keys: dict[str, bytes], active: str):
        if active not in keys:
            raise ValueError("active master key version is not among the keys")
        for v, k in keys.items():
            if len(k) != 32:
                raise ValueError(f"master key {v!r} must be 32 bytes (AES-256)")
            if not v or len(v) > 32 or not v.replace("-", "").replace("_", "").isalnum():
                raise ValueError(f"invalid master key version {v!r}")
        self._keys = dict(keys)
        self._active = active

    @classmethod
    def parse(cls, spec: str) -> EnvKeyProvider:
        """``"v2:<b64>,v1:<b64>"``. The first entry is the active (encrypting) key."""
        keys: dict[str, bytes] = {}
        order: list[str] = []
        for part in (p.strip() for p in spec.split(",")):
            if not part:
                continue
            version, sep, b64 = part.partition(":")
            if not sep:
                raise ValueError("each master key must look like '<version>:<base64>'")
            try:
                raw = base64.b64decode(b64.strip(), validate=True)
            except (binascii.Error, ValueError):
                raise ValueError(f"master key {version.strip()!r} is not valid base64") from None
            v = version.strip()
            if v in keys:
                raise ValueError(f"duplicate master key version {v!r}")
            keys[v] = raw
            order.append(v)
        if not order:
            raise ValueError("no master keys configured")
        return cls(keys, order[0])

    def active_version(self) -> str:
        return self._active

    def key(self, version: str) -> bytes:
        try:
            return self._keys[version]
        except KeyError:
            raise CryptoError(f"unknown master key version {version!r}") from None

    def versions(self) -> list[str]:
        return list(self._keys)


def credential_aad(org_id: str, credential_id: str, provider: str) -> bytes:
    return f"{org_id}|{credential_id}|{provider}".encode()


class SecretBox:
    def __init__(self, keys: KeyProvider):
        self.keys = keys

    def encrypt(self, plaintext: str, aad: bytes) -> tuple[bytes, str]:
        version = self.keys.active_version()
        nonce = os.urandom(NONCE_LEN)
        ct = AESGCM(self.keys.key(version)).encrypt(nonce, plaintext.encode("utf-8"), aad)
        v = version.encode("ascii")
        return MAGIC + bytes([len(v)]) + v + nonce + ct, version

    @staticmethod
    def version_of(blob: bytes) -> str:
        if len(blob) < len(MAGIC) + 1 or not blob.startswith(MAGIC):
            raise CryptoError("not a Routy ciphertext")
        n = blob[len(MAGIC)]
        return blob[len(MAGIC) + 1:len(MAGIC) + 1 + n].decode("ascii", errors="replace")

    def decrypt(self, blob: bytes, aad: bytes) -> str:
        version = self.version_of(blob)
        start = len(MAGIC) + 1 + len(version.encode("ascii"))
        nonce, ct = blob[start:start + NONCE_LEN], blob[start + NONCE_LEN:]
        if len(nonce) != NONCE_LEN or len(ct) < 16:
            raise CryptoError("truncated ciphertext")
        try:
            return AESGCM(self.keys.key(version)).decrypt(nonce, ct, aad).decode("utf-8")
        except InvalidTag:
            raise CryptoError("ciphertext failed authentication (wrong key, wrong context or tampered)") from None

    def reencrypt(self, blob: bytes, aad: bytes) -> tuple[bytes, str] | None:
        """New blob under the active key, or None if it already uses it."""
        if self.version_of(blob) == self.keys.active_version():
            return None
        return self.encrypt(self.decrypt(blob, aad), aad)
