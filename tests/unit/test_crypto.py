"""AES-256-GCM envelope encryption for BYOK credentials."""

from __future__ import annotations

import base64
import os

import pytest

from routy.core.crypto import CryptoError, EnvKeyProvider, SecretBox, credential_aad


def spec(*versions: str) -> tuple[str, dict[str, bytes]]:
    keys = {v: os.urandom(32) for v in versions}
    return ",".join(f"{v}:{base64.b64encode(k).decode()}" for v, k in keys.items()), keys


AAD = credential_aad("org_a", "cred_1", "groq")


def test_round_trip_and_fresh_nonce():
    box = SecretBox(EnvKeyProvider.parse(spec("v1")[0]))
    b1, v = box.encrypt("gsk_secret_value", AAD)
    b2, _ = box.encrypt("gsk_secret_value", AAD)
    assert v == "v1" and b1 != b2                       # random nonce per encryption
    assert b"gsk_secret_value" not in b1
    assert box.decrypt(b1, AAD) == box.decrypt(b2, AAD) == "gsk_secret_value"


@pytest.mark.parametrize("other", [credential_aad("org_b", "cred_1", "groq"),     # another organization
                                   credential_aad("org_a", "cred_2", "groq"),     # another credential row
                                   credential_aad("org_a", "cred_1", "openai")])  # another provider
def test_wrong_associated_data_fails(other):
    box = SecretBox(EnvKeyProvider.parse(spec("v1")[0]))
    blob, _ = box.encrypt("secret-value-123", AAD)
    with pytest.raises(CryptoError):
        box.decrypt(blob, other)


def test_tampering_and_truncation_detected():
    box = SecretBox(EnvKeyProvider.parse(spec("v1")[0]))
    blob, _ = box.encrypt("secret-value-123", AAD)
    flipped = bytearray(blob)
    flipped[-1] ^= 1
    for bad in (bytes(flipped), blob[:-20], b"XXXX" + blob[4:], b""):
        with pytest.raises(CryptoError):
            box.decrypt(bad, AAD)


def test_wrong_master_key_fails():
    blob, _ = SecretBox(EnvKeyProvider.parse(spec("v1")[0])).encrypt("secret-value-123", AAD)
    with pytest.raises(CryptoError):
        SecretBox(EnvKeyProvider.parse(spec("v1")[0])).decrypt(blob, AAD)   # same version name, other key


def test_rotation_old_versions_decrypt_and_reencrypt_moves_to_active():
    s1, keys = spec("v1")
    old_blob, _ = SecretBox(EnvKeyProvider.parse(s1)).encrypt("secret-value-123", AAD)
    v2 = base64.b64encode(os.urandom(32)).decode()
    rotated = SecretBox(EnvKeyProvider.parse(f"v2:{v2},{s1}"))
    assert rotated.keys.active_version() == "v2"
    assert rotated.decrypt(old_blob, AAD) == "secret-value-123"
    new = rotated.reencrypt(old_blob, AAD)
    assert new is not None and new[1] == "v2" and SecretBox.version_of(new[0]) == "v2"
    assert rotated.reencrypt(new[0], AAD) is None                     # already current
    with pytest.raises(CryptoError):                                   # v1 alone cannot read v2 blobs
        SecretBox(EnvKeyProvider.parse(s1)).decrypt(new[0], AAD)


@pytest.mark.parametrize("bad", ["", "v1", "v1:not-base64!!", f"v1:{base64.b64encode(b'short').decode()}",
                                 "v1:{k},v1:{k}".format(k=base64.b64encode(os.urandom(32)).decode()),
                                 f"bad version:{base64.b64encode(os.urandom(32)).decode()}"])
def test_malformed_master_key_specs_rejected(bad):
    with pytest.raises(ValueError):
        EnvKeyProvider.parse(bad)


def test_settings_validate_master_keys():
    from pydantic import ValidationError

    from routy.config.settings import Settings
    base = {"ROUTY_API_KEY": "k" * 20, "ROUTY_ADMIN_API_KEY": "a" * 20, "_env_file": None}
    Settings(**base, ROUTY_MASTER_KEYS=spec("v1")[0])
    with pytest.raises(ValidationError):
        Settings(**base, ROUTY_MASTER_KEYS="v1:abc")
