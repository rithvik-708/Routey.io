"""API key format/hashing, the tenancy repository's scoping discipline, and the 0002 backfill."""

from __future__ import annotations

import inspect
from datetime import UTC, datetime

import pytest
import sqlalchemy as sa

from routy.core.apikeys import KeyHasher, generate_key, lookup_prefix, new_id
from routy.db.tenancy import TenancyRepository


def test_generated_keys_have_expected_format_and_are_unique():
    keys = {generate_key("live").plaintext for _ in range(200)}
    assert len(keys) == 200
    k = generate_key("test")
    assert k.plaintext.startswith("rty-test-") and len(k.plaintext) == len("rty-test-") + 43
    assert k.prefix == k.plaintext[:len("rty-test-") + 8] == lookup_prefix(k.plaintext)
    with pytest.raises(ValueError):
        generate_key("prod")


@pytest.mark.parametrize("token", ["", "sk-abc", "rty-live-short", "rty-prod-" + "a" * 43, "rty-live-" + "!" * 43,
                                   "rty-live-" + "a" * 44])
def test_malformed_tokens_rejected_before_lookup(token):
    assert lookup_prefix(token) is None


def test_hasher_peppered_and_constant_time_verify():
    h1, h2 = KeyHasher(b"p" * 32), KeyHasher(b"q" * 32)
    k = generate_key().plaintext
    assert h1.hash(k) != h2.hash(k)            # pepper matters: a DB dump alone cannot verify guesses
    assert h1.verify(k, h1.hash(k)) and not h1.verify(k + "x", h1.hash(k))
    assert len(h1.hash(k)) == 64 and k not in h1.hash(k)
    with pytest.raises(ValueError):
        KeyHasher(b"short")


def test_pepper_derivation_is_stable_and_explicit_pepper_wins():
    k = generate_key().plaintext
    a = KeyHasher.from_settings(None, "admin-key-0123456789")
    b = KeyHasher.from_settings(None, "admin-key-0123456789")
    c = KeyHasher.from_settings("explicit-pepper-0123456789", "admin-key-0123456789")
    assert a.hash(k) == b.hash(k) != c.hash(k)


def test_ids_are_prefixed_and_random():
    assert new_id("org").startswith("org_") and new_id("org") != new_id("org")


# Unscoped by design: platform-level organization management and authentication.
UNSCOPED = {"ensure_default_tenant", "create_org", "list_orgs", "get_org", "update_org", "find_key_by_prefix",
            "touch_key", "record_audit", "list_audit", "all_credentials", "replace_ciphertext"}


def test_every_org_owned_repository_method_takes_a_tenant_scope():
    """Lint: a new repository method touching org-owned rows must take ``scope`` first."""
    for name, fn in inspect.getmembers(TenancyRepository, inspect.iscoroutinefunction):
        if name.startswith("_") or name in UNSCOPED:
            continue
        params = list(inspect.signature(fn).parameters)
        assert params[:2] == ["self", "scope"], f"TenancyRepository.{name} must take scope as first argument"


def test_migration_0002_backfills_phase1_rows_into_default_org(tmp_path):
    from alembic import command

    from routy.db.engine import alembic_config, make_engine

    url = f"sqlite:///{(tmp_path / 'b.db').as_posix()}"
    cfg = alembic_config(url)
    command.upgrade(cfg, "0001")
    eng = make_engine(url)
    with eng.begin() as c:
        c.execute(sa.text("INSERT INTO inference_requests (request_id, created_at, endpoint, requested_model, "
                          "streaming, status, usage_source, retry_count, fallback_used, tags, ignored_params) "
                          "VALUES ('old1', :t, 'chat.completions', 'm', 0, 'success', 'provider', 0, 0, '{}', '[]')"),
                  {"t": datetime.now(UTC).isoformat(sep=" ")})
    command.upgrade(cfg, "head")
    with eng.connect() as c:
        row = c.execute(sa.text("SELECT organization_id, project_id FROM inference_requests")).one()
        orgs = c.execute(sa.text("SELECT id, allow_platform_keys FROM organizations")).all()
    assert tuple(row) == ("org_default", "prj_default")
    assert [tuple(o) for o in orgs] == [("org_default", 1)]
    eng.dispose()
