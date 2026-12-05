"""The Alembic migrations must produce exactly the schema the ORM declares."""

from __future__ import annotations

from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import create_engine, inspect

from routy.db.engine import current_revision, head_revision, upgrade_head
from routy.db.models import Base


def test_upgrade_head_matches_orm_metadata(tmp_path):
    url = f"sqlite:///{(tmp_path / 'm.db').as_posix()}"
    upgrade_head(url)
    engine = create_engine(url)
    with engine.connect() as conn:
        diffs = compare_metadata(MigrationContext.configure(conn), Base.metadata)
    assert diffs == [], f"migrations drifted from ORM models: {diffs}"
    assert current_revision(engine) == head_revision(url)
    tables = set(inspect(engine).get_table_names())
    assert {"providers", "models", "model_prices", "inference_requests", "routing_executions",
            "request_bodies"} <= tables
    upgrade_head(url)  # idempotent
    engine.dispose()
