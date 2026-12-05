"""Alembic environment. URL precedence: -x url=..., the config's sqlalchemy.url (set
programmatically by routy.db.engine), then $DATABASE_URL, then the Routy default."""

from __future__ import annotations

import os

from alembic import context
from sqlalchemy import engine_from_config, pool

from routy.db.engine import sync_url
from routy.db.models import Base

config = context.config
target_metadata = Base.metadata


def _url() -> str:
    x = context.get_x_argument(as_dictionary=True)
    return sync_url(x.get("url") or config.get_main_option("sqlalchemy.url") or os.environ.get("DATABASE_URL")
                    or "sqlite:///./data/routy.db")


def run_migrations_offline() -> None:
    context.configure(url=_url(), target_metadata=target_metadata, literal_binds=True,
                      render_as_batch=True, compare_type=True)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    section = config.get_section(config.config_ini_section, {}) or {}
    section["sqlalchemy.url"] = _url()
    if section["sqlalchemy.url"].startswith("sqlite"):
        from pathlib import Path
        p = section["sqlalchemy.url"].split("///", 1)[-1]
        if p and p != ":memory:":
            Path(p).parent.mkdir(parents=True, exist_ok=True)
    connectable = engine_from_config(section, prefix="sqlalchemy.", poolclass=pool.NullPool)
    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata,
                          render_as_batch=True, compare_type=True)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
