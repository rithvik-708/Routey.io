"""Database engines and migrations. SQLite by default; Postgres for production.

The application uses SQLAlchemy's asyncio engine (``aiosqlite`` / ``asyncpg``) so database work
never blocks the event loop. Alembic and a few CLI/test helpers use a synchronous engine on the same
database (``sqlite`` / ``psycopg``); ``async_url``/``sync_url`` translate between the two forms.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

log = logging.getLogger(__name__)


def _project_root() -> Path:
    """Directory holding alembic.ini/migrations: $ROUTY_HOME, the source checkout, or the CWD."""
    env = os.environ.get("ROUTY_HOME")
    if env:
        return Path(env).resolve()
    src_checkout = Path(__file__).resolve().parents[3]
    if (src_checkout / "alembic.ini").exists():
        return src_checkout
    return Path.cwd()


ROOT = _project_root()
ALEMBIC_INI = ROOT / "alembic.ini"
MIGRATIONS_DIR = ROOT / "migrations"


_ASYNC_DRIVERS = {"sqlite": "sqlite+aiosqlite", "postgresql": "postgresql+asyncpg"}
_SYNC_DRIVERS = {"sqlite": "sqlite", "postgresql": "postgresql+psycopg"}


def _split_scheme(url: str) -> tuple[str, str]:
    scheme, sep, rest = url.partition("://")
    if not sep:
        raise ValueError("invalid database URL")
    dialect = scheme.split("+", 1)[0]
    if dialect == "postgres":
        dialect = "postgresql"
    return dialect, rest


def async_url(url: str) -> str:
    """``sqlite:///x.db`` -> ``sqlite+aiosqlite:///x.db``; ``postgresql[+psycopg]://`` -> ``+asyncpg``."""
    dialect, rest = _split_scheme(url)
    return f"{_ASYNC_DRIVERS.get(dialect, url.split('://', 1)[0])}://{rest}"


def sync_url(url: str) -> str:
    """Inverse of ``async_url`` (used by Alembic): ``+aiosqlite``/``+asyncpg`` -> sync drivers."""
    dialect, rest = _split_scheme(url)
    scheme = url.split("://", 1)[0]
    if dialect == "postgresql" and scheme in ("postgresql", "postgres", "postgresql+asyncpg"):
        return f"{_SYNC_DRIVERS['postgresql']}://{rest}"
    if dialect == "sqlite":
        return f"sqlite://{rest}"
    return url


def _sqlite_path(url: str) -> str:
    return url.split("///", 1)[-1] if "///" in url else ""


def _sqlite_pragmas(dbapi_conn, _rec) -> None:  # pragma: no cover - trivial
    cur = dbapi_conn.cursor()
    cur.execute("PRAGMA journal_mode=WAL")
    cur.execute("PRAGMA foreign_keys=ON")
    cur.execute("PRAGMA busy_timeout=30000")
    cur.close()


def make_async_engine(url: str) -> AsyncEngine:
    url = async_url(url)
    kwargs: dict = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        path = _sqlite_path(url)
        kwargs["connect_args"] = {"timeout": 30}
        if path in ("", ":memory:"):
            kwargs["poolclass"] = StaticPool
        else:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
    else:
        kwargs.update(pool_size=10, max_overflow=20)
    engine = create_async_engine(url, **kwargs)
    if url.startswith("sqlite"):
        event.listen(engine.sync_engine, "connect", _sqlite_pragmas)
    return engine


def make_async_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False)


async def aping(engine: AsyncEngine) -> bool:
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return True
    except Exception:
        log.exception("database ping failed")
        return False


def make_engine(url: str) -> Engine:
    """Synchronous engine (Alembic, CLI and tests)."""
    url = sync_url(url)
    kwargs: dict = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False, "timeout": 30}
        path = url.split("///", 1)[-1] if "///" in url else ""
        if path and path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(url, **kwargs)
    if url.startswith("sqlite"):
        event.listen(engine, "connect", _sqlite_pragmas)
    return engine


def alembic_config(url: str):
    from alembic.config import Config

    cfg = Config(str(ALEMBIC_INI))
    cfg.set_main_option("script_location", str(MIGRATIONS_DIR))
    cfg.set_main_option("sqlalchemy.url", sync_url(url).replace("%", "%%"))
    return cfg


def upgrade_head(url: str) -> None:
    from alembic import command

    command.upgrade(alembic_config(url), "head")


def current_revision(engine: Engine) -> str | None:
    from alembic.runtime.migration import MigrationContext

    with engine.connect() as conn:
        return MigrationContext.configure(conn).get_current_revision()


def head_revision(url: str) -> str | None:
    from alembic.script import ScriptDirectory

    return ScriptDirectory.from_config(alembic_config(url)).get_current_head()


def ping(engine: Engine) -> bool:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        log.exception("database ping failed")
        return False
