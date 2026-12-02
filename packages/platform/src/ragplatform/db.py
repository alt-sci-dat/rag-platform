"""Relational store for platform data: tenants and the audit log.

Configured with ``DATABASE_URL`` (SQLAlchemy URL). Postgres in production
(``postgresql+psycopg://user:pass@host/db``); SQLite works for development and
tests (``sqlite:///./platform.db``). Without it the platform runs without a
database: tenants come from tokens only and audit events go to the log.

The schema is managed by Alembic migrations shipped in this package. Each
replica runs ``Database.migrate()`` on startup; on Postgres an advisory lock
makes concurrent replicas take turns, so only one applies a migration.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import (
    JSON,
    BigInteger,
    Column,
    DateTime,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
    text,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

logger = logging.getLogger(__name__)

# Any number, the same in every replica: the Postgres advisory lock for migrations.
_MIGRATION_LOCK_ID = 7_243_115_001

metadata = MetaData()

tenants = Table(
    "tenants",
    metadata,
    Column("id", String(64), primary_key=True),
    Column("name", String(200), nullable=False, default=""),
    # active | suspended
    Column("status", String(16), nullable=False, default="active"),
    Column("created_at", DateTime(timezone=True), nullable=False),
)

audit_events = Table(
    "audit_events",
    metadata,
    Column(
        "id",
        BigInteger().with_variant(Integer, "sqlite"),
        primary_key=True,
        autoincrement=True,
    ),
    Column("ts", DateTime(timezone=True), nullable=False),
    Column("tenant_id", String(64), nullable=False),
    Column("actor_id", String(64), nullable=False),
    Column("actor_name", String(200), nullable=False, default=""),
    Column("service", String(64), nullable=False),
    Column("action", String(64), nullable=False),
    Column("target", String(300), nullable=False, default=""),
    # success | denied | error
    Column("outcome", String(16), nullable=False),
    Column("request_id", String(128), nullable=False, default=""),
    Column("details", JSON, nullable=False, default=dict),
    Index("ix_audit_events_tenant_ts", "tenant_id", "ts"),
)


def utcnow() -> datetime:
    return datetime.now(UTC)


class Database:
    def __init__(self, url: str, *, engine: Engine | None = None):
        self.url = url
        kwargs: dict = {"pool_pre_ping": True}
        if url.startswith("sqlite"):
            kwargs = {"connect_args": {"check_same_thread": False}}
        else:
            kwargs.update(pool_size=5, max_overflow=5, pool_timeout=5, pool_recycle=1800)
        self.engine = engine or create_engine(url, **kwargs)
        self._sessions = sessionmaker(self.engine, expire_on_commit=False)

    @property
    def dialect(self) -> str:
        return self.engine.dialect.name

    @contextmanager
    def session(self) -> Iterator[Session]:
        """A unit of work: committed on success, rolled back on error."""
        with self._sessions() as s, s.begin():
            yield s

    def ping(self) -> None:
        with self.engine.connect() as conn:
            conn.execute(text("SELECT 1"))

    def migrate(self) -> None:
        """Upgrade the schema to the latest migration."""
        from alembic import command

        cfg = alembic_config(self.url)
        with self.engine.connect() as conn:
            if self.dialect == "postgresql":
                conn.execute(text("SELECT pg_advisory_lock(:id)"), {"id": _MIGRATION_LOCK_ID})
            try:
                cfg.attributes["connection"] = conn
                command.upgrade(cfg, "head")
                conn.commit()
            finally:
                if self.dialect == "postgresql":
                    conn.execute(
                        text("SELECT pg_advisory_unlock(:id)"), {"id": _MIGRATION_LOCK_ID}
                    )
                    conn.commit()
        logger.info("Database schema is up to date", extra={"dialect": self.dialect})

    def dispose(self) -> None:
        self.engine.dispose()


def alembic_config(url: str):
    from alembic.config import Config

    cfg = Config()
    cfg.set_main_option("script_location", str(Path(__file__).parent / "migrations"))
    # ConfigParser interpolation: a literal % in a password must be doubled.
    cfg.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    return cfg


def main(argv: list[str] | None = None) -> int:
    """``python -m ragplatform.db upgrade``: apply migrations to DATABASE_URL."""
    import argparse
    import os

    parser = argparse.ArgumentParser(description="Platform database tools.")
    parser.add_argument("command", choices=["upgrade", "ping"])
    args = parser.parse_args(argv)
    url = os.getenv("DATABASE_URL", "")
    if not url:
        parser.error("DATABASE_URL is not set")
    db = Database(url)
    if args.command == "upgrade":
        db.migrate()
    else:
        db.ping()
    print("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
