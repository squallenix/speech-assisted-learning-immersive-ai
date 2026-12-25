"""SQLite WAL storage, ordered SQL migrations, and core settings persistence."""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from storage.repos_knowledge import KnowledgeStorageMixin, escape_fts5_query
from storage.repos_study import StudyStorageMixin
from storage.repos_vocab_search import VocabSearchStorageMixin

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"

# Reject secret-looking setting keys so credentials are never written to SQLite.
_FORBIDDEN_SETTING_KEY_PATTERN = re.compile(
    r"(api[_-]?key|secret|password|passwd|credential|bearer|private[_-]?key|access[_-]?token)",
    re.IGNORECASE,
)

__all__ = ["MIGRATIONS_DIR", "SQLiteStorage", "SecretStorageError", "escape_fts5_query"]


class SecretStorageError(ValueError):
    """Raised when caller attempts to persist a credential in SQLite settings."""


class SQLiteStorage(KnowledgeStorageMixin, StudyStorageMixin, VocabSearchStorageMixin):
    """Single-writer friendly SQLite WAL storage manager with short transactions."""

    def __init__(self, db_path: Path | str, migrations_dir: Path | None = None) -> None:
        self.db_path = Path(db_path)
        self.migrations_dir = migrations_dir or MIGRATIONS_DIR

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a configured SQLite connection wrapped in an automatic transaction."""
        conn = self._connect()
        try:
            conn.execute("BEGIN;")
            yield conn
            conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def initialize(self) -> list[str]:
        """Run all pending SQL migrations in lexical order and return applied names."""
        applied_now: list[str] = []
        migration_files = sorted(self.migrations_dir.glob("*.sql"))

        conn = self._connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    applied_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
                );
                """
            )
            existing = {
                row["version"] for row in conn.execute("SELECT version FROM schema_migrations;").fetchall()
            }
            for sql_file in migration_files:
                version = sql_file.stem.split("_", 1)[0]
                if version in existing:
                    continue
                sql_script = sql_file.read_text(encoding="utf-8")
                escaped_version = version.replace("'", "''")
                escaped_name = sql_file.name.replace("'", "''")
                transactional_script = (
                    "PRAGMA foreign_keys=ON;\n"
                    "BEGIN;\n"
                    f"{sql_script}\n"
                    "INSERT INTO schema_migrations (version, name) "
                    f"VALUES ('{escaped_version}', '{escaped_name}');\n"
                    "COMMIT;\n"
                )
                try:
                    conn.executescript(transactional_script)
                except Exception:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK;")
                    raise
                applied_now.append(sql_file.name)
        finally:
            conn.close()
        return applied_now

    def get_journal_mode(self) -> str:
        conn = self._connect()
        try:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else ""
        finally:
            conn.close()

    def list_tables(self) -> set[str]:
        conn = self._connect()
        try:
            rows = conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view');").fetchall()
            return {str(r["name"]) for r in rows}
        finally:
            conn.close()

    def list_applied_migrations(self) -> list[str]:
        conn = self._connect()
        try:
            rows = conn.execute("SELECT name FROM schema_migrations ORDER BY version ASC;").fetchall()
            return [str(r["name"]) for r in rows]
        finally:
            conn.close()

    def set_setting(self, key: str, value: Any) -> None:
        if _FORBIDDEN_SETTING_KEY_PATTERN.search(key):
            raise SecretStorageError(
                f"Refusing to store potential credential key {key!r} in SQLite settings."
            )
        encoded = json.dumps(value, ensure_ascii=False)
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO settings (key, value_json, updated_at)
                VALUES (?, ?, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at;
                """,
                (key, encoded),
            )

    def get_setting(self, key: str, default: Any = None) -> Any:
        with self.connection() as conn:
            row = conn.execute("SELECT value_json FROM settings WHERE key = ?;", (key,)).fetchone()
            return default if row is None else json.loads(row["value_json"])
