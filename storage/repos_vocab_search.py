"""SQLite repository mixin for personal vocabulary, pronunciations, search cache, and provider health."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import AbstractContextManager
from datetime import datetime, timezone
from typing import Any


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class VocabSearchStorageMixin:
    """CRUD helpers for confirmed entities, aliases, pronunciation overrides, and search telemetry."""

    connection: Any  # Provided by SQLiteStorage

    def _conn(self) -> AbstractContextManager[sqlite3.Connection]:
        return self.connection()

    # --- Entities & aliases ---

    def upsert_entity(
        self,
        canonical_name: str,
        *,
        entity_type: str = "term",
        language: str = "en",
        notes: str = "",
        aliases: list[str] | None = None,
    ) -> int:
        name = canonical_name.strip()
        if not name:
            raise ValueError("canonical_name must not be empty.")
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO entities (canonical_name, entity_type, language, notes, updated_at)
                VALUES (?, ?, ?, ?, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
                ON CONFLICT(canonical_name COLLATE NOCASE) DO UPDATE SET
                    entity_type = excluded.entity_type,
                    language = excluded.language,
                    notes = CASE WHEN excluded.notes != '' THEN excluded.notes ELSE entities.notes END,
                    updated_at = excluded.updated_at;
                """,
                (name, entity_type.strip() or "term", language.strip() or "en", notes.strip()),
            )
            row = conn.execute(
                "SELECT id FROM entities WHERE canonical_name = ? COLLATE NOCASE;",
                (name,),
            ).fetchone()
            entity_id = int(row["id"])
            if aliases:
                for raw_alias in aliases:
                    alias = raw_alias.strip()
                    if alias and alias.lower() != name.lower():
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO entity_aliases (entity_id, alias, source)
                            VALUES (?, ?, 'user');
                            """,
                            (entity_id, alias),
                        )
            return entity_id

    def list_entities(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT id, canonical_name, entity_type, language, notes, created_at, updated_at
                FROM entities
                ORDER BY canonical_name COLLATE NOCASE ASC;
                """
            ).fetchall()
            alias_rows = conn.execute(
                "SELECT entity_id, alias, source FROM entity_aliases ORDER BY id ASC;"
            ).fetchall()
        aliases_by_id: dict[int, list[str]] = {}
        for a_row in alias_rows:
            eid = int(a_row["entity_id"])
            aliases_by_id.setdefault(eid, []).append(str(a_row["alias"]))
        result: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["aliases"] = aliases_by_id.get(int(row["id"]), [])
            result.append(item)
        return result

    def delete_entity(self, entity_id: int) -> bool:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM entities WHERE id = ?;", (entity_id,))
            return cur.rowcount > 0

    # --- Pronunciations ---

    def upsert_pronunciation(
        self,
        display_text: str,
        spoken_override: str,
        *,
        entity_id: int | None = None,
        backend: str = "all",
        active: bool = True,
    ) -> int:
        display = display_text.strip()
        spoken = spoken_override.strip()
        if not display or not spoken:
            raise ValueError("display_text and spoken_override must not be empty.")
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO pronunciations (entity_id, display_text, spoken_override, backend, active, updated_at)
                VALUES (?, ?, ?, ?, ?, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
                ON CONFLICT(display_text COLLATE NOCASE) DO UPDATE SET
                    entity_id = COALESCE(excluded.entity_id, pronunciations.entity_id),
                    spoken_override = excluded.spoken_override,
                    backend = excluded.backend,
                    active = excluded.active,
                    updated_at = excluded.updated_at;
                """,
                (entity_id, display, spoken, backend.strip() or "all", 1 if active else 0),
            )
            row = conn.execute(
                "SELECT id FROM pronunciations WHERE display_text = ? COLLATE NOCASE;",
                (display,),
            ).fetchone()
            return int(row["id"])

    def list_pronunciations(self, *, active_only: bool = False) -> list[dict[str, Any]]:
        query = (
            "SELECT id, entity_id, display_text, spoken_override, backend, active, updated_at "
            "FROM pronunciations"
        )
        if active_only:
            query += " WHERE active = 1"
        query += " ORDER BY display_text COLLATE NOCASE ASC;"
        with self._conn() as conn:
            rows = conn.execute(query).fetchall()
        return [dict(row) for row in rows]

    def delete_pronunciation(self, pronunciation_id: int) -> bool:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM pronunciations WHERE id = ?;", (pronunciation_id,))
            return cur.rowcount > 0

    # --- Search cache ---

    def get_search_cache(self, cache_key: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                """
                SELECT cache_key, query, category, provider, results_json, fetched_at, expires_at
                FROM search_cache
                WHERE cache_key = ?;
                """,
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        item = dict(row)
        try:
            item["results"] = json.loads(item["results_json"])
        except Exception:
            item["results"] = []
        return item

    def set_search_cache(
        self,
        *,
        cache_key: str,
        query: str,
        category: str,
        provider: str,
        results: list[dict[str, Any]],
        fetched_at: str,
        expires_at: str,
    ) -> None:
        if not results:
            return
        encoded = json.dumps(results, ensure_ascii=False)
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO search_cache (cache_key, query, category, provider, results_json, fetched_at, expires_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    query = excluded.query,
                    category = excluded.category,
                    provider = excluded.provider,
                    results_json = excluded.results_json,
                    fetched_at = excluded.fetched_at,
                    expires_at = excluded.expires_at;
                """,
                (cache_key, query, category, provider, encoded, fetched_at, expires_at),
            )

    def purge_expired_search_cache(self, now_iso: str | None = None) -> int:
        cutoff = now_iso or _utc_now_iso()
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM search_cache WHERE expires_at <= ?;", (cutoff,))
            return int(cur.rowcount)

    # --- Provider health ---

    def get_provider_health(self, provider: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                """
                SELECT provider, consecutive_failures, last_error, cooldown_until, last_success_at, updated_at
                FROM provider_health
                WHERE provider = ?;
                """,
                (provider,),
            ).fetchone()
        return dict(row) if row is not None else None

    def upsert_provider_health(
        self,
        provider: str,
        *,
        consecutive_failures: int,
        last_error: str | None = None,
        cooldown_until: str | None = None,
        last_success_at: str | None = None,
    ) -> None:
        now_iso = _utc_now_iso()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO provider_health (
                    provider, consecutive_failures, last_error, cooldown_until, last_success_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(provider) DO UPDATE SET
                    consecutive_failures = excluded.consecutive_failures,
                    last_error = excluded.last_error,
                    cooldown_until = excluded.cooldown_until,
                    last_success_at = COALESCE(excluded.last_success_at, provider_health.last_success_at),
                    updated_at = excluded.updated_at;
                """,
                (provider, int(consecutive_failures), last_error, cooldown_until, last_success_at, now_iso),
            )

    def list_provider_health(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT provider, consecutive_failures, last_error, cooldown_until, last_success_at, updated_at
                FROM provider_health
                ORDER BY provider ASC;
                """
            ).fetchall()
        return [dict(row) for row in rows]
