"""Sessions, messages, assessments, misconceptions, notes, and usage repository mixin."""

from __future__ import annotations

import json
import re
from typing import Any

_MSG_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "what", "when", "where",
        "which", "who", "whom", "whose", "why", "how", "are", "was", "were", "have",
        "has", "had", "did", "does", "done", "about", "into", "over", "after", "before",
        "earlier", "later", "then", "than", "you", "your", "our", "their", "they", "say",
        "said", "tell", "explain", "can", "could", "would", "should", "will", "just",
    }
)


class StudyStorageMixin:
    """SQLite CRUD mixin for study sessions, messages, misconceptions, notes, and telemetry."""

    # --- Assessments ---

    def add_assessment(
        self: Any,
        *,
        session_id: int,
        message_id: int,
        claim: str,
        verdict: str,
        correction: str = "",
        evidence_backed: bool = False,
    ) -> int:
        with self.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO assessments (session_id, message_id, claim, verdict, correction, evidence_backed)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (session_id, message_id, claim, verdict, correction, 1 if evidence_backed else 0),
            )
            return int(cur.lastrowid)

    def list_assessments(self: Any, session_id: int) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM assessments WHERE session_id = ? ORDER BY id ASC;", (session_id,)
            ).fetchall()
            return [dict(r) for r in rows]

    # --- Misconceptions ---

    def add_misconception(
        self: Any,
        *,
        topic_id: int | None,
        session_id: int | None,
        source_message_id: int | None,
        claim: str,
        correction: str,
        evidence_ids: list[str] | None = None,
        verified: bool = False,
        status: str = "open",
    ) -> int:
        encoded_ids = json.dumps(list(evidence_ids or []), ensure_ascii=False)
        with self.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO misconceptions (
                    topic_id, session_id, source_message_id, claim,
                    correction, evidence_ids_json, verified, status
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (topic_id, session_id, source_message_id, claim, correction, encoded_ids, 1 if verified else 0, status),
            )
            return int(cur.lastrowid)

    def list_misconceptions(
        self: Any,
        *,
        topic_id: int | None = None,
        session_id: int | None = None,
        status: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM misconceptions WHERE 1=1"
        params: list[Any] = []
        if topic_id is not None:
            sql += " AND topic_id = ?"
            params.append(topic_id)
        if session_id is not None:
            sql += " AND session_id = ?"
            params.append(session_id)
        if status is not None:
            sql += " AND status = ?"
            params.append(status)
        sql += " ORDER BY id DESC LIMIT ?;"
        params.append(limit)
        with self.connection() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def update_misconception(
        self: Any,
        misconception_id: int,
        *,
        claim: str | None = None,
        correction: str | None = None,
        status: str | None = None,
        verified: bool | None = None,
    ) -> None:
        sets: list[str] = ["updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')"]
        params: list[Any] = []
        if claim is not None:
            sets.append("claim = ?")
            params.append(claim)
        if correction is not None:
            sets.append("correction = ?")
            params.append(correction)
        if status is not None:
            sets.append("status = ?")
            params.append(status)
        if verified is not None:
            sets.append("verified = ?")
            params.append(1 if verified else 0)
        params.append(misconception_id)
        with self.connection() as conn:
            conn.execute(f"UPDATE misconceptions SET {', '.join(sets)} WHERE id = ?;", params)

    def delete_misconception(self: Any, misconception_id: int) -> None:
        with self.connection() as conn:
            conn.execute("DELETE FROM misconceptions WHERE id = ?;", (misconception_id,))

    # --- Notes ---

    def add_note(
        self: Any,
        *,
        topic_id: int | None,
        session_id: int | None,
        title: str,
        file_path: str,
        content_markdown: str,
        promoted_to_sources: bool = False,
    ) -> int:
        with self.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO notes (topic_id, session_id, title, file_path, content_markdown, promoted_to_sources)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (topic_id, session_id, title, file_path, content_markdown, 1 if promoted_to_sources else 0),
            )
            return int(cur.lastrowid)

    def list_notes(self: Any, *, topic_id: int | None = None, limit: int = 100) -> list[dict[str, Any]]:
        sql = "SELECT * FROM notes"
        params: list[Any] = []
        if topic_id is not None:
            sql += " WHERE topic_id = ?"
            params.append(topic_id)
        sql += " ORDER BY id DESC LIMIT ?;"
        params.append(limit)
        with self.connection() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def get_note(self: Any, note_id: int) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM notes WHERE id = ?;", (note_id,)).fetchone()
            return dict(row) if row is not None else None

    def mark_note_promoted(self: Any, note_id: int) -> None:
        with self.connection() as conn:
            conn.execute(
                "UPDATE notes SET promoted_to_sources = 1, updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') WHERE id = ?;",
                (note_id,),
            )

    def delete_note(self: Any, note_id: int) -> None:
        with self.connection() as conn:
            conn.execute("DELETE FROM notes WHERE id = ?;", (note_id,))

    # --- Sessions, messages & usage ---

    def list_session_sources(self: Any, session_id: int) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT ms.citation_label, s.source_type, s.title, s.path_or_url,
                                s.section_or_page, s.version_or_date, s.local_only
                FROM message_sources ms
                JOIN messages m ON m.id = ms.message_id
                JOIN sources s ON s.id = ms.source_id
                WHERE m.session_id = ?
                ORDER BY ms.citation_label ASC, s.title ASC;
                """,
                (session_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def create_session(
        self: Any,
        *,
        title: str,
        topic_id: int | None = None,
        study_mode: str = "discussion",
        inference_mode: str = "local",
    ) -> int:
        with self.connection() as conn:
            cur = conn.execute(
                "INSERT INTO sessions (topic_id, title, study_mode, inference_mode) VALUES (?, ?, ?, ?);",
                (topic_id, title, study_mode, inference_mode),
            )
            return int(cur.lastrowid)

    def get_session(self: Any, session_id: int) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE id = ?;", (session_id,)).fetchone()
            return dict(row) if row is not None else None

    def list_sessions(self: Any, *, limit: int = 100) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT s.*, COUNT(m.id) AS message_count
                FROM sessions s
                LEFT JOIN messages m ON m.session_id = s.id
                GROUP BY s.id
                ORDER BY s.updated_at DESC, s.id DESC
                LIMIT ?;
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def update_session_title(self: Any, session_id: int, title: str) -> None:
        with self.connection() as conn:
            conn.execute(
                "UPDATE sessions SET title = ?, updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') WHERE id = ?;",
                (title, session_id),
            )

    def touch_session(self: Any, session_id: int) -> None:
        with self.connection() as conn:
            conn.execute(
                "UPDATE sessions SET updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') WHERE id = ?;",
                (session_id,),
            )

    def delete_session(self: Any, session_id: int) -> None:
        with self.connection() as conn:
            conn.execute("DELETE FROM sessions WHERE id = ?;", (session_id,))

    def update_session_history_summary(self: Any, session_id: int, summary: str) -> None:
        """Persist compacted summary without deleting or mutating raw `messages` rows."""
        with self.connection() as conn:
            conn.execute(
                "UPDATE sessions SET history_summary = ?, updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') WHERE id = ?;",
                (summary, session_id),
            )

    def search_session_messages(
        self: Any,
        session_id: int,
        query: str,
        *,
        exclude_ids: set[int] | None = None,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        """Recover relevant older completed messages excluded from the recent verbatim window."""
        terms = {
            tok.lower()
            for tok in re.findall(r"[A-Za-z0-9_+#.-]+", query)
            if len(tok) >= 3 and tok.lower() not in _MSG_STOPWORDS
        }
        if not terms:
            return []
        excluded = set(exclude_ids or set())
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE session_id = ? AND status = 'completed' ORDER BY id ASC;",
                (session_id,),
            ).fetchall()

        scored: list[tuple[int, int, dict[str, Any]]] = []
        for row in rows:
            msg_id = int(row["id"])
            if msg_id in excluded:
                continue
            content_lower = str(row["content"]).lower()
            hits = sum(1 for t in terms if t in content_lower)
            if hits > 0:
                scored.append((hits, msg_id, dict(row)))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in scored[:limit]]

    def add_message(
        self: Any,
        *,
        session_id: int,
        turn_id: str,
        role: str,
        content: str,
        status: str = "completed",
        model_id: str | None = None,
        prompt_version: str | None = None,
        provider_kind: str | None = None,
        advisory_json: str | None = None,
    ) -> int:
        with self.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO messages (
                    session_id, turn_id, role, content, status,
                    model_id, prompt_version, provider_kind, advisory_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (session_id, turn_id, role, content, status, model_id, prompt_version, provider_kind, advisory_json),
            )
            return int(cur.lastrowid)

    def list_messages(self: Any, session_id: int, *, include_incomplete: bool = True) -> list[dict[str, Any]]:
        query = "SELECT * FROM messages WHERE session_id = ?"
        params: list[Any] = [session_id]
        if not include_incomplete:
            query += " AND status = 'completed'"
        query += " ORDER BY id ASC;"
        with self.connection() as conn:
            return [dict(r) for r in conn.execute(query, params).fetchall()]

    def record_provider_usage(
        self: Any,
        *,
        provider_kind: str,
        model_id: str,
        outcome: str,
        session_id: int | None = None,
        turn_id: str | None = None,
        latency_ms: float | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        total_tokens: int | None = None,
    ) -> int:
        with self.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO provider_usage (
                    session_id, turn_id, provider_kind, model_id,
                    latency_ms, prompt_tokens, completion_tokens, total_tokens, outcome
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (session_id, turn_id, provider_kind, model_id, latency_ms, prompt_tokens, completion_tokens, total_tokens, outcome),
            )
            return int(cur.lastrowid)
