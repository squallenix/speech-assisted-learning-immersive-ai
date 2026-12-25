"""Topic, document, chunk, FTS5, prepared-topic, and source repository mixin."""

from __future__ import annotations

import re
from typing import Any


def escape_fts5_query(raw_query: str) -> str:
    """Convert arbitrary technical user text into a safe SQLite FTS5 MATCH query.

    Wraps tokens in double quotes so punctuation like ``C++``, ``async/await``,
    or boolean keywords (``AND``, ``OR``, ``NOT``) never trigger FTS5 syntax errors.
    """
    tokens = re.findall(r"[A-Za-z0-9_+#.-]+", raw_query)
    cleaned: list[str] = []
    for token in tokens:
        stripped = token.strip(".-")
        if not stripped:
            continue
        cleaned.append(f'"{stripped.replace(chr(34), chr(34) * 2)}"')
    return " OR ".join(cleaned)


class KnowledgeStorageMixin:
    """SQLite CRUD mixin for topics, documents, chunks, citations, and web sources."""

    # --- Topics ---

    def create_topic(
        self: Any,
        *,
        name: str,
        folder_path: str,
        local_only: bool = False,
        description: str = "",
    ) -> int:
        with self.connection() as conn:
            cur = conn.execute(
                "INSERT INTO topics (name, folder_path, local_only, description) VALUES (?, ?, ?, ?);",
                (name, folder_path, 1 if local_only else 0, description),
            )
            return int(cur.lastrowid)

    def upsert_topic(
        self: Any,
        *,
        name: str,
        folder_path: str,
        local_only: bool | None = None,
        description: str = "",
    ) -> int:
        with self.connection() as conn:
            existing = conn.execute("SELECT id, local_only FROM topics WHERE name = ?;", (name,)).fetchone()
            if existing is not None:
                eff_local_only = existing["local_only"] if local_only is None else (1 if local_only else 0)
                conn.execute(
                    """
                    UPDATE topics
                    SET folder_path = ?, local_only = ?, description = ?,
                        updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                    WHERE id = ?;
                    """,
                    (folder_path, eff_local_only, description, int(existing["id"])),
                )
                return int(existing["id"])
            cur = conn.execute(
                "INSERT INTO topics (name, folder_path, local_only, description) VALUES (?, ?, ?, ?);",
                (name, folder_path, 1 if local_only else 0, description),
            )
            return int(cur.lastrowid)

    def list_topics(self: Any) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT t.*,
                       COUNT(DISTINCT d.id) AS document_count,
                       COUNT(DISTINCT c.id) AS chunk_count
                FROM topics t
                LEFT JOIN documents d ON d.topic_id = t.id
                LEFT JOIN chunks c ON c.topic_id = t.id
                GROUP BY t.id
                ORDER BY t.name COLLATE NOCASE ASC;
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def get_topic(self: Any, topic_id: int) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM topics WHERE id = ?;", (topic_id,)).fetchone()
            return dict(row) if row is not None else None

    def get_topic_by_name(self: Any, name: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM topics WHERE name = ?;", (name,)).fetchone()
            return dict(row) if row is not None else None

    def set_topic_local_only(self: Any, topic_id: int, local_only: bool) -> None:
        with self.connection() as conn:
            conn.execute(
                "UPDATE topics SET local_only = ?, updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') WHERE id = ?;",
                (1 if local_only else 0, topic_id),
            )

    def delete_topic(self: Any, topic_id: int) -> None:
        with self.connection() as conn:
            conn.execute("DELETE FROM topics WHERE id = ?;", (topic_id,))

    # --- Documents & chunks ---

    def list_documents(self: Any, topic_id: int) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE topic_id = ? ORDER BY file_path ASC;", (topic_id,)
            ).fetchall()
            return [dict(r) for r in rows]

    def get_document_by_path(self: Any, file_path: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM documents WHERE file_path = ?;", (file_path,)).fetchone()
            return dict(row) if row is not None else None

    def upsert_document(
        self: Any,
        *,
        topic_id: int,
        title: str,
        file_path: str,
        content_hash: str,
        parser_version: str = "v1",
        embedding_model: str = "",
        page_count: int | None = None,
        status: str = "indexed",
        error_message: str | None = None,
        generation_id: int = 1,
    ) -> int:
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    topic_id, title, file_path, content_hash, parser_version,
                    embedding_model, page_count, status, error_message, generation_id
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(file_path) DO UPDATE SET
                    topic_id = excluded.topic_id,
                    title = excluded.title,
                    content_hash = excluded.content_hash,
                    parser_version = excluded.parser_version,
                    embedding_model = excluded.embedding_model,
                    page_count = excluded.page_count,
                    status = excluded.status,
                    error_message = excluded.error_message,
                    generation_id = excluded.generation_id,
                    updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now');
                """,
                (
                    topic_id, title, file_path, content_hash, parser_version,
                    embedding_model, page_count, status, error_message, generation_id,
                ),
            )
            row = conn.execute("SELECT id FROM documents WHERE file_path = ?;", (file_path,)).fetchone()
            return int(row["id"])

    def delete_document(self: Any, document_id: int) -> list[str]:
        with self.connection() as conn:
            old_uids = [
                str(r["chunk_uid"])
                for r in conn.execute("SELECT chunk_uid FROM chunks WHERE document_id = ?;", (document_id,)).fetchall()
            ]
            conn.execute("DELETE FROM documents WHERE id = ?;", (document_id,))
            return old_uids

    def replace_document_chunks(
        self: Any,
        *,
        document_id: int,
        topic_id: int,
        generation_id: int,
        chunks: list[dict[str, Any]],
    ) -> list[str]:
        """Atomically replace all chunks for a document and return removed chunk UIDs."""
        with self.connection() as conn:
            old_uids = [
                str(r["chunk_uid"])
                for r in conn.execute("SELECT chunk_uid FROM chunks WHERE document_id = ?;", (document_id,)).fetchall()
            ]
            conn.execute("DELETE FROM chunks WHERE document_id = ?;", (document_id,))
            for ch in chunks:
                conn.execute(
                    """
                    INSERT INTO chunks (
                        document_id, topic_id, chunk_uid, chunk_index,
                        heading, page_number, text, token_count, generation_id
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        document_id, topic_id, ch["chunk_uid"], int(ch["chunk_index"]),
                        str(ch.get("heading", "")), ch.get("page_number"),
                        str(ch["text"]), int(ch.get("token_count", 0)), generation_id,
                    ),
                )
            return old_uids

    def get_chunks_by_uids(self: Any, chunk_uids: list[str]) -> list[dict[str, Any]]:
        if not chunk_uids:
            return []
        placeholders = ",".join("?" for _ in chunk_uids)
        sql = f"""
            SELECT c.id, c.document_id, c.topic_id, c.chunk_uid, c.chunk_index,
                   c.heading, c.page_number, c.text, c.token_count,
                   d.title AS document_title, d.file_path, d.updated_at AS document_updated_at,
                   t.local_only AS topic_local_only
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            JOIN topics t ON t.id = c.topic_id
            WHERE c.chunk_uid IN ({placeholders});
        """
        with self.connection() as conn:
            return [dict(r) for r in conn.execute(sql, chunk_uids).fetchall()]

    def get_adjacent_chunks(self: Any, document_id: int, chunk_index: int, *, window: int = 1) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT c.id, c.document_id, c.topic_id, c.chunk_uid, c.chunk_index,
                       c.heading, c.page_number, c.text, c.token_count,
                       d.title AS document_title, d.file_path, d.updated_at AS document_updated_at,
                       t.local_only AS topic_local_only
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                JOIN topics t ON t.id = c.topic_id
                WHERE c.document_id = ? AND c.chunk_index BETWEEN ? AND ?
                ORDER BY c.chunk_index ASC;
                """,
                (document_id, max(0, chunk_index - window), chunk_index + window),
            ).fetchall()
            return [dict(r) for r in rows]

    def list_topic_chunks(self: Any, topic_id: int, *, limit: int = 200) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT c.id, c.document_id, c.topic_id, c.chunk_uid, c.chunk_index,
                       c.heading, c.page_number, c.text, c.token_count,
                       d.title AS document_title, d.file_path, d.updated_at AS document_updated_at,
                       t.local_only AS topic_local_only
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                JOIN topics t ON t.id = c.topic_id
                WHERE c.topic_id = ?
                ORDER BY d.file_path ASC, c.chunk_index ASC
                LIMIT ?;
                """,
                (topic_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_topic_token_total(self: Any, topic_id: int) -> int:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(token_count), 0) AS total FROM chunks WHERE topic_id = ?;", (topic_id,)
            ).fetchone()
            return int(row["total"]) if row is not None else 0

    def search_chunks_fts(self: Any, query: str, *, topic_id: int | None = None, limit: int = 10) -> list[dict[str, Any]]:
        """Run a safe FTS5 BM25 keyword search over indexed chunks."""
        fts_query = escape_fts5_query(query)
        if not fts_query:
            return []
        sql = """
            SELECT c.id, c.document_id, c.topic_id, c.chunk_uid, c.chunk_index,
                   c.heading, c.page_number, c.text, bm25(chunks_fts) AS rank
            FROM chunks_fts
            JOIN chunks c ON c.id = chunks_fts.rowid
            WHERE chunks_fts MATCH ?
        """
        params: list[Any] = [fts_query]
        if topic_id is not None:
            sql += " AND c.topic_id = ?"
            params.append(topic_id)
        sql += " ORDER BY rank ASC LIMIT ?;"
        params.append(limit)
        with self.connection() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    # --- Sources & message citations ---

    def save_message_sources(
        self: Any,
        *,
        message_id: int,
        topic_id: int | None,
        passages: list[Any],
        source_type: str = "local_doc",
    ) -> None:
        if not passages:
            return
        with self.connection() as conn:
            for passage in passages:
                cur = conn.execute(
                    """
                    INSERT INTO sources (
                        topic_id, source_type, title, path_or_url,
                        section_or_page, version_or_date, excerpt, local_only
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        passage.topic_id if passage.topic_id is not None else topic_id,
                        source_type, passage.title, passage.path_or_url,
                        passage.section_or_page, passage.version_or_date,
                        passage.excerpt, 1 if passage.local_only else 0,
                    ),
                )
                conn.execute(
                    "INSERT OR REPLACE INTO message_sources (message_id, source_id, citation_label) VALUES (?, ?, ?);",
                    (message_id, int(cur.lastrowid), passage.source_id),
                )

    def list_message_sources(self: Any, message_id: int) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT ms.citation_label, s.*
                FROM message_sources ms
                JOIN sources s ON s.id = ms.source_id
                WHERE ms.message_id = ?
                ORDER BY ms.citation_label ASC;
                """,
                (message_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    # --- Prepared topic cache & web sources ---

    def get_prepared_topic(self: Any, topic_id: int) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM prepared_topics WHERE topic_id = ?;", (topic_id,)).fetchone()
            return dict(row) if row is not None else None

    def upsert_prepared_topic(
        self: Any,
        *,
        topic_id: int,
        source_fingerprint: str,
        overview_markdown: str,
        glossary_json: str = "[]",
        practice_questions_json: str = "[]",
        model_id: str,
        prompt_version: str,
    ) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO prepared_topics (
                    topic_id, source_fingerprint, overview_markdown,
                    glossary_json, practice_questions_json, model_id, prompt_version
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(topic_id) DO UPDATE SET
                    source_fingerprint = excluded.source_fingerprint,
                    overview_markdown = excluded.overview_markdown,
                    glossary_json = excluded.glossary_json,
                    practice_questions_json = excluded.practice_questions_json,
                    model_id = excluded.model_id,
                    prompt_version = excluded.prompt_version,
                    updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now');
                """,
                (topic_id, source_fingerprint, overview_markdown, glossary_json, practice_questions_json, model_id, prompt_version),
            )

    def invalidate_prepared_topic(self: Any, topic_id: int) -> None:
        with self.connection() as conn:
            conn.execute("DELETE FROM prepared_topics WHERE topic_id = ?;", (topic_id,))

    def add_web_source(
        self: Any,
        *,
        topic_id: int | None,
        title: str,
        url: str,
        excerpt: str,
        version_or_date: str | None = None,
    ) -> int:
        with self.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO sources (
                    topic_id, source_type, title, path_or_url,
                    section_or_page, version_or_date, excerpt, local_only
                )
                VALUES (?, 'web', ?, ?, 'web', ?, ?, 0);
                """,
                (topic_id, title, url, version_or_date, excerpt),
            )
            return int(cur.lastrowid)

    def list_web_sources(self: Any, *, topic_id: int | None = None, limit: int = 100) -> list[dict[str, Any]]:
        sql = "SELECT * FROM sources WHERE source_type = 'web'"
        params: list[Any] = []
        if topic_id is not None:
            sql += " AND topic_id = ?"
            params.append(topic_id)
        sql += " ORDER BY id DESC LIMIT ?;"
        params.append(limit)
        with self.connection() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def delete_source(self: Any, source_id: int) -> None:
        with self.connection() as conn:
            conn.execute("DELETE FROM sources WHERE id = ?;", (source_id,))
