"""Tests for SQLite WAL storage, migrations, FTS5 sync, and secret guards."""

from __future__ import annotations

from pathlib import Path

import pytest

from storage.sqlite import SQLiteStorage, SecretStorageError, escape_fts5_query

EXPECTED_TABLES = {
    "schema_migrations",
    "topics",
    "documents",
    "chunks",
    "chunks_fts",
    "sessions",
    "messages",
    "sources",
    "message_sources",
    "assessments",
    "misconceptions",
    "notes",
    "prepared_topics",
    "provider_usage",
    "settings",
}


def test_sqlite_migrations_enable_wal_and_create_all_tables(tmp_path: Path) -> None:
    db_path = tmp_path / "study.sqlite3"
    storage = SQLiteStorage(db_path)

    first_run = storage.initialize()
    second_run = storage.initialize()

    assert first_run == ["0001_initial.sql", "0002_voice_and_search.sql"]
    assert second_run == []
    assert storage.get_journal_mode() == "wal"
    assert EXPECTED_TABLES.issubset(storage.list_tables())
    assert {"entities", "entity_aliases", "pronunciations", "search_cache", "provider_health"}.issubset(
        storage.list_tables()
    )


def test_settings_reject_secret_keys(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "study.sqlite3")
    storage.initialize()

    storage.set_setting("ui.theme", "system")
    assert storage.get_setting("ui.theme") == "system"

    for bad_key in ("cloud_api_key", "LOCAL_API_KEY", "nvidia_secret", "user_password", "access_token"):
        with pytest.raises(SecretStorageError):
            storage.set_setting(bad_key, "never-store-this")


def test_fts5_sync_and_cascade_delete(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "study.sqlite3")
    storage.initialize()

    topic_id = storage.create_topic(name="langgraph", folder_path="study_materials/langgraph", local_only=True)
    with storage.connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO documents (topic_id, title, file_path, content_hash)
            VALUES (?, ?, ?, ?);
            """,
            (topic_id, "Checkpointing", "study_materials/langgraph/checkpointing.md", "abc123"),
        )
        doc_id = int(cur.lastrowid)
        conn.execute(
            """
            INSERT INTO chunks (document_id, topic_id, chunk_uid, chunk_index, heading, text, token_count)
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (
                doc_id,
                topic_id,
                "doc1-chunk0",
                0,
                "Checkpointing",
                "Checkpointing persists graph execution state using a thread_id without requiring a vector DB.",
                20,
            ),
        )

    hits = storage.search_chunks_fts("thread_id AND vector/DB?", topic_id=topic_id)
    assert len(hits) == 1
    assert hits[0]["chunk_uid"] == "doc1-chunk0"

    # Deleting the topic must cascade to documents, chunks, and FTS5 rows via triggers.
    storage.delete_topic(topic_id)
    assert storage.search_chunks_fts("thread_id") == []


def test_messages_track_cancelled_and_partial_separately(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "study.sqlite3")
    storage.initialize()

    session_id = storage.create_session(title="RAG review")
    storage.add_message(session_id=session_id, turn_id="t1", role="user", content="What is BM25?")
    storage.add_message(
        session_id=session_id,
        turn_id="t1",
        role="assistant",
        content="BM25 is a lexical ranking...",
        status="cancelled",
        model_id="fake-4b",
        prompt_version="tutor-v1.0.0",
        provider_kind="local",
    )
    storage.add_message(
        session_id=session_id,
        turn_id="t2",
        role="assistant",
        content="BM25 ranks documents by term frequency and inverse document frequency.",
        status="completed",
        model_id="fake-4b",
        prompt_version="tutor-v1.0.0",
        provider_kind="local",
    )

    all_msgs = storage.list_messages(session_id, include_incomplete=True)
    completed_msgs = storage.list_messages(session_id, include_incomplete=False)
    assert len(all_msgs) == 3
    assert len(completed_msgs) == 2
    assert all(m["status"] == "completed" for m in completed_msgs)


def test_escape_fts5_query_handles_punctuation_and_operators() -> None:
    escaped = escape_fts5_query('C++ async/await NOT "quoted" (foo.bar)')
    assert '"C++"' in escaped
    assert '"async"' in escaped
    assert '"await"' in escaped
    assert '"NOT"' in escaped
    assert '"foo.bar"' in escaped
