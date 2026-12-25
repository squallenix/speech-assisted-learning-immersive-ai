"""Tests for incremental speakable sentence/clause buffering and speech sanitization."""

from __future__ import annotations

from services.speech_buffer import SpeakableClauseBuffer, sanitize_for_speech


def test_sanitize_strips_urls_markdown_and_citations() -> None:
    raw = "**Checkpointing** saves graph state [S1, S2]. See [docs](https://example.com/a/b) or https://foo.bar/baz and `thread_id`."
    cleaned = sanitize_for_speech(raw)
    assert "https://" not in cleaned
    assert "[S1" not in cleaned
    assert "**" not in cleaned
    assert "`" not in cleaned
    assert "Checkpointing saves graph state." in cleaned
    assert "See docs" in cleaned
    assert "thread_id" in cleaned


def test_clause_buffer_respects_abbreviations_and_decimals() -> None:
    buf = SpeakableClauseBuffer(min_clause_chars=18)
    emitted = buf.push("Use e.g. SQLite v3.14 vs. Redis, i.e. lightweight storage. ")
    emitted.extend(buf.flush())

    assert len(emitted) == 1
    assert emitted[0] == "Use e.g. SQLite v3.14 vs. Redis, i.e. lightweight storage."


def test_clause_buffer_strips_split_code_fences_and_speaks_prose() -> None:
    buf = SpeakableClauseBuffer(min_clause_chars=12)
    chunks = [
        "Here is an example. ``",
        "`python\n",
        "def checkpoint():\n",
        "    return 42\n",
        "``",
        "` That persists state cleanly.",
    ]
    emitted: list[str] = []
    for chunk in chunks:
        emitted.extend(buf.push(chunk))
    emitted.extend(buf.flush())

    joined = " ".join(emitted)
    assert "Here is an example." in joined
    assert "That persists state cleanly." in joined
    assert "def checkpoint" not in joined
    assert "return 42" not in joined


def test_clause_buffer_emits_first_complete_sentence_before_stream_ends() -> None:
    buf = SpeakableClauseBuffer(min_clause_chars=18)
    first = buf.push("Partially correct: checkpointing saves graph execution state. ")
    assert first == ["Partially correct: checkpointing saves graph execution state."]

    mid = buf.push("A vector DB is ")
    assert mid == []

    tail = buf.push("not required here.")
    assert tail == []
    assert buf.flush() == ["A vector DB is not required here."]
