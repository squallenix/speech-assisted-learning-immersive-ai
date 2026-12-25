"""Offline tests for migration 0002 vocabulary CRUD, dynamic hotwords, entity resolution, and TTS overrides."""

from __future__ import annotations

from pathlib import Path

from services.entity_resolution import resolve_transcript_entities
from services.pronunciation import apply_pronunciation_overrides
from services.vocabulary import VocabularyService
from storage.sqlite import SQLiteStorage


def _make_vocab(tmp_path: Path) -> tuple[SQLiteStorage, VocabularyService]:
    storage = SQLiteStorage(tmp_path / "vocab.sqlite3")
    applied = storage.initialize()
    assert "0002_voice_and_search.sql" in applied
    return storage, VocabularyService(storage)


def test_vocabulary_crud_and_pronunciation_map(tmp_path: Path) -> None:
    storage, vocab = _make_vocab(tmp_path)
    eid = vocab.add_or_update_entry(
        "SQLite",
        alias="sequel lite, sq lite",
        spoken_override="Ess-Que-Lite",
        entity_type="tech",
    )
    assert eid > 0

    entities = vocab.list_entities()
    assert len(entities) == 1
    assert entities[0]["canonical_name"] == "SQLite"
    assert "sequel lite" in entities[0]["aliases"]

    pron_map = vocab.get_active_pronunciation_map("kokoro")
    assert pron_map == {"SQLite": "Ess-Que-Lite"}

    assert vocab.delete_entity(eid) is True
    assert vocab.list_entities() == []
    # ON DELETE CASCADE removes linked pronunciation.
    assert storage.list_pronunciations() == []


def test_dynamic_hotwords_deduplicates_and_caps(tmp_path: Path) -> None:
    _storage, vocab = _make_vocab(tmp_path)
    vocab.add_or_update_entry("LangGraph")
    vocab.add_or_update_entry("Qwen3.5")
    vocab.add_or_update_entry("BM25")

    hotwords = vocab.build_dynamic_hotwords(
        manual_hotwords="LangGraph, RRF",
        active_topic_name="defect_detection_notes",
        max_terms=4,
    )
    parts = [p.strip() for p in hotwords.split(",")]
    assert parts[0] == "LangGraph"
    assert "RRF" in parts
    assert "defect detection notes" in parts
    assert len(parts) <= 4


def test_entity_resolution_preserves_raw_and_avoids_false_positives() -> None:
    entities = [
        {"canonical_name": "Test-Time Training", "aliases": ["TTL systems", "TTT"]},
        {"canonical_name": "LangGraph", "aliases": ["lang graph"]},
        {"canonical_name": "PySide6", "aliases": []},
    ]

    res = resolve_transcript_entities("Can you explain ttl systems and langgraph?", entities)
    assert res.raw_text == "Can you explain ttl systems and langgraph?"
    assert "Test-Time Training" in res.resolved_text
    assert "LangGraph" in res.resolved_text
    assert len(res.matches) >= 2

    # High-confidence single-word fuzzy match (same initial char, small edit distance).
    fuzzy_res = resolve_transcript_entities("I like LangGrap for workflows.", entities)
    assert fuzzy_res.resolved_text == "I like LangGraph for workflows."
    assert fuzzy_res.matches[0].method == "fuzzy"

    # Unrelated everyday words must NOT be rewritten.
    unrelated = resolve_transcript_entities("Please tell me about Python lists and loops.", entities)
    assert unrelated.resolved_text == "Please tell me about Python lists and loops."
    assert unrelated.matches == []


def test_pronunciation_override_is_spoken_only_and_word_bounded() -> None:
    overrides = {
        "SQLite": "Ess-Que-Lite",
        "API": "A-P-I",
    }
    text = "The SQLite API is fast, and capital letters stay intact."
    spoken = apply_pronunciation_overrides(text, overrides)
    assert spoken == "The Ess-Que-Lite A-P-I is fast, and capital letters stay intact."
    # Original string is unchanged.
    assert "SQLite API" in text
