"""Tests for Markdown exports, safe paths, secret redaction, misconceptions, and Exam mode."""

from __future__ import annotations

from pathlib import Path

import pytest

from config import AppConfig
from core.controller import StudyController
from core.schemas import ClaimVerdict, EvidencePassage, StudyMode
from providers.fake import FakeLLMProvider, FakeScriptedResponse
from services.memory import StudyMemoryService
from services.notes import (
    NoteExistsError,
    NoteExportService,
    NotePathError,
    resolve_safe_path,
    sanitize_note_filename,
)
from storage.sqlite import SQLiteStorage


def _make_cfg(tmp_path: Path) -> AppConfig:
    cfg = AppConfig(
        _env_file=None,
        study_materials_dir=tmp_path / "study_materials",
        study_data_dir=tmp_path / "study_data",
        cache_dir=tmp_path / ".cache",
        models_dir=tmp_path / "models",
        cloud_api_key="nvapi-secret-must-be-redacted-999",
    )
    cfg.ensure_data_dirs()
    return cfg


def test_note_filename_sanitization_and_traversal_blocking(tmp_path: Path) -> None:
    assert sanitize_note_filename("CON") == "study_note.md"
    assert sanitize_note_filename("RAG: BM25 / RRF?") == "RAG_BM25_RRF.md"
    assert sanitize_note_filename("My Study Note.md") == "My_Study_Note.md"

    notes_root = tmp_path / "notes"
    for bad in ("../evil.md", "..\\evil.md", "sub/evil.md", str(tmp_path / "abs.md")):
        with pytest.raises(NotePathError):
            resolve_safe_path(notes_root, bad)


def test_markdown_export_real_sources_redaction_overwrite_and_promote(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    topic_dir = cfg.study_materials_dir / "langgraph"
    topic_dir.mkdir(parents=True)
    storage = SQLiteStorage(cfg.db_path)
    storage.initialize()

    topic_id = storage.create_topic(name="langgraph", folder_path=str(topic_dir))
    session_id = storage.create_session(title="Checkpointing Review", topic_id=topic_id)
    storage.add_message(
        session_id=session_id,
        turn_id="t1",
        role="user",
        content="Checkpointing uses a vector DB and key nvapi-secret-must-be-redacted-999?",
    )
    msg_id = storage.add_message(
        session_id=session_id,
        turn_id="t1",
        role="assistant",
        content="Partially correct [S1]. Why does a thread ID matter when resuming?",
    )
    storage.save_message_sources(
        message_id=msg_id,
        topic_id=topic_id,
        passages=[
            EvidencePassage(
                source_id="S1",
                title="Checkpointing Docs",
                path_or_url="study_materials/langgraph/checkpointing.md",
                excerpt="Saves graph execution state.",
                section_or_page="Overview",
            )
        ],
    )

    memory = StudyMemoryService(storage)
    # Verified only because S1 is in allowed_evidence_ids.
    mc_verified = memory.record_misconception(
        topic_id=topic_id,
        session_id=session_id,
        source_message_id=msg_id,
        claim="Checkpointing requires a vector DB",
        correction="Checkpointing persists graph state; a vector DB is not required.",
        evidence_ids=["S1", "S99"],
        allowed_evidence_ids={"S1"},
    )
    # Unverified because S77 is NOT in allowed_evidence_ids.
    mc_unverified = memory.record_misconception(
        topic_id=topic_id,
        session_id=session_id,
        source_message_id=msg_id,
        claim="Checkpoints expire in 5 minutes",
        correction="Unconfirmed claim.",
        evidence_ids=["S77"],
        allowed_evidence_ids={"S1"},
    )
    memory.record_assessment(
        session_id=session_id,
        message_id=msg_id,
        claim="Checkpointing persists information",
        verdict=ClaimVerdict.CORRECT,
        evidence_ids=["S1"],
        allowed_evidence_ids={"S1"},
    )

    rows = {int(r["id"]): r for r in memory.list_misconceptions(topic_id=topic_id)}
    assert rows[mc_verified]["verified"] == 1
    assert rows[mc_unverified]["verified"] == 0
    assert "S99" not in rows[mc_verified]["evidence_ids_json"]

    exporter = NoteExportService(config=cfg, storage=storage)
    note_id, dest = exporter.export_session_note(
        session_id,
        filename="checkpointing_notes.md",
        overwrite=False,
        secrets_to_redact=["nvapi-secret-must-be-redacted-999"],
    )
    assert dest.is_file()
    content = dest.read_text(encoding="utf-8")
    assert "nvapi-secret-must-be-redacted-999" not in content
    assert "[REDACTED]" in content
    assert "[S1]" in content
    assert "Checkpointing Docs" in content
    assert "[Verified]" in content
    assert "[Unverified]" in content
    assert "Why does a thread ID matter when resuming?" in content

    # Overwrite blocked without explicit overwrite=True.
    with pytest.raises(NoteExistsError):
        exporter.export_session_note(session_id, filename="checkpointing_notes.md", overwrite=False)

    # Explicit overwrite succeeds.
    exporter.export_session_note(session_id, filename="checkpointing_notes.md", overwrite=True)

    # Explicit promotion copies into topic folder with provenance header.
    promoted_path = exporter.promote_note_to_topic(note_id, topic_id)
    assert promoted_path.is_file()
    assert promoted_path.parent.resolve() == topic_dir.resolve()
    assert "promoted_from_note_id" in promoted_path.read_text(encoding="utf-8")
    assert storage.get_note(note_id)["promoted_to_sources"] == 1


async def test_exam_mode_delays_answer_then_evaluates_attempt(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    storage = SQLiteStorage(cfg.db_path)
    provider = FakeLLMProvider(
        scripted_responses=[
            FakeScriptedResponse(chunks=["Question: What does a thread_id identify during checkpoint resume?"]),
            FakeScriptedResponse(chunks=["Partially correct: it scopes persisted graph execution state."]),
        ]
    )
    controller = StudyController(config=cfg, storage=storage, local_provider=provider)
    controller.set_study_mode(StudyMode.EXAM)

    # Turn 1: ASK phase
    m1 = await controller.stream_user_turn("Quiz me on checkpointing.")
    assert controller.exam_awaiting_attempt is True
    assert "Exam phase: ASK" in provider.recorded_requests[0].messages[-1].content
    assert "Question:" in m1.assistant_text

    # Turn 2: EVALUATE phase
    await controller.stream_user_turn("It identifies a user's vector database collection.")
    assert controller.exam_awaiting_attempt is False
    assert "Exam phase: EVALUATE" in provider.recorded_requests[1].messages[-1].content
