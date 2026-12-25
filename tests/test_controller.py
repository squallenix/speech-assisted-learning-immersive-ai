"""Tests for StudyController: streaming persistence, cancellation, error recovery, sessions."""

from __future__ import annotations

from pathlib import Path

import pytest

from config import AppConfig
from core.controller import StudyController
from core.events import LLMEvent, LLMEventType
from core.schemas import MessageStatus, TurnState
from providers.base import ProviderUnavailableError
from providers.fake import FakeLLMProvider, FakeScriptedResponse
from storage.sqlite import SQLiteStorage


def _make_controller(
    tmp_path: Path,
    provider: FakeLLMProvider,
) -> StudyController:
    cfg = AppConfig(
        _env_file=None,
        study_materials_dir=tmp_path / "materials",
        study_data_dir=tmp_path / "data",
        cache_dir=tmp_path / ".cache",
        models_dir=tmp_path / "models",
    )
    storage = SQLiteStorage(cfg.db_path)
    return StudyController(config=cfg, storage=storage, local_provider=provider)


async def test_controller_streams_and_persists_completed_turn(tmp_path: Path) -> None:
    provider = FakeLLMProvider(
        model_id="qwen3.5-4b-test",
        scripted_responses=[
            FakeScriptedResponse(
                chunks=["Partially ", "correct: ", "check the thread_id."],
                reasoning_chunks=["internal verification"],
            )
        ],
    )
    controller = _make_controller(tmp_path, provider)

    received_text: list[str] = []
    states: list[TurnState] = []

    def _on_event(evt: LLMEvent) -> None:
        if evt.type == LLMEventType.TEXT_DELTA and evt.text:
            received_text.append(evt.text)

    metrics = await controller.stream_user_turn(
        "Checkpointing requires a vector DB, right?",
        on_event=_on_event,
        on_state=states.append,
    )

    assert metrics.status == MessageStatus.COMPLETED
    assert "".join(received_text) == "Partially correct: check the thread_id."
    assert metrics.assistant_text == "Partially correct: check the thread_id."
    assert metrics.reasoning_chars == len("internal verification")
    assert metrics.ttft_ms is not None
    assert states[0] == TurnState.GENERATING
    assert states[-1] == TurnState.IDLE

    msgs = controller.get_session_messages(metrics.session_id)
    assert len(msgs) == 2
    assert msgs[0]["role"] == "user"
    assert msgs[1]["role"] == "assistant"
    assert msgs[1]["status"] == "completed"
    assert msgs[1]["content"] == "Partially correct: check the thread_id."


async def test_controller_cancel_marks_partial_and_next_turn_succeeds(tmp_path: Path) -> None:
    provider = FakeLLMProvider(
        scripted_responses=[
            FakeScriptedResponse(
                chunks=["Part 1 ", "Part 2 ", "Part 3 ", "Part 4"],
                delay_per_chunk_seconds=0.01,
            ),
            FakeScriptedResponse(chunks=["Clean ", "second ", "turn."]),
        ]
    )
    controller = _make_controller(tmp_path, provider)

    def _cancel_after_first(evt: LLMEvent) -> None:
        if evt.type == LLMEventType.TEXT_DELTA:
            controller.cancel_active_turn("user_interrupt")

    first = await controller.stream_user_turn("First question", on_event=_cancel_after_first)
    assert first.status == MessageStatus.CANCELLED
    assert first.assistant_text == "Part 1 "
    assert controller.state_machine.state == TurnState.IDLE

    # Verify cancelled assistant message is persisted as cancelled (not completed).
    msgs = controller.get_session_messages(first.session_id)
    assert msgs[-1]["status"] == "cancelled"

    # Second turn must succeed cleanly and exclude the cancelled turn from completed prompt history.
    second = await controller.stream_user_turn("Second question", session_id=first.session_id)
    assert second.status == MessageStatus.COMPLETED
    assert second.assistant_text == "Clean second turn."

    second_req_contents = [m.content for m in provider.recorded_requests[1].messages]
    assert "Part 1 " not in second_req_contents


async def test_controller_handles_unavailable_local_provider_without_crashing(tmp_path: Path) -> None:
    provider = FakeLLMProvider(
        scripted_responses=[
            FakeScriptedResponse(error=ProviderUnavailableError("LM Studio offline"))
        ]
    )
    controller = _make_controller(tmp_path, provider)

    errors: list[str] = []
    metrics = await controller.stream_user_turn(
        "Explain RRF fusion",
        on_event=lambda e: errors.append(e.error or "") if e.type == LLMEventType.ERROR else None,
    )

    assert metrics.status == MessageStatus.ERROR
    assert "LM Studio offline" in (metrics.error or "")
    assert len(errors) == 1
    assert controller.state_machine.state == TurnState.IDLE


async def test_controller_session_crud_and_empty_input_guard(tmp_path: Path) -> None:
    provider = FakeLLMProvider()
    controller = _make_controller(tmp_path, provider)

    with pytest.raises(ValueError, match="empty"):
        await controller.stream_user_turn("   ")
    assert len(provider.recorded_requests) == 0

    s1 = controller.create_session("RAG Notes")
    s2 = controller.create_session("LangGraph Review")
    sessions = controller.list_sessions()
    assert {s["id"] for s in sessions} == {s1, s2}

    controller.delete_session(s1)
    remaining = controller.list_sessions()
    assert [s["id"] for s in remaining] == [s2]
