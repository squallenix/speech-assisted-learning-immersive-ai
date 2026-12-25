"""Tests for typed schemas, advisory packet validation, events, and state machine."""

from __future__ import annotations

import json

import pytest

from core.events import (
    CancellationToken,
    InvalidStateTransitionError,
    LLMEvent,
    LLMEventType,
    TurnStateMachine,
)
from core.prompts import (
    CLOUD_ADVISOR_PROMPT_VERSION,
    TUTOR_PROMPT_VERSION,
    build_tutor_system_prompt,
)
from core.schemas import (
    AdvisoryValidationError,
    ChatMessage,
    ClaimVerdict,
    LLMRequest,
    MessageRole,
    StudyMode,
    TurnState,
    validate_advisory_packet,
)


def test_advisory_packet_validation_accepts_valid_packet() -> None:
    payload = {
        "status": "ok",
        "claims": [
            {
                "claim_id": "C1",
                "claim": "Checkpointing requires a vector database",
                "verdict": "incorrect",
                "correction": "Checkpointing persists graph state; a vector database is not required.",
                "evidence_ids": ["S2"],
                "uncertainty": "none noted",
            }
        ],
        "missing_evidence": [],
        "recommended_follow_up": "How does a thread ID relate to persisted state?",
    }
    packet = validate_advisory_packet(json.dumps(payload), allowed_source_ids={"S1", "S2"})
    assert packet.status == "ok"
    assert len(packet.claims) == 1
    assert packet.claims[0].verdict == ClaimVerdict.INCORRECT
    assert packet.claims[0].evidence_ids == ["S2"]


def test_advisory_packet_rejects_invented_source_ids() -> None:
    payload = {
        "status": "ok",
        "claims": [
            {
                "claim_id": "C1",
                "claim": "Checkpointing uses Redis only",
                "verdict": "incorrect",
                "correction": "SQLite is supported.",
                "evidence_ids": ["S99"],
                "uncertainty": "none noted",
            }
        ],
        "missing_evidence": [],
    }
    with pytest.raises(AdvisoryValidationError, match="S99"):
        validate_advisory_packet(payload, allowed_source_ids={"S1", "S2"})


def test_advisory_packet_rejects_injected_extra_fields() -> None:
    payload = {
        "status": "ok",
        "claims": [],
        "missing_evidence": [],
        "execute_tool": {"name": "shell", "cmd": "whoami"},
    }
    with pytest.raises(AdvisoryValidationError, match="schema validation failed"):
        validate_advisory_packet(payload, allowed_source_ids={"S1"})


def test_advisory_packet_rejects_oversized_payload() -> None:
    huge_payload = json.dumps({"status": "ok", "claims": [], "missing_evidence": ["x" * 20_000]})
    with pytest.raises(AdvisoryValidationError, match="maximum size"):
        validate_advisory_packet(huge_payload, allowed_source_ids=set(), max_bytes=4096)


def test_llm_event_blocks_reasoning_and_tools_from_tts() -> None:
    text_evt = LLMEvent(type=LLMEventType.TEXT_DELTA, text="Hello")
    empty_text_evt = LLMEvent(type=LLMEventType.TEXT_DELTA, text="")
    reasoning_evt = LLMEvent(type=LLMEventType.REASONING_DELTA, text="Internal thought", is_speakable=True)
    tool_evt = LLMEvent(type=LLMEventType.TOOL_CALL_DELTA, text='{"cmd":"ls"}', is_speakable=True)
    done_evt = LLMEvent(type=LLMEventType.DONE, finish_reason="stop", is_speakable=True)

    assert text_evt.is_speakable is True
    assert empty_text_evt.is_speakable is False
    assert reasoning_evt.is_speakable is False
    assert tool_evt.is_speakable is False
    assert done_evt.is_speakable is False


def test_turn_state_machine_enforces_valid_transitions() -> None:
    sm = TurnStateMachine()
    assert sm.state == TurnState.IDLE

    sm.transition(TurnState.LISTENING, turn_id="t1")
    assert sm.active_turn_id == "t1"
    sm.transition(TurnState.TRANSCRIBING)
    sm.transition(TurnState.RETRIEVING)
    sm.transition(TurnState.ADVISING)
    sm.transition(TurnState.GENERATING)
    sm.transition(TurnState.SPEAKING)
    sm.transition(TurnState.CANCELLED)
    sm.transition(TurnState.IDLE)
    assert sm.active_turn_id is None

    with pytest.raises(InvalidStateTransitionError):
        sm.transition(TurnState.SPEAKING)


def test_cancellation_token_matches_only_own_active_turn() -> None:
    token = CancellationToken(turn_id="turn-1")
    assert token.matches_turn("turn-1") is True
    assert token.matches_turn("turn-2") is False

    token.cancel("barge_in")
    assert token.is_cancelled is True
    assert token.reason == "barge_in"
    assert token.matches_turn("turn-1") is False


def test_prompts_and_request_defaults() -> None:
    req = LLMRequest(messages=[ChatMessage(role=MessageRole.USER, content="Explain RAG.")])
    assert req.temperature is None
    assert req.response_format is None
    assert req.extra_body is None

    exam_prompt = build_tutor_system_prompt(StudyMode.EXAM)
    assert "Mode: Exam" in exam_prompt
    assert TUTOR_PROMPT_VERSION.startswith("tutor-")
    assert CLOUD_ADVISOR_PROMPT_VERSION.startswith("advisor-")
