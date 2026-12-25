"""Tests for LLMProvider protocol compliance and FakeLLMProvider behavior."""

from __future__ import annotations

import pytest

from core.events import CancellationToken, LLMEventType
from core.schemas import ChatMessage, LLMRequest, MessageRole
from providers.base import LLMProvider, ProviderTimeoutError
from providers.fake import FakeLLMProvider, FakeScriptedResponse


def _sample_request(text: str = "Checkpointing needs a vector DB, right?") -> LLMRequest:
    return LLMRequest(messages=[ChatMessage(role=MessageRole.USER, content=text)])


async def test_fake_provider_implements_protocol_and_completes() -> None:
    provider = FakeLLMProvider(
        model_id="qwen-3.5-4b-fake",
        default_response=FakeScriptedResponse(
            text="No, checkpointing saves graph state.",
            reasoning_chunks=["Checking evidence S1."],
        ),
    )
    assert isinstance(provider, LLMProvider)

    health = await provider.health()
    assert health.ok is True
    assert health.selected_model == "qwen-3.5-4b-fake"

    result = await provider.complete(_sample_request())
    assert result.text == "No, checkpointing saves graph state."
    assert result.reasoning_text == "Checking evidence S1."
    assert result.finish_reason == "stop"
    assert len(provider.recorded_requests) == 1


async def test_fake_provider_stream_separates_reasoning_and_text() -> None:
    provider = FakeLLMProvider(
        scripted_responses=[
            FakeScriptedResponse(
                chunks=["Partially ", "correct."],
                reasoning_chunks=["hidden thought"],
            )
        ]
    )

    events = [event async for event in provider.stream(_sample_request())]
    speakable_text = "".join(e.text or "" for e in events if e.is_speakable)
    reasoning_events = [e for e in events if e.type == LLMEventType.REASONING_DELTA]

    assert speakable_text == "Partially correct."
    assert len(reasoning_events) == 1
    assert reasoning_events[0].is_speakable is False
    assert events[-1].type == LLMEventType.DONE


async def test_fake_provider_stream_honors_cancellation_token() -> None:
    provider = FakeLLMProvider(
        scripted_responses=[
            FakeScriptedResponse(
                chunks=["One ", "two ", "three ", "four"],
                delay_per_chunk_seconds=0.01,
            )
        ]
    )
    token = CancellationToken(turn_id="turn-cancel-1")
    collected: list[str] = []
    final_type = None

    async for event in provider.stream(_sample_request(), cancel_token=token):
        if event.type == LLMEventType.TEXT_DELTA and event.text:
            collected.append(event.text)
            token.cancel("user_stop")
        final_type = event.type

    assert collected == ["One "]
    assert final_type == LLMEventType.CANCELLED


async def test_fake_provider_surfaces_provider_error_as_event() -> None:
    provider = FakeLLMProvider(
        scripted_responses=[FakeScriptedResponse(error=ProviderTimeoutError("Deadline exceeded"))]
    )
    events = [event async for event in provider.stream(_sample_request())]
    assert len(events) == 1
    assert events[0].type == LLMEventType.ERROR
    assert "Deadline exceeded" in (events[0].error or "")
    assert events[0].is_speakable is False
