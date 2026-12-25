"""Tests for LMStudioProvider: no-API-key operation, streaming, reasoning separation, cancellation, errors."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import httpx
import openai
import pytest

from core.events import CancellationToken, LLMEventType
from core.schemas import ChatMessage, LLMRequest, MessageRole
from providers.base import LLMProvider, ProviderTimeoutError, ProviderUnavailableError
from providers.lmstudio import LMStudioProvider


class _MockAsyncStream:
    def __init__(self, chunks: list[Any]) -> None:
        self._chunks = list(chunks)
        self._idx = 0
        self.closed = False

    def __aiter__(self) -> _MockAsyncStream:
        return self

    async def __anext__(self) -> Any:
        if self._idx >= len(self._chunks):
            raise StopAsyncIteration
        item = self._chunks[self._idx]
        self._idx += 1
        return item

    async def close(self) -> None:
        self.closed = True


class _MockOpenAIClient:
    def __init__(
        self,
        *,
        models: list[str] | None = None,
        models_error: Exception | None = None,
        completion_result: Any = None,
        stream_chunks: list[Any] | None = None,
        create_error: Exception | None = None,
    ) -> None:
        self._models = models if models is not None else ["qwen3.5-4b-q5_k_m"]
        self._models_error = models_error
        self._completion_result = completion_result
        self._stream_chunks = stream_chunks or []
        self._create_error = create_error
        self.captured_payloads: list[dict[str, Any]] = []
        self.last_stream: _MockAsyncStream | None = None

        self.models = SimpleNamespace(list=self._list_models)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create_completion))

    async def _list_models(self) -> Any:
        if self._models_error is not None:
            raise self._models_error
        return SimpleNamespace(data=[SimpleNamespace(id=m) for m in self._models])

    async def _create_completion(self, **kwargs: Any) -> Any:
        self.captured_payloads.append(kwargs)
        if self._create_error is not None:
            raise self._create_error
        if kwargs.get("stream"):
            self.last_stream = _MockAsyncStream(self._stream_chunks)
            return self.last_stream
        return self._completion_result


def _chunk(
    *,
    content: str | None = None,
    reasoning_content: str | None = None,
    finish_reason: str | None = None,
    usage: Any = None,
) -> Any:
    delta = SimpleNamespace(content=content, reasoning_content=reasoning_content, tool_calls=None)
    choice = SimpleNamespace(delta=delta, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=usage)


async def test_lmstudio_provider_works_without_api_key_and_discovers_models() -> None:
    mock_client = _MockOpenAIClient(models=["qwen3.5-4b-q5_k_m", "qwen3.5-9b-q4_k_m"])
    provider = LMStudioProvider(
        base_url="http://127.0.0.1:1234/v1",
        api_key=None,  # Explicitly no API key
        model_id="",
        client=mock_client,
    )
    assert isinstance(provider, LLMProvider)

    health = await provider.health()
    assert health.ok is True
    assert health.available_models == ["qwen3.5-4b-q5_k_m", "qwen3.5-9b-q4_k_m"]
    assert health.selected_model == "qwen3.5-4b-q5_k_m"


async def test_lmstudio_stream_separates_reasoning_and_omits_unset_fields() -> None:
    usage_obj = SimpleNamespace(prompt_tokens=20, completion_tokens=10, total_tokens=30)
    mock_client = _MockOpenAIClient(
        stream_chunks=[
            _chunk(reasoning_content="Checking claim against evidence..."),
            _chunk(content="Partially "),
            _chunk(content="correct.", finish_reason="stop", usage=usage_obj),
        ]
    )
    provider = LMStudioProvider(model_id="qwen3.5-4b-q5_k_m", client=mock_client)
    req = LLMRequest(messages=[ChatMessage(role=MessageRole.USER, content="Test")])

    events = [evt async for evt in provider.stream(req)]
    speakable = "".join(e.text or "" for e in events if e.is_speakable)
    reasoning = [e for e in events if e.type == LLMEventType.REASONING_DELTA]

    assert speakable == "Partially correct."
    assert len(reasoning) == 1
    assert reasoning[0].is_speakable is False
    assert events[-1].type == LLMEventType.DONE
    assert mock_client.last_stream is not None and mock_client.last_stream.closed is True

    # Verify capability-aware payload: no None/speculative fields passed.
    sent = mock_client.captured_payloads[0]
    assert sent["model"] == "qwen3.5-4b-q5_k_m"
    assert sent["stream"] is True
    assert "temperature" not in sent
    assert "max_tokens" not in sent
    assert "reasoning_effort" not in sent
    assert "think" not in sent


async def test_lmstudio_stream_cancellation_closes_stream_cleanly() -> None:
    mock_client = _MockOpenAIClient(
        stream_chunks=[
            _chunk(content="First "),
            _chunk(content="Second "),
            _chunk(content="Third."),
        ]
    )
    provider = LMStudioProvider(model_id="qwen3.5-4b-q5_k_m", client=mock_client)
    req = LLMRequest(messages=[ChatMessage(role=MessageRole.USER, content="Explain BM25")])
    token = CancellationToken(turn_id="turn-stop")

    seen: list[str] = []
    final_type = None
    async for evt in provider.stream(req, cancel_token=token):
        if evt.type == LLMEventType.TEXT_DELTA and evt.text:
            seen.append(evt.text)
            token.cancel("user_stop")
        final_type = evt.type

    assert seen == ["First "]
    assert final_type == LLMEventType.CANCELLED
    assert mock_client.last_stream is not None and mock_client.last_stream.closed is True


async def test_lmstudio_normalizes_connection_and_timeout_errors() -> None:
    conn_client = _MockOpenAIClient(
        models_error=openai.APIConnectionError(
            request=httpx.Request("GET", "http://127.0.0.1:1234/v1/models")
        )
    )
    provider = LMStudioProvider(model_id="", client=conn_client)
    health = await provider.health()
    assert health.ok is False
    assert "Cannot connect to LM Studio" in (health.error or "")

    timeout_client = _MockOpenAIClient(
        create_error=openai.APITimeoutError(
            request=httpx.Request("POST", "http://127.0.0.1:1234/v1/chat/completions")
        )
    )
    timeout_provider = LMStudioProvider(model_id="qwen3.5-4b-q5_k_m", client=timeout_client)
    req = LLMRequest(messages=[ChatMessage(role=MessageRole.USER, content="Hi")])

    with pytest.raises(ProviderTimeoutError):
        await timeout_provider.complete(req)

    events = [evt async for evt in timeout_provider.stream(req)]
    assert len(events) == 1
    assert events[0].type == LLMEventType.ERROR
    assert "timed out" in (events[0].error or "").lower()


async def test_lmstudio_complete_fails_cleanly_when_no_model_loaded() -> None:
    empty_client = _MockOpenAIClient(models=[])
    provider = LMStudioProvider(model_id="", client=empty_client)
    req = LLMRequest(messages=[ChatMessage(role=MessageRole.USER, content="Hi")])
    with pytest.raises(ProviderUnavailableError, match="No model is loaded"):
        await provider.complete(req)
