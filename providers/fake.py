"""Deterministic fake LLM provider for offline unit and integration tests."""

from __future__ import annotations

from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from core.events import CancellationToken, LLMEvent, LLMEventType
from core.schemas import LLMRequest, LLMResult, LLMUsage, ProviderHealth, ProviderKind
from providers.base import ProviderError


@dataclass(slots=True)
class FakeScriptedResponse:
    """Single scripted completion/stream reply for :class:`FakeLLMProvider`."""

    text: str = "Acknowledged."
    chunks: list[str] | None = None
    reasoning_chunks: list[str] = field(default_factory=list)
    finish_reason: str = "stop"
    delay_per_chunk_seconds: float = 0.0
    error: Exception | None = None
    usage: LLMUsage | None = None

    def resolved_chunks(self) -> list[str]:
        if self.chunks is not None:
            return list(self.chunks)
        if not self.text:
            return []
        words = self.text.split(" ")
        return [w + (" " if idx < len(words) - 1 else "") for idx, w in enumerate(words)]


class FakeLLMProvider:
    """Injectable fake provider implementing :class:`providers.base.LLMProvider`.

    Makes zero network or cloud calls. Records every incoming request so tests
    can verify privacy boundaries, prompt construction, cancellation, and fallback.
    """

    def __init__(
        self,
        *,
        model_id: str = "fake-local-model",
        provider_kind: ProviderKind = ProviderKind.FAKE,
        healthy: bool = True,
        health_error: str | None = None,
        default_response: FakeScriptedResponse | None = None,
        scripted_responses: list[FakeScriptedResponse] | None = None,
    ) -> None:
        self.model_id = model_id
        self.provider_kind = provider_kind
        self.healthy = healthy
        self.health_error = health_error
        self.default_response = default_response or FakeScriptedResponse(
            text="Partially correct: please check the cited evidence and clarify the exact mechanism."
        )
        self._queue: deque[FakeScriptedResponse] = deque(scripted_responses or [])
        self.recorded_requests: list[LLMRequest] = []

    def enqueue(self, response: FakeScriptedResponse) -> None:
        """Append a scripted response to the FIFO queue."""
        self._queue.append(response)

    def _next_response(self) -> FakeScriptedResponse:
        if self._queue:
            return self._queue.popleft()
        return self.default_response

    async def health(self) -> ProviderHealth:
        return ProviderHealth(
            ok=self.healthy,
            provider=self.provider_kind,
            base_url="fake://in-memory",
            available_models=[self.model_id] if self.healthy else [],
            selected_model=self.model_id if self.healthy else None,
            latency_ms=0.1,
            error=None if self.healthy else (self.health_error or "Fake provider marked unhealthy."),
        )

    async def complete(self, request: LLMRequest) -> LLMResult:
        self.recorded_requests.append(request)
        scripted = self._next_response()
        if scripted.error is not None:
            raise scripted.error

        text = "".join(scripted.resolved_chunks())
        reasoning_text = "".join(scripted.reasoning_chunks) if scripted.reasoning_chunks else None
        usage = scripted.usage or LLMUsage(
            prompt_tokens=sum(max(1, len(m.content) // 4) for m in request.messages),
            completion_tokens=max(1, len(text) // 4) if text else 0,
            total_tokens=sum(max(1, len(m.content) // 4) for m in request.messages)
            + (max(1, len(text) // 4) if text else 0),
        )
        return LLMResult(
            text=text,
            model=request.model or self.model_id,
            provider=self.provider_kind,
            finish_reason=scripted.finish_reason,
            usage=usage,
            latency_ms=1.0,
            reasoning_text=reasoning_text,
        )

    async def stream(
        self,
        request: LLMRequest,
        *,
        cancel_token: CancellationToken | None = None,
    ) -> AsyncIterator[LLMEvent]:
        self.recorded_requests.append(request)
        scripted = self._next_response()
        turn_id = cancel_token.turn_id if cancel_token is not None else request.turn_id

        if scripted.error is not None:
            if isinstance(scripted.error, ProviderError):
                yield LLMEvent(type=LLMEventType.ERROR, turn_id=turn_id, error=str(scripted.error))
                return
            raise scripted.error

        for reasoning in scripted.reasoning_chunks:
            if cancel_token is not None and cancel_token.is_cancelled:
                yield LLMEvent(type=LLMEventType.CANCELLED, turn_id=turn_id, finish_reason="cancelled")
                return
            yield LLMEvent(
                type=LLMEventType.REASONING_DELTA,
                turn_id=turn_id,
                text=reasoning,
            )

        total_text_len = 0
        for chunk in scripted.resolved_chunks():
            if cancel_token is not None:
                cancelled = await cancel_token.sleep_or_cancel(scripted.delay_per_chunk_seconds)
                if cancelled:
                    yield LLMEvent(
                        type=LLMEventType.CANCELLED,
                        turn_id=turn_id,
                        finish_reason="cancelled",
                    )
                    return
            total_text_len += len(chunk)
            yield LLMEvent(
                type=LLMEventType.TEXT_DELTA,
                turn_id=turn_id,
                text=chunk,
            )

        usage = scripted.usage or LLMUsage(
            prompt_tokens=sum(max(1, len(m.content) // 4) for m in request.messages),
            completion_tokens=max(1, total_text_len // 4) if total_text_len else 0,
            total_tokens=sum(max(1, len(m.content) // 4) for m in request.messages)
            + (max(1, total_text_len // 4) if total_text_len else 0),
        )
        yield LLMEvent(type=LLMEventType.USAGE, turn_id=turn_id, usage=usage)
        yield LLMEvent(
            type=LLMEventType.DONE,
            turn_id=turn_id,
            finish_reason=scripted.finish_reason,
            usage=usage,
        )
