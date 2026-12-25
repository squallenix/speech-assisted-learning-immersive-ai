"""Local LM Studio OpenAI-compatible LLM provider.

Works fully offline against a local LM Studio server with no API key required.
Normalizes text deltas, reasoning fields (kept non-speakable), usage, timeouts,
errors, and cancellation cleanly.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from typing import Any

import openai
from openai import AsyncOpenAI

from core.events import CancellationToken, LLMEvent, LLMEventType
from core.schemas import LLMRequest, LLMResult, LLMUsage, ProviderHealth, ProviderKind
from providers.base import (
    ProviderAuthError,
    ProviderError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)

# OpenAI Python SDK requires a non-empty api_key string even when LM Studio has auth disabled.
_LMSTUDIO_NO_KEY_PLACEHOLDER = "lm-studio"


def _extract_reasoning_from_obj(obj: Any) -> str | None:
    """Extract optional provider reasoning text without leaking into speakable text."""
    for attr in ("reasoning_content", "reasoning"):
        val = getattr(obj, attr, None)
        if isinstance(val, str) and val:
            return val
    extra = getattr(obj, "model_extra", None)
    if isinstance(extra, dict):
        for key in ("reasoning_content", "reasoning"):
            val = extra.get(key)
            if isinstance(val, str) and val:
                return val
    return None


def _extract_usage(raw_usage: Any) -> LLMUsage | None:
    if raw_usage is None:
        return None
    return LLMUsage(
        prompt_tokens=getattr(raw_usage, "prompt_tokens", None),
        completion_tokens=getattr(raw_usage, "completion_tokens", None),
        total_tokens=getattr(raw_usage, "total_tokens", None),
    )


def _normalize_openai_error(exc: Exception, *, base_url: str) -> ProviderError:
    if isinstance(exc, ProviderError):
        return exc
    if isinstance(exc, openai.APITimeoutError):
        return ProviderTimeoutError(f"Local LLM request timed out against {base_url}: {exc}")
    if isinstance(exc, openai.APIConnectionError):
        return ProviderUnavailableError(
            f"Cannot connect to LM Studio at {base_url}. Ensure the local server is running."
        )
    if isinstance(exc, openai.AuthenticationError):
        return ProviderAuthError(f"Authentication failed against {base_url}: {exc}", status_code=401)
    if isinstance(exc, openai.RateLimitError):
        return ProviderRateLimitError(f"Rate limited by {base_url}: {exc}")
    if isinstance(exc, openai.APIStatusError):
        status = getattr(exc, "status_code", None)
        retryable = bool(status and status >= 500)
        return ProviderError(
            f"Local LLM server returned HTTP {status} at {base_url}: {exc}",
            retryable=retryable,
            status_code=status,
        )
    return ProviderError(f"Unexpected local LLM error: {exc}", retryable=False)


class LMStudioProvider:
    """Async OpenAI-compatible client targeting LM Studio's local server."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:1234/v1",
        api_key: str | None = None,
        model_id: str = "",
        timeout_seconds: float = 60.0,
        client: Any | None = None,
    ) -> None:
        self.base_url = base_url.strip().rstrip("/")
        self._api_key = api_key or _LMSTUDIO_NO_KEY_PLACEHOLDER
        self.model_id = model_id.strip()
        self.timeout_seconds = timeout_seconds
        self._injected_client = client
        self._client: Any | None = client

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = AsyncOpenAI(
                base_url=self.base_url,
                api_key=self._api_key,
                timeout=self.timeout_seconds,
                max_retries=0,
            )
        return self._client

    def reconfigure(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        """Update endpoint or model settings; rebuilds client if transport params changed."""
        transport_changed = False
        if base_url is not None:
            cleaned = base_url.strip().rstrip("/")
            if cleaned != self.base_url:
                self.base_url = cleaned
                transport_changed = True
        if api_key is not None:
            effective = api_key or _LMSTUDIO_NO_KEY_PLACEHOLDER
            if effective != self._api_key:
                self._api_key = effective
                transport_changed = True
        if model_id is not None:
            self.model_id = model_id.strip()
        if timeout_seconds is not None and timeout_seconds != self.timeout_seconds:
            self.timeout_seconds = timeout_seconds
            transport_changed = True

        if transport_changed and self._injected_client is None:
            self._client = None

    async def aclose(self) -> None:
        if self._client is not None and self._injected_client is None:
            close_fn = getattr(self._client, "close", None)
            if callable(close_fn):
                result = close_fn()
                if asyncio.iscoroutine(result):
                    await result
            self._client = None

    async def _resolve_model(self, request_model: str | None) -> str:
        chosen = (request_model or self.model_id).strip()
        if chosen:
            return chosen
        health = await self.health()
        if not health.ok:
            raise ProviderUnavailableError(
                health.error or f"LM Studio at {self.base_url} is unavailable."
            )
        if not health.available_models:
            raise ProviderUnavailableError(
                f"No model is loaded in LM Studio at {self.base_url}. Load a GGUF model and try again."
            )
        self.model_id = health.available_models[0]
        return self.model_id

    def _build_payload(self, request: LLMRequest, *, model: str, stream: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": m.role.value, "content": m.content}
                if m.name is None
                else {"role": m.role.value, "content": m.content, "name": m.name}
                for m in request.messages
            ],
            "stream": stream,
        }
        # Capability-aware: only include explicitly provided parameters.
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.stop:
            payload["stop"] = request.stop
        if request.response_format is not None:
            payload["response_format"] = request.response_format
        if request.extra_body:
            payload["extra_body"] = dict(request.extra_body)
        return payload

    async def health(self) -> ProviderHealth:
        started = time.perf_counter()
        try:
            client = self._get_client()
            response = await client.models.list()
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            raw_models = getattr(response, "data", response) or []
            models = [str(m.id) for m in raw_models if getattr(m, "id", None)]
            selected = self.model_id if self.model_id in models else (models[0] if models else None)
            return ProviderHealth(
                ok=True,
                provider=ProviderKind.LOCAL,
                base_url=self.base_url,
                available_models=models,
                selected_model=selected,
                latency_ms=latency_ms,
                error=None if models else "Server reachable, but no models are currently loaded.",
            )
        except Exception as exc:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            norm = _normalize_openai_error(exc, base_url=self.base_url)
            return ProviderHealth(
                ok=False,
                provider=ProviderKind.LOCAL,
                base_url=self.base_url,
                available_models=[],
                selected_model=None,
                latency_ms=latency_ms,
                error=str(norm),
            )

    async def complete(self, request: LLMRequest) -> LLMResult:
        started = time.perf_counter()
        model = await self._resolve_model(request.model)
        payload = self._build_payload(request, model=model, stream=False)
        try:
            client = self._get_client()
            response = await client.chat.completions.create(**payload)
        except Exception as exc:
            raise _normalize_openai_error(exc, base_url=self.base_url) from exc

        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        choice = response.choices[0] if getattr(response, "choices", None) else None
        message = getattr(choice, "message", None)
        text = (getattr(message, "content", None) or "") if message is not None else ""
        reasoning = _extract_reasoning_from_obj(message) if message is not None else None
        raw_tool_calls = None
        if message is not None and getattr(message, "tool_calls", None):
            raw_tool_calls = [
                tc.model_dump() if hasattr(tc, "model_dump") else {"raw": str(tc)}
                for tc in message.tool_calls
            ]

        return LLMResult(
            text=text,
            model=getattr(response, "model", None) or model,
            provider=ProviderKind.LOCAL,
            finish_reason=getattr(choice, "finish_reason", None),
            usage=_extract_usage(getattr(response, "usage", None)),
            latency_ms=latency_ms,
            reasoning_text=reasoning,
            raw_tool_calls=raw_tool_calls,
        )

    async def stream(
        self,
        request: LLMRequest,
        *,
        cancel_token: CancellationToken | None = None,
    ) -> AsyncIterator[LLMEvent]:
        turn_id = cancel_token.turn_id if cancel_token is not None else request.turn_id
        if cancel_token is not None and cancel_token.is_cancelled:
            yield LLMEvent(type=LLMEventType.CANCELLED, turn_id=turn_id, finish_reason="cancelled")
            return

        try:
            model = await self._resolve_model(request.model)
        except ProviderError as exc:
            yield LLMEvent(type=LLMEventType.ERROR, turn_id=turn_id, error=str(exc))
            return

        payload = self._build_payload(request, model=model, stream=True)
        raw_stream: Any | None = None
        finish_reason: str | None = None
        usage: LLMUsage | None = None

        try:
            client = self._get_client()
            raw_stream = await client.chat.completions.create(**payload)

            async for chunk in raw_stream:
                if cancel_token is not None and cancel_token.is_cancelled:
                    yield LLMEvent(
                        type=LLMEventType.CANCELLED,
                        turn_id=turn_id,
                        finish_reason="cancelled",
                    )
                    return

                chunk_usage = _extract_usage(getattr(chunk, "usage", None))
                if chunk_usage is not None:
                    usage = chunk_usage
                    yield LLMEvent(type=LLMEventType.USAGE, turn_id=turn_id, usage=usage)

                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue

                choice = choices[0]
                if getattr(choice, "finish_reason", None):
                    finish_reason = str(choice.finish_reason)

                delta = getattr(choice, "delta", None)
                if delta is None:
                    continue

                reasoning_delta = _extract_reasoning_from_obj(delta)
                if reasoning_delta:
                    yield LLMEvent(
                        type=LLMEventType.REASONING_DELTA,
                        turn_id=turn_id,
                        text=reasoning_delta,
                    )

                tool_calls = getattr(delta, "tool_calls", None)
                if tool_calls:
                    yield LLMEvent(
                        type=LLMEventType.TOOL_CALL_DELTA,
                        turn_id=turn_id,
                        text=str(tool_calls),
                    )

                content_delta = getattr(delta, "content", None)
                if isinstance(content_delta, str) and content_delta:
                    yield LLMEvent(
                        type=LLMEventType.TEXT_DELTA,
                        turn_id=turn_id,
                        text=content_delta,
                    )

            yield LLMEvent(
                type=LLMEventType.DONE,
                turn_id=turn_id,
                finish_reason=finish_reason or "stop",
                usage=usage,
            )
        except asyncio.CancelledError:
            yield LLMEvent(type=LLMEventType.CANCELLED, turn_id=turn_id, finish_reason="cancelled")
            raise
        except Exception as exc:
            norm = _normalize_openai_error(exc, base_url=self.base_url)
            yield LLMEvent(type=LLMEventType.ERROR, turn_id=turn_id, error=str(norm))
        finally:
            if raw_stream is not None:
                close_fn = getattr(raw_stream, "close", None)
                if callable(close_fn):
                    try:
                        maybe_coro = close_fn()
                        if asyncio.iscoroutine(maybe_coro):
                            await maybe_coro
                    except Exception:
                        pass
