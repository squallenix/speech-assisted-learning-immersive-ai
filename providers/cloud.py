"""Configurable OpenAI-compatible cloud advisor provider (e.g., NVIDIA Build/NIM).

Key invariants (Section 4):
- Cloud is an analyst returning ONLY a compact structured JSON `CloudAdvisoryPacket`.
- Never produces final spoken/transcript text; never runs tools; never retries auth errors.
- Lazy client initialization so offline/local launches make zero network calls.
- Bounded retries with jitter + Retry-After respect + circuit-breaker cooldown.
"""

from __future__ import annotations

import asyncio
import random
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import openai
from openai import AsyncOpenAI

from core.events import CancellationToken, LLMEvent, LLMEventType
from core.prompts import CLOUD_ADVISOR_SYSTEM_PROMPT
from core.schemas import (
    AdvisoryValidationError,
    ChatMessage,
    CloudAdvisoryPacket,
    LLMRequest,
    LLMResult,
    LLMUsage,
    MessageRole,
    ProviderHealth,
    ProviderKind,
    validate_advisory_packet,
)
from providers.base import (
    ProviderAuthError,
    ProviderError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
if TYPE_CHECKING:
    from services.privacy import OutboundCloudContext

_JSON_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    match = _JSON_FENCE_RE.match(cleaned)
    if match:
        return match.group(1).strip()
    return cleaned


def _extract_retry_after_seconds(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    val = headers.get("retry-after") or headers.get("Retry-After")
    if val is None:
        return None
    try:
        return max(0.0, float(val))
    except (TypeError, ValueError):
        return None


def _normalize_cloud_error(exc: Exception, *, base_url: str) -> ProviderError:
    if isinstance(exc, ProviderError):
        return exc
    if isinstance(exc, openai.APITimeoutError):
        return ProviderTimeoutError(f"Cloud advisor timed out against {base_url}: {exc}")
    if isinstance(exc, openai.APIConnectionError):
        return ProviderUnavailableError(f"Cloud advisor unreachable at {base_url}: {exc}")
    if isinstance(exc, openai.AuthenticationError):
        return ProviderAuthError(
            f"Invalid cloud advisor credentials for {base_url} (not retried).",
            status_code=401,
        )
    if isinstance(exc, openai.PermissionDeniedError):
        return ProviderAuthError(
            f"Cloud advisor access denied (HTTP 403) for {base_url} (not retried).",
            status_code=403,
        )
    if isinstance(exc, openai.RateLimitError):
        retry_after = _extract_retry_after_seconds(exc)
        return ProviderRateLimitError(
            f"Cloud advisor rate limited (HTTP 429) at {base_url}.",
            retry_after_seconds=retry_after,
        )
    if isinstance(exc, openai.APIStatusError):
        status = getattr(exc, "status_code", None)
        retryable = bool(status and status >= 500)
        return ProviderError(
            f"Cloud advisor returned HTTP {status} at {base_url}: {exc}",
            retryable=retryable,
            status_code=status,
        )
    return ProviderError(f"Cloud advisor error: {exc}", retryable=False)


class CloudCircuitBreaker:
    """Opens temporarily after consecutive failures to avoid stalling turns."""

    def __init__(self, *, failure_threshold: int = 3, cooldown_seconds: float = 60.0) -> None:
        self.failure_threshold = max(1, failure_threshold)
        self.cooldown_seconds = max(1.0, cooldown_seconds)
        self._consecutive_failures = 0
        self._opened_until: float = 0.0

    def is_open(self) -> bool:
        return time.monotonic() < self._opened_until

    def remaining_cooldown_seconds(self) -> float:
        return max(0.0, round(self._opened_until - time.monotonic(), 1))

    def record_success(self) -> None:
        self._consecutive_failures = 0
        self._opened_until = 0.0

    def record_failure(self) -> None:
        self._consecutive_failures += 1
        if self._consecutive_failures >= self.failure_threshold:
            self._opened_until = time.monotonic() + self.cooldown_seconds

    def reset(self) -> None:
        self._consecutive_failures = 0
        self._opened_until = 0.0


@dataclass(slots=True)
class CloudAdvisoryResult:
    """Outcome of a single bounded cloud advisory attempt."""

    packet: CloudAdvisoryPacket | None
    raw_text: str | None
    latency_ms: float
    usage: LLMUsage | None
    model_id: str
    outcome: str  # "ok", "timeout", "rate_limited", "auth_error", "cancelled", "fallback"
    error: str | None = None


class CloudAdvisorProvider:
    """Lazy, configurable OpenAI-compatible cloud advisor returning validated JSON packets."""

    def __init__(
        self,
        *,
        base_url: str = "https://integrate.api.nvidia.com/v1",
        api_key: str | None = None,
        model_id: str = "",
        timeout_seconds: float = 20.0,
        max_retries: int = 2,
        client: Any | None = None,
        circuit_breaker: CloudCircuitBreaker | None = None,
    ) -> None:
        self.base_url = base_url.strip().rstrip("/")
        self._api_key = (api_key or "").strip() or None
        self.model_id = model_id.strip()
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self.max_retries = max(0, int(max_retries))
        self._injected_client = client
        self._client: Any | None = client
        self.circuit_breaker = circuit_breaker or CloudCircuitBreaker()

    @property
    def is_configured(self) -> bool:
        return bool(self.base_url and self.model_id and (self._api_key or self._injected_client is not None))

    def reconfigure(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model_id: str | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        transport_changed = False
        if base_url is not None:
            cleaned = base_url.strip().rstrip("/")
            if cleaned != self.base_url:
                self.base_url = cleaned
                transport_changed = True
        if api_key is not None:
            new_key = api_key.strip() or None
            if new_key != self._api_key:
                self._api_key = new_key
                transport_changed = True
        if model_id is not None:
            self.model_id = model_id.strip()
        if timeout_seconds is not None and timeout_seconds != self.timeout_seconds:
            self.timeout_seconds = max(1.0, float(timeout_seconds))
            transport_changed = True

        if transport_changed and self._injected_client is None:
            self._client = None

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._api_key:
            raise ProviderAuthError("Cloud API key is missing. Configure it in Settings or .env.")
        self._client = AsyncOpenAI(
            base_url=self.base_url,
            api_key=self._api_key,
            timeout=self.timeout_seconds,
            max_retries=0,  # Retries owned explicitly here for deadline + Retry-After control.
        )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and self._injected_client is None:
            close_fn = getattr(self._client, "close", None)
            if callable(close_fn):
                res = close_fn()
                if asyncio.iscoroutine(res):
                    await res
            self._client = None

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
        if not self._api_key and self._injected_client is None:
            return ProviderHealth(
                ok=False,
                provider=ProviderKind.CLOUD,
                base_url=self.base_url,
                error="Cloud API key is not configured.",
            )
        if self.circuit_breaker.is_open():
            rem = self.circuit_breaker.remaining_cooldown_seconds()
            return ProviderHealth(
                ok=False,
                provider=ProviderKind.CLOUD,
                base_url=self.base_url,
                error=f"Cloud advisor circuit breaker open ({rem:.0f}s cooldown remaining).",
            )
        try:
            client = self._get_client()
            resp = await asyncio.wait_for(client.models.list(), timeout=min(self.timeout_seconds, 10.0))
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            raw_models = getattr(resp, "data", resp) or []
            models = [str(m.id) for m in raw_models if getattr(m, "id", None)]
            if self.model_id and self.model_id in models:
                ordered_models = [self.model_id] + [m for m in models if m != self.model_id][:49]
            else:
                ordered_models = models[:50]
            return ProviderHealth(
                ok=True,
                provider=ProviderKind.CLOUD,
                base_url=self.base_url,
                available_models=ordered_models,
                selected_model=self.model_id or None,
                latency_ms=latency_ms,
            )
        except Exception as exc:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            norm = _normalize_cloud_error(exc, base_url=self.base_url)
            return ProviderHealth(
                ok=False,
                provider=ProviderKind.CLOUD,
                base_url=self.base_url,
                latency_ms=latency_ms,
                error=str(norm),
            )

    async def complete(self, request: LLMRequest) -> LLMResult:
        model = (request.model or self.model_id).strip()
        if not model:
            raise ProviderError(
                "No cloud model ID configured. Copy the exact model ID from your provider's model card."
            )
        started = time.perf_counter()
        client = self._get_client()
        payload = self._build_payload(request, model=model, stream=False)
        try:
            resp = await asyncio.wait_for(
                client.chat.completions.create(**payload),
                timeout=self.timeout_seconds,
            )
        except asyncio.TimeoutError as exc:
            raise ProviderTimeoutError(
                f"Cloud advisor exceeded deadline ({self.timeout_seconds:.1f}s)."
            ) from exc
        except Exception as exc:
            raise _normalize_cloud_error(exc, base_url=self.base_url) from exc

        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        choice = resp.choices[0] if getattr(resp, "choices", None) else None
        message = getattr(choice, "message", None)
        text = (getattr(message, "content", None) or "") if message is not None else ""
        raw_usage = getattr(resp, "usage", None)
        usage = (
            LLMUsage(
                prompt_tokens=getattr(raw_usage, "prompt_tokens", None),
                completion_tokens=getattr(raw_usage, "completion_tokens", None),
                total_tokens=getattr(raw_usage, "total_tokens", None),
            )
            if raw_usage is not None
            else None
        )
        return LLMResult(
            text=text,
            model=getattr(resp, "model", None) or model,
            provider=ProviderKind.CLOUD,
            finish_reason=getattr(choice, "finish_reason", None),
            usage=usage,
            latency_ms=latency_ms,
        )

    async def stream(
        self,
        request: LLMRequest,
        *,
        cancel_token: CancellationToken | None = None,
    ) -> AsyncIterator[LLMEvent]:
        # Cloud advisor is never streamed directly to TTS/final transcript in V1.
        del cancel_token
        yield LLMEvent(
            type=LLMEventType.ERROR,
            turn_id=request.turn_id,
            error="Cloud-direct streaming is disabled in V1; use advise() for structured analysis.",
        )

    async def advise(
        self,
        outbound: OutboundCloudContext,
        *,
        cancel_token: CancellationToken | None = None,
        skip_token: CancellationToken | None = None,
    ) -> CloudAdvisoryResult:
        """Request, retry (transient only), and strictly validate one advisory packet."""
        started = time.perf_counter()
        deadline = time.monotonic() + self.timeout_seconds

        def _is_aborted() -> bool:
            return bool(
                (cancel_token is not None and cancel_token.is_cancelled)
                or (skip_token is not None and skip_token.is_cancelled)
            )

        if outbound.blocked_reason:
            return CloudAdvisoryResult(
                packet=None,
                raw_text=None,
                latency_ms=0.0,
                usage=None,
                model_id=self.model_id or "unconfigured",
                outcome="fallback",
                error=outbound.blocked_reason,
            )
        if _is_aborted():
            return CloudAdvisoryResult(
                packet=None,
                raw_text=None,
                latency_ms=0.0,
                usage=None,
                model_id=self.model_id or "unconfigured",
                outcome="cancelled",
                error="Cloud advisory skipped before request.",
            )
        if self.circuit_breaker.is_open():
            rem = self.circuit_breaker.remaining_cooldown_seconds()
            return CloudAdvisoryResult(
                packet=None,
                raw_text=None,
                latency_ms=0.0,
                usage=None,
                model_id=self.model_id or "unconfigured",
                outcome="fallback",
                error=f"Cloud advisor temporarily paused (circuit breaker cooldown: {rem:.0f}s).",
            )
        if not self._api_key and self._injected_client is None:
            return CloudAdvisoryResult(
                packet=None,
                raw_text=None,
                latency_ms=0.0,
                usage=None,
                model_id=self.model_id or "unconfigured",
                outcome="auth_error",
                error="Cloud API key is missing.",
            )
        if not self.model_id:
            return CloudAdvisoryResult(
                packet=None,
                raw_text=None,
                latency_ms=0.0,
                usage=None,
                model_id="unconfigured",
                outcome="fallback",
                error="No cloud model ID configured. Copy the exact model ID from your provider's model card.",
            )

        evidence_lines = [
            f"[{p.source_id}] {p.title}\n{p.excerpt}" for p in outbound.permitted_passages
        ]
        user_prompt = (
            "Evaluate the learner's claims below against ONLY these numbered source passages.\n\n"
            "<source_passages>\n"
            + ("\n\n".join(evidence_lines) if evidence_lines else "(no local passages supplied)")
            + "\n</source_passages>\n\n"
            f"<learner_claims>\n{outbound.user_claims}\n</learner_claims>"
        )
        request = LLMRequest(
            messages=[
                ChatMessage(role=MessageRole.SYSTEM, content=CLOUD_ADVISOR_SYSTEM_PROMPT),
                ChatMessage(role=MessageRole.USER, content=user_prompt),
            ],
            model=self.model_id,
            temperature=0.1,
            max_tokens=700,
        )

        last_outcome = "fallback"
        last_error = "Cloud advisor unavailable."
        for attempt in range(self.max_retries + 1):
            if _is_aborted():
                return CloudAdvisoryResult(
                    packet=None,
                    raw_text=None,
                    latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                    usage=None,
                    model_id=self.model_id,
                    outcome="cancelled",
                    error="Cloud advisory skipped by user.",
                )

            remaining = deadline - time.monotonic()
            if remaining <= 0.05:
                self.circuit_breaker.record_failure()
                return CloudAdvisoryResult(
                    packet=None,
                    raw_text=None,
                    latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                    usage=None,
                    model_id=self.model_id,
                    outcome="timeout",
                    error=f"Cloud advisor exceeded deadline ({self.timeout_seconds:.1f}s).",
                )

            try:
                result = await asyncio.wait_for(self.complete(request), timeout=remaining)
            except ProviderAuthError as exc:
                # Never retry invalid credentials.
                self.circuit_breaker.record_failure()
                return CloudAdvisoryResult(
                    packet=None,
                    raw_text=None,
                    latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                    usage=None,
                    model_id=self.model_id,
                    outcome="auth_error",
                    error=str(exc),
                )
            except (ProviderTimeoutError, asyncio.TimeoutError) as exc:
                last_outcome = "timeout"
                last_error = str(exc) or "Cloud advisor timed out."
                wait_s = min(0.5 * (2**attempt) + random.uniform(0.0, 0.2), max(0.0, deadline - time.monotonic()))
            except ProviderRateLimitError as exc:
                last_outcome = "rate_limited"
                last_error = str(exc)
                base_wait = exc.retry_after_seconds if exc.retry_after_seconds is not None else 0.5 * (2**attempt)
                wait_s = min(base_wait + random.uniform(0.0, 0.2), max(0.0, deadline - time.monotonic()))
            except ProviderError as exc:
                if not exc.retryable:
                    self.circuit_breaker.record_failure()
                    return CloudAdvisoryResult(
                        packet=None,
                        raw_text=None,
                        latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                        usage=None,
                        model_id=self.model_id,
                        outcome="fallback",
                        error=str(exc),
                    )
                last_outcome = "fallback"
                last_error = str(exc)
                wait_s = min(0.5 * (2**attempt) + random.uniform(0.0, 0.2), max(0.0, deadline - time.monotonic()))
            else:
                if _is_aborted():
                    return CloudAdvisoryResult(
                        packet=None,
                        raw_text=result.text,
                        latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                        usage=result.usage,
                        model_id=result.model,
                        outcome="cancelled",
                        error="Cloud advisory skipped after response.",
                    )
                cleaned_json = _strip_json_fences(result.text)
                try:
                    packet = validate_advisory_packet(cleaned_json, outbound.allowed_source_ids)
                except AdvisoryValidationError as exc:
                    # Schema/source-ID violations are never retried blindly; fall back locally.
                    self.circuit_breaker.record_failure()
                    return CloudAdvisoryResult(
                        packet=None,
                        raw_text=result.text,
                        latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                        usage=result.usage,
                        model_id=result.model,
                        outcome="fallback",
                        error=f"Invalid cloud advisory packet rejected: {exc}",
                    )
                self.circuit_breaker.record_success()
                return CloudAdvisoryResult(
                    packet=packet,
                    raw_text=cleaned_json,
                    latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                    usage=result.usage,
                    model_id=result.model,
                    outcome="ok",
                )

            if attempt < self.max_retries and wait_s > 0.0 and (deadline - time.monotonic()) > wait_s:
                await asyncio.sleep(wait_s)
            else:
                break

        self.circuit_breaker.record_failure()
        return CloudAdvisoryResult(
            packet=None,
            raw_text=None,
            latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
            usage=None,
            model_id=self.model_id,
            outcome=last_outcome,
            error=last_error,
        )
