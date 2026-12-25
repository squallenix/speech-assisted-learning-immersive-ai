"""Typed LLM provider protocol and normalized error hierarchy."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol, runtime_checkable

from core.events import CancellationToken, LLMEvent
from core.schemas import LLMRequest, LLMResult, ProviderHealth


class ProviderError(RuntimeError):
    """Base error for LLM provider failures."""

    def __init__(self, message: str, *, retryable: bool = False, status_code: int | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code


class ProviderUnavailableError(ProviderError):
    """Local or remote inference server cannot be reached."""

    def __init__(self, message: str) -> None:
        super().__init__(message, retryable=True)


class ProviderTimeoutError(ProviderError):
    """Inference request exceeded its configured deadline."""

    def __init__(self, message: str) -> None:
        super().__init__(message, retryable=True)


class ProviderAuthError(ProviderError):
    """Invalid or missing provider credentials (never retried automatically)."""

    def __init__(self, message: str, *, status_code: int | None = 401) -> None:
        super().__init__(message, retryable=False, status_code=status_code)


class ProviderRateLimitError(ProviderError):
    """Provider returned HTTP 429 or quota exhaustion."""

    def __init__(self, message: str, *, retry_after_seconds: float | None = None) -> None:
        super().__init__(message, retryable=True, status_code=429)
        self.retry_after_seconds = retry_after_seconds


class ProviderCancelledError(ProviderError):
    """Request was cancelled via a turn cancellation token."""

    def __init__(self, message: str = "Request cancelled.") -> None:
        super().__init__(message, retryable=False)


@runtime_checkable
class LLMProvider(Protocol):
    """Common async contract for local LM Studio, cloud advisor, and fake providers."""

    async def health(self) -> ProviderHealth: ...

    async def complete(self, request: LLMRequest) -> LLMResult: ...

    def stream(
        self,
        request: LLMRequest,
        *,
        cancel_token: CancellationToken | None = None,
    ) -> AsyncIterator[LLMEvent]: ...
