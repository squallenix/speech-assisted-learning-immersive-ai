"""Typed domain models, provider DTOs, and strict advisory packet validation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError


def utc_now() -> datetime:
    """Return current timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class InferenceMode(StrEnum):
    LOCAL = "local"
    HYBRID_MANUAL = "hybrid_manual"
    HYBRID_AUTO = "hybrid_auto"


class StudyMode(StrEnum):
    DISCUSSION = "discussion"
    RESEARCH = "research"
    EXAM = "exam"


class MessageRole(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class MessageStatus(StrEnum):
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    PARTIAL = "partial"
    ERROR = "error"


class ClaimVerdict(StrEnum):
    CORRECT = "correct"
    PARTIALLY_CORRECT = "partially_correct"
    INCORRECT = "incorrect"
    INCOMPLETE = "incomplete"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class TurnState(StrEnum):
    IDLE = "idle"
    LISTENING = "listening"
    TRANSCRIBING = "transcribing"
    RETRIEVING = "retrieving"
    ADVISING = "advising"
    GENERATING = "generating"
    SPEAKING = "speaking"
    ERROR = "error"
    CANCELLED = "cancelled"


class ProviderKind(StrEnum):
    LOCAL = "local"
    CLOUD = "cloud"
    FAKE = "fake"


class ChatMessage(BaseModel):
    """Single message in an LLM conversation request."""

    model_config = ConfigDict(extra="forbid")

    role: MessageRole
    content: str
    name: str | None = None


class LLMUsage(BaseModel):
    """Token usage metrics reported by an LLM provider."""

    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class LLMRequest(BaseModel):
    """Capability-aware provider request.

    Optional provider/model parameters default to ``None`` so callers never
    blindly pass unsupported fields across endpoints.
    """

    model_config = ConfigDict(extra="forbid")

    messages: list[ChatMessage] = Field(min_length=1)
    model: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1)
    stop: list[str] | None = None
    response_format: dict[str, Any] | None = None
    extra_body: dict[str, Any] | None = None
    turn_id: str | None = None
    metadata: dict[str, str] = Field(default_factory=dict)


class LLMResult(BaseModel):
    """Normalized non-streaming LLM completion response."""

    model_config = ConfigDict(extra="forbid")

    text: str
    model: str
    provider: ProviderKind
    finish_reason: str | None = None
    usage: LLMUsage | None = None
    latency_ms: float | None = None
    reasoning_text: str | None = None
    raw_tool_calls: list[dict[str, Any]] | None = None


class ProviderHealth(BaseModel):
    """Provider connectivity and model discovery status."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    provider: ProviderKind
    base_url: str | None = None
    available_models: list[str] = Field(default_factory=list)
    selected_model: str | None = None
    latency_ms: float | None = None
    error: str | None = None


class EvidencePassage(BaseModel):
    """Application-numbered evidence excerpt passed to the model or UI."""

    model_config = ConfigDict(extra="forbid")

    source_id: str = Field(pattern=r"^S[1-9][0-9]*$")
    title: str
    path_or_url: str
    excerpt: str
    section_or_page: str | None = None
    version_or_date: str | None = None
    topic_id: int | None = None
    local_only: bool = False


class AdvisoryClaim(BaseModel):
    """Single claim assessment produced by the optional cloud advisor."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str = Field(min_length=1, max_length=32)
    claim: str = Field(min_length=1, max_length=1000)
    verdict: ClaimVerdict
    correction: str = Field(default="", max_length=2000)
    evidence_ids: list[str] = Field(default_factory=list, max_length=20)
    uncertainty: str = Field(default="none noted", max_length=500)


class CloudAdvisoryPacket(BaseModel):
    """Compact structured advisory output from the optional cloud advisor.

    Uses ``extra="forbid"`` to reject injected action requests or unexpected keys.
    """

    model_config = ConfigDict(extra="forbid")

    status: str = Field(pattern=r"^(ok|insufficient_evidence|error)$")
    claims: list[AdvisoryClaim] = Field(default_factory=list, max_length=25)
    missing_evidence: list[str] = Field(default_factory=list, max_length=20)
    recommended_follow_up: str | None = Field(default=None, max_length=500)


class AdvisoryValidationError(ValueError):
    """Raised when a cloud advisory payload fails schema, size, or source-ID validation."""


def validate_advisory_packet(
    raw_payload: str | dict[str, Any],
    allowed_source_ids: set[str],
    *,
    max_bytes: int = 16_384,
) -> CloudAdvisoryPacket:
    """Validate advisory packet size, schema, and referenced evidence IDs.

    Rejects:
    - oversized payloads
    - invalid JSON or extra/unsupported fields (e.g. injected tool calls)
    - any ``evidence_ids`` entry not present in ``allowed_source_ids``
    """
    if isinstance(raw_payload, str):
        encoded = raw_payload.encode("utf-8", errors="replace")
        if len(encoded) > max_bytes:
            raise AdvisoryValidationError(
                f"Advisory payload exceeds maximum size ({len(encoded)} > {max_bytes} bytes)."
            )
        try:
            data = json.loads(raw_payload)
        except json.JSONDecodeError as exc:
            raise AdvisoryValidationError(f"Advisory payload is not valid JSON: {exc}") from exc
    elif isinstance(raw_payload, dict):
        serialized = json.dumps(raw_payload, ensure_ascii=False).encode("utf-8")
        if len(serialized) > max_bytes:
            raise AdvisoryValidationError(
                f"Advisory payload exceeds maximum size ({len(serialized)} > {max_bytes} bytes)."
            )
        data = raw_payload
    else:
        raise AdvisoryValidationError("Advisory payload must be a JSON string or dict.")

    if not isinstance(data, dict):
        raise AdvisoryValidationError("Advisory payload must decode to a JSON object.")

    try:
        packet = CloudAdvisoryPacket.model_validate(data)
    except ValidationError as exc:
        raise AdvisoryValidationError(f"Advisory packet schema validation failed: {exc}") from exc

    invented_ids: set[str] = set()
    for claim in packet.claims:
        for evidence_id in claim.evidence_ids:
            if evidence_id not in allowed_source_ids:
                invented_ids.add(evidence_id)

    if invented_ids:
        sorted_ids = ", ".join(sorted(invented_ids))
        raise AdvisoryValidationError(
            f"Advisory packet referenced unknown source IDs: {sorted_ids}"
        )

    return packet
