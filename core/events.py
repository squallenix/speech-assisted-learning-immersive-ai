"""Streaming events, cancellation tokens, and explicit turn state machine."""

from __future__ import annotations

import asyncio
import threading
import uuid
from dataclasses import dataclass, field
from enum import StrEnum

from core.schemas import LLMUsage, TurnState


class LLMEventType(StrEnum):
    TEXT_DELTA = "text_delta"
    REASONING_DELTA = "reasoning_delta"
    TOOL_CALL_DELTA = "tool_call_delta"
    USAGE = "usage"
    DONE = "done"
    ERROR = "error"
    CANCELLED = "cancelled"


@dataclass(slots=True)
class LLMEvent:
    """Normalized streaming event emitted by an LLM provider.

    ``is_speakable`` is automatically forced to ``False`` for reasoning deltas,
    tool-call fragments, usage, and control events so internal data never enters TTS.
    """

    type: LLMEventType
    turn_id: str | None = None
    text: str | None = None
    finish_reason: str | None = None
    usage: LLMUsage | None = None
    error: str | None = None
    is_speakable: bool = field(default=False)

    def __post_init__(self) -> None:
        if self.type == LLMEventType.TEXT_DELTA and self.text:
            self.is_speakable = True
        else:
            self.is_speakable = False


class CancellationToken:
    """Thread-safe and asyncio-friendly cancellation token scoped to a single turn."""

    def __init__(self, turn_id: str | None = None) -> None:
        self.turn_id: str = turn_id or uuid.uuid4().hex
        self._event = threading.Event()
        self._reason: str | None = None

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> str | None:
        return self._reason

    def cancel(self, reason: str = "user_cancelled") -> None:
        if not self._event.is_set():
            self._reason = reason
            self._event.set()

    def matches_turn(self, turn_id: str | None) -> bool:
        """Return True if *turn_id* belongs to this token and is still active."""
        return not self.is_cancelled and (turn_id is None or turn_id == self.turn_id)

    async def sleep_or_cancel(self, seconds: float) -> bool:
        """Sleep up to *seconds*, returning True early if cancelled."""
        if self.is_cancelled:
            return True
        if seconds <= 0:
            return self.is_cancelled
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._event.wait, seconds)


# Explicit turn pipeline state transitions (Section 9).
ALLOWED_STATE_TRANSITIONS: dict[TurnState, set[TurnState]] = {
    TurnState.IDLE: {
        TurnState.LISTENING,
        TurnState.RETRIEVING,
        TurnState.ADVISING,
        TurnState.GENERATING,
    },
    TurnState.LISTENING: {
        TurnState.TRANSCRIBING,
        TurnState.IDLE,
        TurnState.CANCELLED,
        TurnState.ERROR,
    },
    TurnState.TRANSCRIBING: {
        TurnState.RETRIEVING,
        TurnState.GENERATING,
        TurnState.IDLE,
        TurnState.CANCELLED,
        TurnState.ERROR,
    },
    TurnState.RETRIEVING: {
        TurnState.ADVISING,
        TurnState.GENERATING,
        TurnState.CANCELLED,
        TurnState.ERROR,
    },
    TurnState.ADVISING: {
        TurnState.GENERATING,
        TurnState.CANCELLED,
        TurnState.ERROR,
    },
    TurnState.GENERATING: {
        TurnState.SPEAKING,
        TurnState.IDLE,
        TurnState.CANCELLED,
        TurnState.ERROR,
    },
    TurnState.SPEAKING: {
        TurnState.IDLE,
        TurnState.CANCELLED,
        TurnState.ERROR,
    },
    TurnState.CANCELLED: {
        TurnState.IDLE,
    },
    TurnState.ERROR: {
        TurnState.IDLE,
    },
}


class InvalidStateTransitionError(RuntimeError):
    """Raised when attempting an illegal turn state machine transition."""


class TurnStateMachine:
    """Explicit state machine tracking a voice or text study turn."""

    def __init__(self) -> None:
        self._state: TurnState = TurnState.IDLE
        self._active_turn_id: str | None = None

    @property
    def state(self) -> TurnState:
        return self._state

    @property
    def active_turn_id(self) -> str | None:
        return self._active_turn_id

    def transition(self, next_state: TurnState, *, turn_id: str | None = None) -> TurnState:
        allowed = ALLOWED_STATE_TRANSITIONS.get(self._state, set())
        if next_state not in allowed:
            raise InvalidStateTransitionError(
                f"Cannot transition from {self._state.value!r} to {next_state.value!r}."
            )
        if self._state == TurnState.IDLE and next_state != TurnState.IDLE:
            self._active_turn_id = turn_id or uuid.uuid4().hex
        elif next_state == TurnState.IDLE:
            self._active_turn_id = None
        self._state = next_state
        return self._state

    def reset(self) -> None:
        self._state = TurnState.IDLE
        self._active_turn_id = None
