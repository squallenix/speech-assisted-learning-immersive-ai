"""Sentence and clause streaming buffer for natural, safe TTS playback.

Converts incremental local LLM text deltas into speakable clauses while:
- stripping fenced code blocks (kept visible in UI transcript, never read aloud)
- removing raw URLs, markdown symbols, and citation markers like [S1], [S2]
- avoiding false splits on abbreviations (e.g., i.e., Dr., vs., etc.) and decimals (3.14)
- emitting the first safe complete clause promptly so TTS overlaps LLM generation
"""

from __future__ import annotations

import re

from services.text_normalizer import normalize_for_speech

_ABBREVIATIONS = {
    "e.g.",
    "i.e.",
    "etc.",
    "vs.",
    "dr.",
    "mr.",
    "mrs.",
    "ms.",
    "prof.",
    "fig.",
    "eq.",
    "no.",
    "approx.",
    "ref.",
    "st.",
}

_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((?:https?://|file://)[^)]+\)")
_CITATION_TAG_RE = re.compile(r"\s*[\[(]S\d+(?:\s*,\s*S\d+)*[\])]")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_EMPHASIS_RE = re.compile(r"[*~]+")
_UNDERSCORE_EMPHASIS_RE = re.compile(r"(?<!\w)_+|_+(?!\w)")
_HEADING_PREFIX_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_BULLET_PREFIX_RE = re.compile(r"(?m)^\s*[-*+]\s+")
_WHITESPACE_RE = re.compile(r"\s+")


def sanitize_for_speech(text: str) -> str:
    """Clean markdown, LaTeX math, URLs, typography, and citation tags into natural spoken English."""
    cleaned = _MD_LINK_RE.sub(r"\1", text)
    cleaned = _URL_RE.sub("", cleaned)
    cleaned = _CITATION_TAG_RE.sub("", cleaned)
    cleaned = normalize_for_speech(cleaned)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _HEADING_PREFIX_RE.sub("", cleaned)
    cleaned = _BULLET_PREFIX_RE.sub("", cleaned)
    cleaned = _MD_EMPHASIS_RE.sub("", cleaned)
    cleaned = _UNDERSCORE_EMPHASIS_RE.sub("", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


class SpeakableClauseBuffer:
    """Incremental streaming buffer turning token deltas into speakable clauses."""

    def __init__(
        self,
        *,
        min_clause_chars: int = 18,
        soft_clause_break_chars: int = 120,
        hard_clause_break_chars: int = 220,
    ) -> None:
        self.min_clause_chars = min_clause_chars
        self.soft_clause_break_chars = soft_clause_break_chars
        self.hard_clause_break_chars = hard_clause_break_chars

        self._raw_pending: str = ""
        self._in_code_fence: bool = False

    def reset(self) -> None:
        self._raw_pending = ""
        self._in_code_fence = False

    def push(self, delta: str) -> list[str]:
        """Consume a streaming text delta and return any ready speakable clauses."""
        if not delta:
            return []

        self._raw_pending += delta
        emitted: list[str] = []

        # Strip fenced code blocks incrementally.
        while "```" in self._raw_pending:
            before, after = self._raw_pending.split("```", 1)
            if not self._in_code_fence:
                if before.strip():
                    emitted.extend(self._extract_clauses(before, flush_all=True))
                self._in_code_fence = True
                self._raw_pending = after
            else:
                self._in_code_fence = False
                self._raw_pending = after

        if self._in_code_fence:
            # Keep only trailing backticks in case closing fence is split across chunks.
            if self._raw_pending.endswith("``"):
                self._raw_pending = "``"
            elif self._raw_pending.endswith("`"):
                self._raw_pending = "`"
            else:
                self._raw_pending = ""
            return emitted

        # Hold back trailing 1-2 backticks so a split opening ``` fence is detected cleanly.
        held_back = ""
        if self._raw_pending.endswith("``"):
            held_back = "``"
            work = self._raw_pending[:-2]
        elif self._raw_pending.endswith("`"):
            held_back = "`"
            work = self._raw_pending[:-1]
        else:
            work = self._raw_pending

        ready, remainder = self._split_ready(work)
        emitted.extend(ready)
        self._raw_pending = remainder + held_back
        return emitted

    def flush(self) -> list[str]:
        """Flush any remaining buffered text at end-of-turn."""
        if self._in_code_fence:
            self.reset()
            return []
        remaining = self._raw_pending
        self.reset()
        return self._extract_clauses(remaining, flush_all=True)

    def _extract_clauses(self, text: str, *, flush_all: bool) -> list[str]:
        ready, remainder = self._split_ready(text)
        if flush_all and remainder.strip():
            cleaned = sanitize_for_speech(remainder)
            if cleaned:
                ready.append(cleaned)
        return ready

    def _is_safe_sentence_boundary(self, text: str, punct_idx: int) -> bool:
        ch = text[punct_idx]
        next_idx = punct_idx + 1
        if next_idx >= len(text):
            return False
        next_ch = text[next_idx]
        if next_ch not in {" ", "\n", "\r", "\t", '"', "'", ")"}:
            return False

        if ch == ".":
            prev_ch = text[punct_idx - 1] if punct_idx > 0 else ""
            after_ch = text[next_idx] if next_idx < len(text) else ""
            if prev_ch.isdigit() and after_ch.isdigit():
                return False
            prefix = text[: punct_idx + 1].rstrip()
            last_token = prefix.split()[-1].lower().lstrip("(\"'") if prefix.split() else ""
            if last_token in _ABBREVIATIONS:
                return False
            if len(last_token) == 2 and last_token[0].isalpha() and last_token[1] == ".":
                return False
        return True

    def _split_ready(self, text: str) -> tuple[list[str], str]:
        clauses: list[str] = []
        buf = text

        while buf:
            split_at: int | None = None

            # 1. Paragraph break (\n\n)
            para_idx = buf.find("\n\n")
            if para_idx != -1 and para_idx >= self.min_clause_chars:
                split_at = para_idx + 2

            # 2. Safe sentence-ending punctuation (. ! ?)
            if split_at is None:
                for idx, ch in enumerate(buf):
                    if ch in ".!?" and self._is_safe_sentence_boundary(buf, idx):
                        candidate = sanitize_for_speech(buf[: idx + 1])
                        if len(candidate) >= self.min_clause_chars:
                            split_at = idx + 1
                            break

            # 3. Soft clause boundary (, ; :) when buffer gets long
            if split_at is None and len(buf) >= self.soft_clause_break_chars:
                for idx in range(len(buf) - 1, self.min_clause_chars, -1):
                    if buf[idx] in ",;:" and (idx + 1 < len(buf) and buf[idx + 1] == " "):
                        split_at = idx + 1
                        break

            # 4. Hard space break if a very long clause has no punctuation
            if split_at is None and len(buf) >= self.hard_clause_break_chars:
                space_idx = buf.rfind(" ", self.min_clause_chars, self.hard_clause_break_chars)
                if space_idx != -1:
                    split_at = space_idx + 1

            if split_at is None:
                break

            segment = sanitize_for_speech(buf[:split_at])
            if segment:
                clauses.append(segment)
            buf = buf[split_at:].lstrip()

        return clauses, buf
