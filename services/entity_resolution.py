"""Conservative alias and fuzzy entity resolution against user-confirmed vocabulary."""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Any

try:
    from rapidfuzz import fuzz as _rapidfuzz
except ImportError:  # pragma: no cover - optional acceleration
    _rapidfuzz = None


def _similarity(a: str, b: str) -> float:
    a_low = a.lower()
    b_low = b.lower()
    if a_low == b_low:
        return 1.0
    if _rapidfuzz is not None:
        return float(_rapidfuzz.ratio(a_low, b_low)) / 100.0
    return difflib.SequenceMatcher(None, a_low, b_low).ratio()


@dataclass(slots=True)
class EntityMatch:
    matched_text: str
    canonical_name: str
    score: float
    method: str  # "alias" | "fuzzy"


@dataclass(slots=True)
class EntityResolutionResult:
    raw_text: str
    resolved_text: str
    matches: list[EntityMatch] = field(default_factory=list)


_WORD_SPAN_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9'-]*\b")


def resolve_transcript_entities(
    text: str,
    entities: list[dict[str, Any]],
    *,
    fuzzy_threshold: float = 0.88,
) -> EntityResolutionResult:
    """Resolve confirmed aliases and high-confidence typos while preserving raw_text."""
    raw = text or ""
    if not raw.strip() or not entities:
        return EntityResolutionResult(raw_text=raw, resolved_text=raw)

    resolved = raw
    matches: list[EntityMatch] = []

    # Pass 1: exact case-insensitive whole-word aliases (longest first).
    alias_pairs: list[tuple[str, str]] = []
    canonical_single_words: list[str] = []
    for entity in entities:
        canonical = str(entity.get("canonical_name") or "").strip()
        if not canonical:
            continue
        if " " not in canonical and len(canonical) >= 4:
            canonical_single_words.append(canonical)
        for raw_alias in entity.get("aliases") or []:
            alias = str(raw_alias).strip()
            if alias and alias.lower() != canonical.lower():
                alias_pairs.append((alias, canonical))

    alias_pairs.sort(key=lambda pair: len(pair[0]), reverse=True)
    for alias, canonical in alias_pairs:
        pattern = re.compile(rf"(?<!\w){re.escape(alias)}(?!\w)", re.IGNORECASE)

        def _replace_alias(m: re.Match[str], _canon: str = canonical) -> str:
            matches.append(
                EntityMatch(
                    matched_text=m.group(0),
                    canonical_name=_canon,
                    score=1.0,
                    method="alias",
                )
            )
            return _canon

        resolved = pattern.sub(_replace_alias, resolved)

    # Pass 2: conservative exact-casing normalization + fuzzy single-word matching (length >= 4, same initial char).
    if canonical_single_words:
        canon_by_lower = {c.lower(): c for c in canonical_single_words}
        replacements: list[tuple[int, int, str, EntityMatch]] = []
        for m in _WORD_SPAN_RE.finditer(resolved):
            token = m.group(0)
            low_tok = token.lower()
            if len(token) < 4:
                continue
            if low_tok in canon_by_lower:
                canon = canon_by_lower[low_tok]
                if token != canon:
                    replacements.append(
                        (
                            m.start(),
                            m.end(),
                            canon,
                            EntityMatch(
                                matched_text=token,
                                canonical_name=canon,
                                score=1.0,
                                method="alias",
                            ),
                        )
                    )
                continue
            best_canon: str | None = None
            best_score = 0.0
            for canon in canonical_single_words:
                if canon[0].lower() != token[0].lower():
                    continue
                if abs(len(canon) - len(token)) > 2:
                    continue
                score = _similarity(token, canon)
                if score >= fuzzy_threshold and score > best_score:
                    best_score = score
                    best_canon = canon
            if best_canon is not None:
                replacements.append(
                    (
                        m.start(),
                        m.end(),
                        best_canon,
                        EntityMatch(
                            matched_text=token,
                            canonical_name=best_canon,
                            score=round(best_score, 3),
                            method="fuzzy",
                        ),
                    )
                )

        for start, end, canon, match in reversed(replacements):
            resolved = resolved[:start] + canon + resolved[end:]
            matches.append(match)

    return EntityResolutionResult(
        raw_text=raw,
        resolved_text=resolved,
        matches=matches,
    )
