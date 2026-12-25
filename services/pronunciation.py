"""Spoken-only pronunciation override helper (never mutates visible text or queries)."""

from __future__ import annotations

import re


def apply_pronunciation_overrides(spoken_text: str, overrides: dict[str, str]) -> str:
    """Apply case-insensitive word-boundary pronunciation substitutions for TTS only."""
    if not spoken_text or not overrides:
        return spoken_text
    cleaned_pairs = [
        (k.strip(), v.strip())
        for k, v in overrides.items()
        if k and v and k.strip() and v.strip()
    ]
    if not cleaned_pairs:
        return spoken_text

    # Longest keys first so multi-word phrases override single-word prefixes.
    cleaned_pairs.sort(key=lambda pair: len(pair[0]), reverse=True)
    result = spoken_text
    for display_text, spoken_override in cleaned_pairs:
        pattern = re.compile(rf"(?<!\w){re.escape(display_text)}(?!\w)", re.IGNORECASE)
        result = pattern.sub(spoken_override, result)
    return result
