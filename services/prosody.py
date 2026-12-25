"""Lightweight tone-aware prosody planning and click-free audio polish for TTS clauses."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_EMPHATIC_PREFIXES = (
    "actually,",
    "careful,",
    "not quite",
    "important:",
    "remember,",
    "note:",
    "wait,",
    "hold on,",
)


@dataclass(slots=True)
class ProsodyPlan:
    speed: float
    pause_after_ms: int
    style_tag: str


def plan_clause_prosody(
    clause: str,
    *,
    base_speed: float = 1.0,
    enabled: bool = True,
) -> ProsodyPlan:
    """Compute bounded speech speed and inter-clause pause adjustments from text cues."""
    base = float(max(0.5, min(2.0, base_speed)))
    if not enabled:
        return ProsodyPlan(speed=round(base, 3), pause_after_ms=0, style_tag="neutral")

    text = (clause or "").strip()
    lower = text.lower()

    if text.endswith("?"):
        multiplier, pause_ms, tag = 0.98, 140, "question"
    elif text.endswith("!") or any(lower.startswith(prefix) for prefix in _EMPHATIC_PREFIXES):
        multiplier, pause_ms, tag = 0.96, 120, "emphatic"
    elif len(text) > 110:
        multiplier, pause_ms, tag = 1.03, 90, "long"
    else:
        multiplier, pause_ms, tag = 1.0, 80, "neutral"

    adjusted = base * multiplier
    # Clamp within ±8% of user's configured base speed and safe global bounds.
    low_bound = max(0.85, base * 0.92)
    high_bound = min(1.35, base * 1.08)
    clamped = max(low_bound, min(high_bound, adjusted))
    if base < 0.85 or base > 1.35:
        clamped = adjusted
    return ProsodyPlan(speed=round(clamped, 3), pause_after_ms=pause_ms, style_tag=tag)


def polish_tts_audio(
    samples: np.ndarray,
    sample_rate: int,
    *,
    fade_ms: float = 8.0,
    pause_after_ms: int = 0,
    trim_trailing_silence: bool = True,
    silence_threshold: float = 0.004,
    keep_trailing_ms: float = 35.0,
) -> np.ndarray:
    """Trim excess trailing silence, apply cosine fade-in/out to prevent clicks, and pad pause."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0 or sample_rate <= 0:
        return arr.copy()

    out = arr.copy()

    if trim_trailing_silence:
        loud_indices = np.flatnonzero(np.abs(out) > silence_threshold)
        if loud_indices.size > 0:
            keep_samples = max(0, int(round(sample_rate * (keep_trailing_ms / 1000.0))))
            trim_end = min(out.size, int(loud_indices[-1]) + 1 + keep_samples)
            out = out[:trim_end]

    fade_samples = int(round(sample_rate * (max(0.0, fade_ms) / 1000.0)))
    max_fade = out.size // 4
    fade_len = min(fade_samples, max_fade)
    if fade_len > 1:
        t = np.linspace(0.0, np.pi, num=fade_len, dtype=np.float32)
        fade_in = 0.5 * (1.0 - np.cos(t))
        fade_out = fade_in[::-1]
        out[:fade_len] *= fade_in
        out[-fade_len:] *= fade_out

    if pause_after_ms > 0:
        pad_samples = int(round(sample_rate * (pause_after_ms / 1000.0)))
        if pad_samples > 0:
            out = np.concatenate([out, np.zeros(pad_samples, dtype=np.float32)])

    return out.astype(np.float32, copy=False)
