"""Local CPU speech-to-text (faster-whisper INT8) and offline test double.

Never silently downloads large model weights or sends audio off-device.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from core.events import CancellationToken
from services.audio import (
    CapturedAudio,
    compute_clipping_ratio,
    compute_peak_frame_rms,
    compute_rms,
    has_speech_energy,
    normalize_speech_audio,
)

_UNSET: Any = object()
from services.vad import (
    SileroOnnxVADDetector,
    VADDetectorProtocol,
    analyze_clip_vad,
)


class STTError(RuntimeError):
    """Recoverable local speech-to-text error."""


@dataclass(slots=True)
class STTResult:
    text: str
    duration_seconds: float
    stt_ms: float
    language: str = "en"
    backend: str = "none"
    is_empty: bool = True
    rms: float = 0.0
    peak_rms: float = 0.0
    clipping_ratio: float = 0.0
    vad_peak_prob: float | None = None
    vad_speech_ms: float | None = None
    vad_backend: str | None = None
    rejection_reason: str | None = None
    debug_wav_path: str | None = None
    raw_text: str | None = None
    entity_resolutions: list[str] = field(default_factory=list)

    def format_diagnostic_log(self) -> str:
        """Return a concise structured multi-line diagnostic string for logs and UI."""
        lines = [
            f"[Audio] Duration: {self.duration_seconds:.2f}s | "
            f"RMS: {self.rms:.4f} | Peak RMS: {self.peak_rms:.4f} | "
            f"Clip: {self.clipping_ratio * 100.0:.2f}%"
        ]
        if self.clipping_ratio >= 0.01:
            lines.append("[Audio] Warning: Microphone clipping detected — lower input gain.")
        if self.vad_backend is not None:
            prob_str = f"{self.vad_peak_prob:.2f}" if self.vad_peak_prob is not None else "n/a"
            speech_s = (self.vad_speech_ms / 1000.0) if self.vad_speech_ms is not None else 0.0
            lines.append(
                f"[VAD] Backend: {self.vad_backend} | "
                f"Peak confidence: {prob_str} | Speech duration: {speech_s:.2f}s"
            )
        lines.append(
            f"[STT] Backend: {self.backend} | Latency: {self.stt_ms:.0f} ms | "
            f'Transcript: "{self.text}"'
        )
        if self.entity_resolutions:
            lines.append(f"[Vocab] Resolved: {', '.join(self.entity_resolutions)}")
        accepted = not self.is_empty
        reason_suffix = f" (reason={self.rejection_reason})" if self.rejection_reason else ""
        lines.append(f"[STT] Accepted: {accepted}{reason_suffix}")
        if self.debug_wav_path:
            lines.append(f"[Audio] Debug WAV: {self.debug_wav_path}")
        return "\n".join(lines)


@runtime_checkable
class STTService(Protocol):
    @property
    def backend_name(self) -> str: ...

    def is_available(self) -> bool: ...

    def transcribe(
        self,
        audio: CapturedAudio,
        *,
        hotwords: str | None = None,
        cancel_token: CancellationToken | None = None,
    ) -> STTResult: ...


class FasterWhisperSTT:
    """Lazy CPU INT8 faster-whisper wrapper storing weights inside workspace `models/`."""

    def __init__(
        self,
        *,
        model_size: str = "base.en",
        compute_type: str = "int8",
        cpu_threads: int = 4,
        download_root: Path | str,
        local_files_only: bool = True,
        language: str | None = "en",
        hotwords: str = "",
        beam_size: int = 5,
        vad_detector: VADDetectorProtocol | None = None,
        vad_threshold: float = 0.35,
        vad_min_speech_ms: int = 150,
        min_rms: float = 0.003,
    ) -> None:
        self.model_size = model_size
        self.compute_type = compute_type
        self.cpu_threads = cpu_threads
        self.download_root = Path(download_root)
        self.local_files_only = local_files_only
        self.language = language
        self.hotwords = hotwords.strip()
        self.beam_size = beam_size
        self.vad_detector = vad_detector
        self.vad_threshold = vad_threshold
        self.vad_min_speech_ms = vad_min_speech_ms
        self.min_rms = min_rms
        self._model: Any | None = None

    @property
    def backend_name(self) -> str:
        return f"faster-whisper:{self.model_size} ({self.compute_type}, cpu)"

    def reconfigure(
        self,
        *,
        model_size: str | None = None,
        cpu_threads: int | None = None,
        language: Any = _UNSET,
        hotwords: str | None = None,
        vad_threshold: float | None = None,
        vad_min_speech_ms: int | None = None,
    ) -> None:
        if model_size is not None and model_size.strip() and model_size.strip() != self.model_size:
            self.model_size = model_size.strip()
            self._model = None
        if cpu_threads is not None and cpu_threads != self.cpu_threads:
            self.cpu_threads = cpu_threads
            self._model = None
        if language is not _UNSET:
            cleaned_lang = str(language or "").strip().lower()
            self.language = None if (not cleaned_lang or cleaned_lang == "auto") else cleaned_lang
        if hotwords is not None:
            self.hotwords = hotwords.strip()
        if vad_threshold is not None:
            self.vad_threshold = float(vad_threshold)
        if vad_min_speech_ms is not None:
            self.vad_min_speech_ms = int(vad_min_speech_ms)

    def has_local_weights(self) -> bool:
        """Return True if a faster-whisper model cache directory exists under download_root."""
        if not self.download_root.exists():
            return False
        direct = self.download_root / self.model_size
        if direct.is_dir() and any(direct.glob("*.bin")):
            return True
        slug = self.model_size.lower().replace("/", "--")
        for candidate in self.download_root.rglob("model.bin"):
            if slug in str(candidate.parent).lower():
                return True
        return False

    def is_available(self) -> bool:
        try:
            import faster_whisper  # noqa: F401
        except ImportError:
            return False
        return self.has_local_weights() or not self.local_files_only

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise STTError("faster-whisper is not installed. Install M2 voice dependencies.") from exc

        self.download_root.mkdir(parents=True, exist_ok=True)
        local_subdir = self.download_root / self.model_size
        model_arg = (
            str(local_subdir)
            if (local_subdir / "model.bin").is_file()
            else self.model_size
        )
        try:
            self._model = WhisperModel(
                model_arg,
                device="cpu",
                compute_type=self.compute_type,
                cpu_threads=self.cpu_threads,
                download_root=str(self.download_root),
                local_files_only=self.local_files_only,
            )
        except Exception as exc:
            raise STTError(
                f"Local Whisper model '{self.model_size}' is not available in {self.download_root}. "
                f"Download it explicitly with: python scripts/download_voice_models.py --stt {self.model_size} "
                f"(detail: {exc})"
            ) from exc
        return self._model

    def transcribe(
        self,
        audio: CapturedAudio,
        *,
        hotwords: str | None = None,
        cancel_token: CancellationToken | None = None,
    ) -> STTResult:
        rms = float(audio.rms) if audio.rms > 0 else compute_rms(audio.samples)
        peak_rms = (
            float(audio.peak_rms)
            if audio.peak_rms > 0
            else compute_peak_frame_rms(audio.samples, audio.sample_rate)
        )
        clipping_ratio = (
            float(audio.clipping_ratio)
            if audio.clipping_ratio > 0
            else compute_clipping_ratio(audio.samples)
        )

        if cancel_token is not None and cancel_token.is_cancelled:
            return STTResult(
                text="",
                duration_seconds=audio.duration_seconds,
                stt_ms=0.0,
                backend=self.backend_name,
                is_empty=True,
                rms=rms,
                peak_rms=peak_rms,
                rejection_reason="cancelled",
            )

        # Reject ultra-short clips (< 0.15 s) before running VAD or Whisper.
        if audio.duration_seconds < 0.15 or audio.samples.size == 0 or audio.sample_rate <= 0:
            return STTResult(
                text="",
                duration_seconds=audio.duration_seconds,
                stt_ms=0.0,
                backend=self.backend_name,
                is_empty=True,
                rms=rms,
                peak_rms=peak_rms,
                rejection_reason="too_short",
            )

        # Run optional VAD analysis (Silero ONNX v5/v6 when available) for diagnostics & gating.
        vad_peak_prob: float | None = None
        vad_speech_ms: float | None = None
        vad_backend: str | None = None
        vad_analysis = None
        if self.vad_detector is not None:
            try:
                vad_analysis = analyze_clip_vad(
                    self.vad_detector,
                    audio.samples,
                    sample_rate=audio.sample_rate,
                    threshold=self.vad_threshold,
                    min_speech_ms=self.vad_min_speech_ms,
                )
                vad_peak_prob = vad_analysis.peak_prob
                vad_speech_ms = vad_analysis.speech_duration_ms
                vad_backend = vad_analysis.backend
            except Exception:
                vad_analysis = None

        # Dead/muted mic check before invoking Whisper.
        if peak_rms < 0.001 and rms < 0.0005:
            return STTResult(
                text="",
                duration_seconds=audio.duration_seconds,
                stt_ms=0.0,
                backend=self.backend_name,
                is_empty=True,
                rms=rms,
                peak_rms=peak_rms,
                vad_peak_prob=vad_peak_prob,
                vad_speech_ms=vad_speech_ms,
                vad_backend=vad_backend,
                rejection_reason="silent_audio",
            )

        if isinstance(self.vad_detector, SileroOnnxVADDetector) and vad_analysis is not None:
            # Accept if Silero detects speech OR strong energy is present (prevents false drops).
            accepted_by_gate = vad_analysis.has_speech or has_speech_energy(
                audio.samples,
                audio.sample_rate,
                min_duration_seconds=0.15,
                min_rms=0.008,
            )
            reject_reason = "vad_no_speech"
        else:
            accepted_by_gate = has_speech_energy(
                audio.samples,
                audio.sample_rate,
                min_duration_seconds=0.15,
                min_rms=self.min_rms,
            )
            reject_reason = "silent_audio"

        if not accepted_by_gate:
            return STTResult(
                text="",
                duration_seconds=audio.duration_seconds,
                stt_ms=0.0,
                backend=self.backend_name,
                is_empty=True,
                rms=rms,
                peak_rms=peak_rms,
                vad_peak_prob=vad_peak_prob,
                vad_speech_ms=vad_speech_ms,
                vad_backend=vad_backend,
                rejection_reason=reject_reason,
            )

        model = self._ensure_model()
        normalized_samples = normalize_speech_audio(audio.samples)
        started = time.perf_counter()
        effective_hotwords = (hotwords if hotwords is not None else self.hotwords).strip() or None
        kwargs: dict[str, Any] = {
            "beam_size": self.beam_size,
            # Never double-filter inside Whisper; gating happens above via Silero/energy.
            "vad_filter": False,
            "task": "transcribe",
        }
        if self.language:
            kwargs["language"] = self.language
        if effective_hotwords:
            kwargs["hotwords"] = effective_hotwords

        try:
            segments, info = model.transcribe(normalized_samples, **kwargs)
            parts: list[str] = []
            for seg in segments:
                if cancel_token is not None and cancel_token.is_cancelled:
                    return STTResult(
                        text="",
                        duration_seconds=audio.duration_seconds,
                        stt_ms=round((time.perf_counter() - started) * 1000.0, 2),
                        backend=self.backend_name,
                        is_empty=True,
                        rms=rms,
                        peak_rms=peak_rms,
                        vad_peak_prob=vad_peak_prob,
                        vad_speech_ms=vad_speech_ms,
                        vad_backend=vad_backend,
                        rejection_reason="cancelled",
                    )
                seg_text = str(getattr(seg, "text", "")).strip()
                if seg_text:
                    parts.append(seg_text)
        except STTError:
            raise
        except Exception as exc:
            raise STTError(f"Transcription failed: {exc}") from exc

        # Never reject valid short utterances ("Yes", "No", "Stop", "Continue") by word count.
        text = " ".join(parts).strip()
        stt_ms = round((time.perf_counter() - started) * 1000.0, 2)
        detected_lang = str(getattr(info, "language", self.language or "en") or "en")
        return STTResult(
            text=text,
            duration_seconds=audio.duration_seconds,
            stt_ms=stt_ms,
            language=detected_lang,
            backend=self.backend_name,
            is_empty=not bool(text),
            rms=rms,
            peak_rms=peak_rms,
            clipping_ratio=clipping_ratio,
            vad_peak_prob=vad_peak_prob,
            vad_speech_ms=vad_speech_ms,
            vad_backend=vad_backend,
            rejection_reason=None if text else "empty_transcript",
        )


class FakeSTTService:
    """Deterministic STT test double for offline tests and `--fake` demo mode."""

    def __init__(
        self,
        transcript: str = "Checkpointing stores graph execution state using a thread ID, right?",
        *,
        respect_energy_gate: bool = True,
        simulated_latency_ms: float = 12.0,
    ) -> None:
        self._transcript = transcript
        self._respect_energy_gate = respect_energy_gate
        self._simulated_latency_ms = simulated_latency_ms
        self.call_count = 0
        self.last_hotwords: str | None = None

    @property
    def backend_name(self) -> str:
        return "fake-stt"

    def set_next_transcript(self, text: str) -> None:
        self._transcript = text

    def is_available(self) -> bool:
        return True

    def transcribe(
        self,
        audio: CapturedAudio,
        *,
        hotwords: str | None = None,
        cancel_token: CancellationToken | None = None,
    ) -> STTResult:
        self.last_hotwords = hotwords
        rms = float(audio.rms) if audio.rms > 0 else compute_rms(audio.samples)
        peak_rms = (
            float(audio.peak_rms)
            if audio.peak_rms > 0
            else compute_peak_frame_rms(audio.samples, audio.sample_rate)
        )
        clipping_ratio = (
            float(audio.clipping_ratio)
            if audio.clipping_ratio > 0
            else compute_clipping_ratio(audio.samples)
        )
        if cancel_token is not None and cancel_token.is_cancelled:
            return STTResult(
                text="",
                duration_seconds=audio.duration_seconds,
                stt_ms=0.0,
                backend=self.backend_name,
                is_empty=True,
                rms=rms,
                peak_rms=peak_rms,
                rejection_reason="cancelled",
            )
        if self._respect_energy_gate and not has_speech_energy(audio.samples, audio.sample_rate):
            return STTResult(
                text="",
                duration_seconds=audio.duration_seconds,
                stt_ms=0.0,
                backend=self.backend_name,
                is_empty=True,
                rms=rms,
                peak_rms=peak_rms,
                rejection_reason="silent_audio",
            )
        self.call_count += 1
        cleaned = self._transcript.strip()
        return STTResult(
            text=cleaned,
            duration_seconds=audio.duration_seconds,
            stt_ms=self._simulated_latency_ms,
            language="en",
            backend=self.backend_name,
            is_empty=not bool(cleaned),
            rms=rms,
            peak_rms=peak_rms,
            clipping_ratio=(
                float(audio.clipping_ratio)
                if audio.clipping_ratio > 0
                else compute_clipping_ratio(audio.samples)
            ),
            rejection_reason=None if cleaned else "empty_transcript",
        )
