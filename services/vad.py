"""Voice activity detection (VAD) using Silero ONNX (v5/v6) or Energy fallback.

Uses `models/silero-vad/silero_vad.onnx` when present, otherwise reuses the
bundled `silero_vad_v6.onnx` shipped inside `faster-whisper` (zero downloads),
falling back to a NumPy RMS detector if ONNX Runtime or weights are unavailable.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from services.audio import compute_rms

SILERO_WINDOW_SAMPLES_16K = 512
SILERO_V6_CONTEXT_SAMPLES = 64


class VADState(StrEnum):
    SILENCE = "silence"
    SPEECH = "speech"
    TRAILING_SILENCE = "trailing_silence"
    ENDPOINT = "endpoint"


@dataclass(slots=True)
class VADFrameDecision:
    state: VADState
    speech_prob: float
    speech_started: bool
    endpoint_reached: bool


@dataclass(slots=True)
class VADClipAnalysis:
    backend: str
    peak_prob: float
    speech_duration_ms: float
    has_speech: bool
    segments: list[tuple[int, int]] = field(default_factory=list)


@runtime_checkable
class VADDetectorProtocol(Protocol):
    @property
    def backend_name(self) -> str: ...

    def speech_probability(self, frame_16k: np.ndarray) -> float: ...

    def reset(self) -> None: ...


class EnergyVADDetector:
    """Lightweight zero-download CPU RMS detector returning calibrated [0, 1] speech probabilities."""

    def __init__(self, *, noise_floor_rms: float = 0.008, speech_rms: float = 0.035) -> None:
        self.noise_floor_rms = noise_floor_rms
        self.speech_rms = max(noise_floor_rms + 1e-4, speech_rms)

    @property
    def backend_name(self) -> str:
        return "energy-vad (cpu)"

    def speech_probability(self, frame_16k: np.ndarray) -> float:
        rms = compute_rms(frame_16k)
        if rms <= self.noise_floor_rms:
            return 0.0
        scaled = (rms - self.noise_floor_rms) / (self.speech_rms - self.noise_floor_rms)
        return float(max(0.0, min(1.0, scaled)))

    def reset(self) -> None:
        pass


def find_bundled_silero_vad_path() -> Path | None:
    """Return path to `silero_vad_v6.onnx` bundled inside faster-whisper assets, if installed."""
    try:
        from faster_whisper.utils import get_assets_path
    except ImportError:
        return None
    candidate = Path(get_assets_path()) / "silero_vad_v6.onnx"
    return candidate if candidate.is_file() else None


class SileroOnnxVADDetector:
    """CPU ONNX Silero VAD detector supporting both v5 (`state`, `sr`) and v6 (`h`, `c`) schemas."""

    def __init__(self, model_path: Path | str, *, sample_rate: int = 16_000) -> None:
        self.model_path = Path(model_path)
        self.sample_rate = sample_rate
        self._session: Any | None = None
        self._schema: str | None = None  # "v6" or "v5"
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, SILERO_V6_CONTEXT_SAMPLES), dtype=np.float32)

    @property
    def backend_name(self) -> str:
        version = f"-{self._schema}" if self._schema else ""
        return f"silero-vad-onnx{version} (cpu)"

    def is_available(self) -> bool:
        if not self.model_path.is_file():
            return False
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            return False
        return True

    def _ensure_session(self) -> Any:
        if self._session is not None:
            return self._session
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Silero VAD ONNX model not found at {self.model_path}")
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.log_severity_level = 4

        session = ort.InferenceSession(
            str(self.model_path),
            providers=["CPUExecutionProvider"],
            sess_options=opts,
        )
        input_names = {inp.name for inp in session.get_inputs()}
        if {"h", "c"}.issubset(input_names):
            self._schema = "v6"
        else:
            self._schema = "v5"
        self._session = session
        return self._session

    def _run_chunk(self, chunk_512: np.ndarray) -> float:
        session = self._ensure_session()
        arr = np.asarray(chunk_512, dtype=np.float32).reshape(1, -1)
        if arr.shape[1] < SILERO_WINDOW_SAMPLES_16K:
            arr = np.pad(arr, ((0, 0), (0, SILERO_WINDOW_SAMPLES_16K - arr.shape[1])))
        elif arr.shape[1] > SILERO_WINDOW_SAMPLES_16K:
            arr = arr[:, :SILERO_WINDOW_SAMPLES_16K]

        if self._schema == "v6":
            model_input = np.concatenate([self._context, arr], axis=1)
            self._context = arr[:, -SILERO_V6_CONTEXT_SAMPLES:].copy()
            out, new_h, new_c = session.run(
                None,
                {"input": model_input, "h": self._h, "c": self._c},
            )
            self._h = new_h
            self._c = new_c
            return float(np.asarray(out).reshape(-1)[0])

        out, new_state = session.run(
            None,
            {
                "input": arr,
                "state": self._state,
                "sr": np.array(self.sample_rate, dtype=np.int64),
            },
        )
        self._state = new_state
        return float(np.asarray(out).reshape(-1)[0])

    def speech_probability(self, frame_16k: np.ndarray) -> float:
        arr = np.asarray(frame_16k, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return 0.0
        self._ensure_session()
        max_prob = 0.0
        for offset in range(0, arr.size, SILERO_WINDOW_SAMPLES_16K):
            chunk = arr[offset : offset + SILERO_WINDOW_SAMPLES_16K]
            prob = self._run_chunk(chunk)
            if prob > max_prob:
                max_prob = prob
        return float(max_prob)

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, SILERO_V6_CONTEXT_SAMPLES), dtype=np.float32)


def analyze_clip_vad(
    detector: VADDetectorProtocol,
    samples_16k: np.ndarray,
    *,
    sample_rate: int = 16_000,
    threshold: float = 0.35,
    min_speech_ms: int = 150,
    speech_pad_ms: int = 300,
) -> VADClipAnalysis:
    """Analyze a complete 16 kHz mono clip in 512-sample (32 ms) windows without leaking state."""
    arr = np.asarray(samples_16k, dtype=np.float32).reshape(-1)
    if sample_rate <= 0 or arr.size == 0:
        return VADClipAnalysis(
            backend=detector.backend_name,
            peak_prob=0.0,
            speech_duration_ms=0.0,
            has_speech=False,
            segments=[],
        )

    window_samples = SILERO_WINDOW_SAMPLES_16K
    window_ms = (window_samples / float(sample_rate)) * 1000.0
    pad_samples = max(0, int(round(sample_rate * (speech_pad_ms / 1000.0))))

    probs: list[float] = []
    detector.reset()
    try:
        for offset in range(0, arr.size, window_samples):
            chunk = arr[offset : offset + window_samples]
            if chunk.size < window_samples:
                chunk = np.pad(chunk, (0, window_samples - chunk.size))
            probs.append(float(detector.speech_probability(chunk)))
    finally:
        detector.reset()

    if not probs:
        return VADClipAnalysis(
            backend=detector.backend_name,
            peak_prob=0.0,
            speech_duration_ms=0.0,
            has_speech=False,
            segments=[],
        )

    peak_prob = max(probs)
    voiced_count = sum(1 for p in probs if p >= threshold)
    speech_duration_ms = voiced_count * window_ms

    # Group contiguous voiced windows into padded (start, end) sample spans.
    raw_spans: list[tuple[int, int]] = []
    in_span = False
    span_start = 0
    for idx, prob in enumerate(probs):
        if prob >= threshold and not in_span:
            in_span = True
            span_start = idx * window_samples
        elif prob < threshold and in_span:
            in_span = False
            raw_spans.append((span_start, min(arr.size, idx * window_samples)))
    if in_span:
        raw_spans.append((span_start, arr.size))

    padded_segments: list[tuple[int, int]] = []
    for start, end in raw_spans:
        p_start = max(0, start - pad_samples)
        p_end = min(arr.size, end + pad_samples)
        if padded_segments and p_start <= padded_segments[-1][1]:
            padded_segments[-1] = (padded_segments[-1][0], max(padded_segments[-1][1], p_end))
        else:
            padded_segments.append((p_start, p_end))

    has_speech = (peak_prob >= threshold) and (speech_duration_ms >= float(min_speech_ms))
    return VADClipAnalysis(
        backend=detector.backend_name,
        peak_prob=round(peak_prob, 4),
        speech_duration_ms=round(speech_duration_ms, 1),
        has_speech=has_speech,
        segments=padded_segments,
    )


def create_vad_detector(
    model_path: Path | None = None,
    *,
    allow_bundled_silero: bool = True,
) -> VADDetectorProtocol:
    """Return Silero ONNX detector (custom path, then bundled v6), else EnergyVADDetector."""
    if model_path is not None:
        silero = SileroOnnxVADDetector(model_path)
        if silero.is_available():
            return silero
    if allow_bundled_silero:
        bundled = find_bundled_silero_vad_path()
        if bundled is not None:
            silero_bundled = SileroOnnxVADDetector(bundled)
            if silero_bundled.is_available():
                return silero_bundled
    return EnergyVADDetector()


class VADEndpointTracker:
    """Stateful frame tracker ignoring short noise blips, buffering pre-roll, and detecting endpoint."""

    def __init__(
        self,
        detector: VADDetectorProtocol,
        *,
        sample_rate: int = 16_000,
        speech_threshold: float = 0.5,
        min_speech_ms: int = 250,
        silence_endpoint_ms: int = 700,
        pre_roll_ms: int = 300,
        speech_pad_ms: int = 300,
        adaptive_silence: bool = False,
        max_utterance_ms: int = 30_000,
    ) -> None:
        self.detector = detector
        self.sample_rate = sample_rate
        self.speech_threshold = speech_threshold
        self.min_speech_ms = min_speech_ms
        self.silence_endpoint_ms = silence_endpoint_ms
        self.pre_roll_ms = max(0, pre_roll_ms)
        self.speech_pad_ms = max(0, speech_pad_ms)
        self.adaptive_silence = adaptive_silence
        self.max_utterance_ms = max(1000, int(max_utterance_ms))

        self._state: VADState = VADState.SILENCE
        self._speech_accum_ms: float = 0.0
        self._silence_accum_ms: float = 0.0
        self._utterance_ms: float = 0.0
        self._pre_roll: deque[np.ndarray] = deque()
        self._pre_roll_samples: int = 0
        self._onset_frames: list[np.ndarray] = []

    def _effective_silence_endpoint_ms(self) -> float:
        if not self.adaptive_silence:
            return float(self.silence_endpoint_ms)
        if self._utterance_ms < 1200.0:
            return float(self.silence_endpoint_ms) * 1.25
        if self._utterance_ms > 4000.0:
            return float(self.silence_endpoint_ms) * 0.85
        return float(self.silence_endpoint_ms)

    @property
    def state(self) -> VADState:
        return self._state

    def _max_pre_roll_samples(self) -> int:
        return max(0, int(round(self.sample_rate * (self.pre_roll_ms / 1000.0))))

    def _push_pre_roll(self, frame: np.ndarray) -> None:
        cap = self._max_pre_roll_samples()
        if cap <= 0 or frame.size == 0:
            return
        copy = frame.copy()
        self._pre_roll.append(copy)
        self._pre_roll_samples += copy.size
        while self._pre_roll_samples > cap and self._pre_roll:
            excess = self._pre_roll_samples - cap
            head = self._pre_roll[0]
            if head.size <= excess:
                self._pre_roll.popleft()
                self._pre_roll_samples -= head.size
            else:
                self._pre_roll[0] = head[excess:]
                self._pre_roll_samples -= excess

    def drain_pre_roll(self) -> np.ndarray:
        """Return buffered pre-roll + onset audio as mono float32 and clear the buffer."""
        chunks = list(self._pre_roll) + list(self._onset_frames)
        self._pre_roll.clear()
        self._pre_roll_samples = 0
        self._onset_frames.clear()
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(chunks).astype(np.float32, copy=False)

    def reset(self) -> None:
        self._state = VADState.SILENCE
        self._speech_accum_ms = 0.0
        self._silence_accum_ms = 0.0
        self._utterance_ms = 0.0
        self._pre_roll.clear()
        self._pre_roll_samples = 0
        self._onset_frames.clear()
        self.detector.reset()

    def process_frame(self, frame_16k: np.ndarray) -> VADFrameDecision:
        arr = np.asarray(frame_16k, dtype=np.float32).reshape(-1)
        frame_ms = (arr.size / float(self.sample_rate)) * 1000.0 if self.sample_rate > 0 else 0.0
        prob = float(self.detector.speech_probability(arr))
        is_voiced = prob >= self.speech_threshold

        speech_started = False
        endpoint_reached = False

        if self._state in {VADState.SILENCE, VADState.ENDPOINT}:
            if is_voiced:
                self._onset_frames.append(arr.copy())
                self._speech_accum_ms += frame_ms
                if self._speech_accum_ms >= self.min_speech_ms:
                    self._state = VADState.SPEECH
                    self._silence_accum_ms = 0.0
                    self._utterance_ms = self._speech_accum_ms
                    speech_started = True
            else:
                if self._onset_frames:
                    for onset in self._onset_frames:
                        self._push_pre_roll(onset)
                    self._onset_frames.clear()
                self._push_pre_roll(arr)
                self._speech_accum_ms = 0.0
                self._utterance_ms = 0.0
                self._state = VADState.SILENCE
        elif self._state == VADState.SPEECH:
            self._utterance_ms += frame_ms
            if self._utterance_ms >= self.max_utterance_ms:
                self._state = VADState.ENDPOINT
                self._speech_accum_ms = 0.0
                self._silence_accum_ms = 0.0
                self._utterance_ms = 0.0
                endpoint_reached = True
            elif is_voiced:
                self._silence_accum_ms = 0.0
            else:
                self._silence_accum_ms = frame_ms
                if self._silence_accum_ms >= self._effective_silence_endpoint_ms():
                    self._state = VADState.ENDPOINT
                    self._speech_accum_ms = 0.0
                    self._utterance_ms = 0.0
                    endpoint_reached = True
                else:
                    self._state = VADState.TRAILING_SILENCE
        elif self._state == VADState.TRAILING_SILENCE:
            self._utterance_ms += frame_ms
            if self._utterance_ms >= self.max_utterance_ms:
                self._state = VADState.ENDPOINT
                self._speech_accum_ms = 0.0
                self._silence_accum_ms = 0.0
                self._utterance_ms = 0.0
                endpoint_reached = True
            elif is_voiced:
                self._state = VADState.SPEECH
                self._silence_accum_ms = 0.0
            else:
                self._silence_accum_ms += frame_ms
                if self._silence_accum_ms >= self._effective_silence_endpoint_ms():
                    self._state = VADState.ENDPOINT
                    self._speech_accum_ms = 0.0
                    self._utterance_ms = 0.0
                    endpoint_reached = True

        return VADFrameDecision(
            state=self._state,
            speech_prob=round(prob, 4),
            speech_started=speech_started,
            endpoint_reached=endpoint_reached,
        )
