"""Non-blocking audio capture (push-to-talk) and bounded playback queue.

Audio stays in memory by default (no raw WAV persistence unless explicitly opted in).
Provides clean resampling, silence/energy gating, immediate turn-scoped interruption,
and fake test doubles so tests run deterministically without microphone/speaker hardware.
"""

from __future__ import annotations

import queue
import threading
import time
import wave
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

try:
    import sounddevice as sd
except ImportError:  # pragma: no cover - optional fallback before M2 install
    sd = None  # type: ignore[assignment]


STT_TARGET_SAMPLE_RATE = 16_000


class AudioError(RuntimeError):
    """Recoverable audio device or stream error."""


@dataclass(slots=True)
class AudioDeviceInfo:
    index: int
    name: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: float


@dataclass(slots=True)
class CapturedAudio:
    samples: np.ndarray  # float32 mono
    sample_rate: int
    duration_seconds: float
    rms: float
    peak_rms: float = 0.0
    clipping_ratio: float = 0.0


def resample_mono_float32(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Resample 1-D mono float32 audio using linear interpolation."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0 or src_rate == dst_rate:
        return arr.copy()
    if src_rate <= 0 or dst_rate <= 0:
        raise ValueError(f"Invalid sample rates: src={src_rate}, dst={dst_rate}")
    dst_len = max(1, int(round(arr.size * (dst_rate / src_rate))))
    src_positions = np.linspace(0.0, arr.size - 1, num=dst_len, dtype=np.float64)
    src_indices = np.arange(arr.size, dtype=np.float64)
    return np.interp(src_positions, src_indices, arr).astype(np.float32)


def compute_rms(samples: np.ndarray) -> float:
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))


def compute_clipping_ratio(samples: np.ndarray, *, threshold: float = 0.98) -> float:
    """Return fraction of samples at or near full-scale amplitude (mic gain clipping)."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return 0.0
    clipped = int(np.count_nonzero(np.abs(arr) >= threshold))
    return float(clipped / arr.size)


def compute_peak_frame_rms(
    samples: np.ndarray,
    sample_rate: int,
    *,
    frame_ms: float = 30.0,
) -> float:
    """Return the maximum RMS energy over short frames so brief words aren't diluted by silence."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if sample_rate <= 0 or arr.size == 0:
        return 0.0
    frame_len = max(1, int(round(sample_rate * (frame_ms / 1000.0))))
    if arr.size <= frame_len:
        return compute_rms(arr)
    usable = (arr.size // frame_len) * frame_len
    frames = arr[:usable].reshape(-1, frame_len)
    frame_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    peak = float(np.max(frame_rms))
    if usable < arr.size:
        tail_rms = compute_rms(arr[usable:])
        if tail_rms > peak:
            peak = tail_rms
    return peak


def has_speech_energy(
    samples: np.ndarray,
    sample_rate: int,
    *,
    min_duration_seconds: float = 0.15,
    min_rms: float = 0.003,
) -> bool:
    """Return True if audio exceeds minimum duration and either clip or peak-frame RMS threshold."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if sample_rate <= 0 or arr.size == 0:
        return False
    duration = arr.size / float(sample_rate)
    if duration < min_duration_seconds:
        return False
    if compute_rms(arr) >= min_rms:
        return True
    return compute_peak_frame_rms(arr, sample_rate) >= max(min_rms * 1.5, 0.0045)


def normalize_speech_audio(
    samples: np.ndarray,
    *,
    target_peak: float = 0.7,
    min_peak: float = 0.004,
    max_gain: float = 12.0,
) -> np.ndarray:
    """Gently boost quiet speech clips toward target_peak without amplifying dead silence."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr.copy()
    peak = float(np.max(np.abs(arr)))
    if peak < min_peak or peak >= target_peak:
        return np.clip(arr, -1.0, 1.0).astype(np.float32, copy=False)
    gain = min(max_gain, target_peak / peak)
    return np.clip(arr * gain, -1.0, 1.0).astype(np.float32, copy=False)


def save_debug_wav(
    audio: CapturedAudio,
    directory: Path,
    *,
    tag: str = "capture",
) -> Path:
    """Write 16-bit PCM mono WAV inside *directory* (only called when save_raw_audio is True)."""
    directory.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_tag = "".join(ch if (ch.isalnum() or ch in {"-", "_"}) else "_" for ch in tag).strip("_") or "capture"
    dest = directory / f"voice_{ts}_{safe_tag}.wav"
    counter = 1
    while dest.exists():
        dest = directory / f"voice_{ts}_{safe_tag}_{counter}.wav"
        counter += 1

    clipped = np.clip(np.asarray(audio.samples, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype("<i2")
    with wave.open(str(dest), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(int(audio.sample_rate))
        wav_file.writeframes(pcm16.tobytes())
    return dest


def list_audio_devices() -> tuple[list[AudioDeviceInfo], list[AudioDeviceInfo]]:
    """Return (input_devices, output_devices), or empty lists if audio backend unavailable."""
    if sd is None:
        return [], []
    try:
        raw_devices = sd.query_devices()
    except Exception:
        return [], []

    inputs: list[AudioDeviceInfo] = []
    outputs: list[AudioDeviceInfo] = []
    for idx, dev in enumerate(raw_devices):
        info = AudioDeviceInfo(
            index=idx,
            name=str(dev.get("name", f"Device {idx}")),
            max_input_channels=int(dev.get("max_input_channels", 0)),
            max_output_channels=int(dev.get("max_output_channels", 0)),
            default_samplerate=float(dev.get("default_samplerate", 16000.0)),
        )
        if info.max_input_channels > 0:
            inputs.append(info)
        if info.max_output_channels > 0:
            outputs.append(info)
    return inputs, outputs


@runtime_checkable
class RecorderProtocol(Protocol):
    @property
    def is_recording(self) -> bool: ...

    def start(self, *, device: int | None = None) -> None: ...

    def stop(self) -> CapturedAudio: ...

    def cancel(self) -> None: ...


class SoundDeviceRecorder:
    """Push-to-talk mono audio recorder using non-blocking sounddevice callbacks."""

    def __init__(
        self,
        *,
        target_sample_rate: int = STT_TARGET_SAMPLE_RATE,
        max_seconds: float = 120.0,
        max_queue_chunks: int = 2048,
    ) -> None:
        self.target_sample_rate = target_sample_rate
        self.max_seconds = max_seconds
        self._max_queue_chunks = max_queue_chunks

        self._lock = threading.Lock()
        self._stream: Any | None = None
        self._device_sample_rate: int = target_sample_rate
        self._chunks: queue.Queue[np.ndarray] = queue.Queue(maxsize=max_queue_chunks)
        self._recording = False
        self._live_rms: float = 0.0
        self._started_at: float | None = None

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._recording

    @property
    def live_rms(self) -> float:
        return self._live_rms if self._recording else 0.0

    @property
    def recording_elapsed_seconds(self) -> float:
        with self._lock:
            if not self._recording or self._started_at is None:
                return 0.0
            return max(0.0, time.monotonic() - self._started_at)

    def start(self, *, device: int | None = None) -> None:
        if sd is None:
            raise AudioError("sounddevice is not installed. Install M2 voice dependencies first.")

        with self._lock:
            if self._recording:
                return
            self._drain_queue()
            self._live_rms = 0.0
            self._started_at = None
            try:
                dev_info = sd.query_devices(device, "input")
                native_rate = int(round(float(dev_info.get("default_samplerate", self.target_sample_rate))))
                if native_rate <= 0:
                    native_rate = self.target_sample_rate
                self._device_sample_rate = native_rate

                def _callback(indata: np.ndarray, _frames: int, _time_info: Any, _status: Any) -> None:
                    # Minimal non-blocking callback: copy mono float32 frame into bounded queue.
                    mono = indata[:, 0].copy() if indata.ndim > 1 else indata.copy()
                    frame = mono.astype(np.float32, copy=False)
                    self._live_rms = compute_rms(frame)
                    try:
                        self._chunks.put_nowait(frame)
                    except queue.Full:
                        pass

                stream = sd.InputStream(
                    samplerate=self._device_sample_rate,
                    channels=1,
                    dtype="float32",
                    device=device,
                    callback=_callback,
                )
                stream.start()
                self._stream = stream
                self._started_at = time.monotonic()
                self._recording = True
            except Exception as exc:
                self._stream = None
                self._recording = False
                self._live_rms = 0.0
                self._started_at = None
                raise AudioError(
                    f"Could not open microphone input (device={device}): {exc}"
                ) from exc

    def stop(self) -> CapturedAudio:
        with self._lock:
            stream = self._stream
            self._stream = None
            self._recording = False
            self._live_rms = 0.0
            self._started_at = None
            native_rate = self._device_sample_rate

        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

        collected: list[np.ndarray] = []
        while True:
            try:
                collected.append(self._chunks.get_nowait())
            except queue.Empty:
                break

        if not collected:
            empty = np.zeros(0, dtype=np.float32)
            return CapturedAudio(
                samples=empty,
                sample_rate=self.target_sample_rate,
                duration_seconds=0.0,
                rms=0.0,
                peak_rms=0.0,
            )

        raw = np.concatenate(collected).astype(np.float32, copy=False)
        max_samples = int(self.max_seconds * native_rate)
        if raw.size > max_samples:
            raw = raw[:max_samples]

        resampled = resample_mono_float32(raw, native_rate, self.target_sample_rate)
        duration = resampled.size / float(self.target_sample_rate)
        return CapturedAudio(
            samples=resampled,
            sample_rate=self.target_sample_rate,
            duration_seconds=round(duration, 3),
            rms=round(compute_rms(resampled), 6),
            peak_rms=round(compute_peak_frame_rms(resampled, self.target_sample_rate), 6),
            clipping_ratio=round(compute_clipping_ratio(resampled), 6),
        )

    def cancel(self) -> None:
        with self._lock:
            stream = self._stream
            self._stream = None
            self._recording = False
            self._live_rms = 0.0
            self._started_at = None
        if stream is not None:
            try:
                stream.abort()
                stream.close()
            except Exception:
                pass
        self._drain_queue()

    def _drain_queue(self) -> None:
        while True:
            try:
                self._chunks.get_nowait()
            except queue.Empty:
                break


@dataclass(slots=True)
class _PlaybackItem:
    turn_id: str
    samples: np.ndarray
    sample_rate: int
    on_started: Callable[[], None] | None = None


@runtime_checkable
class AudioPlayerProtocol(Protocol):
    def set_active_turn(self, turn_id: str) -> None: ...

    def enqueue(
        self,
        turn_id: str,
        samples: np.ndarray,
        sample_rate: int,
        *,
        on_started: Callable[[], None] | None = None,
    ) -> bool: ...

    def interrupt(self, turn_id: str | None = None) -> None: ...

    def wait_until_idle(self, timeout: float = 10.0) -> bool: ...

    def close(self) -> None: ...


class AudioPlaybackQueue:
    """Bounded ordered playback worker with immediate turn-scoped interruption."""

    def __init__(
        self,
        *,
        output_device: int | None = None,
        max_queue_size: int = 32,
        play_fn: Callable[[np.ndarray, int, int | None], None] | None = None,
        stop_fn: Callable[[], None] | None = None,
    ) -> None:
        self.output_device = output_device
        self._queue: queue.Queue[_PlaybackItem | None] = queue.Queue(maxsize=max_queue_size)
        self._play_fn = play_fn
        self._stop_fn = stop_fn

        self._lock = threading.Lock()
        self._active_turn_id: str | None = None
        self._cancelled_turns: set[str] = set()
        self._is_playing = False
        self._idle_event = threading.Event()
        self._idle_event.set()
        self._closed = False

        self._thread = threading.Thread(target=self._run, name="AudioPlaybackWorker", daemon=True)
        self._thread.start()

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._is_playing

    def set_output_device(self, device: int | None) -> None:
        with self._lock:
            self.output_device = device

    def set_active_turn(self, turn_id: str) -> None:
        with self._lock:
            self._active_turn_id = turn_id
            self._cancelled_turns.discard(turn_id)

    def enqueue(
        self,
        turn_id: str,
        samples: np.ndarray,
        sample_rate: int,
        *,
        on_started: Callable[[], None] | None = None,
    ) -> bool:
        with self._lock:
            if self._closed or turn_id in self._cancelled_turns:
                return False
            if self._active_turn_id is not None and turn_id != self._active_turn_id:
                return False
            self._idle_event.clear()

        item = _PlaybackItem(
            turn_id=turn_id,
            samples=np.asarray(samples, dtype=np.float32).reshape(-1),
            sample_rate=sample_rate,
            on_started=on_started,
        )
        try:
            self._queue.put(item, timeout=2.0)
            return True
        except queue.Full:
            return False

    def interrupt(self, turn_id: str | None = None) -> None:
        """Stop active playback immediately and clear all queued audio segments."""
        with self._lock:
            if turn_id is not None:
                self._cancelled_turns.add(turn_id)
                if self._active_turn_id == turn_id:
                    self._active_turn_id = None
            else:
                if self._active_turn_id is not None:
                    self._cancelled_turns.add(self._active_turn_id)
                self._active_turn_id = None

        while True:
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                break

        with self._lock:
            if not self._is_playing and self._queue.empty():
                self._idle_event.set()

        if self._stop_fn is not None:
            try:
                self._stop_fn()
            except Exception:
                pass
        elif sd is not None:
            try:
                sd.stop()
            except Exception:
                pass

    def wait_until_idle(self, timeout: float = 10.0) -> bool:
        return self._idle_event.wait(timeout=timeout)

    def close(self) -> None:
        self.interrupt()
        with self._lock:
            if self._closed:
                return
            self._closed = True
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _default_play(self, samples: np.ndarray, sample_rate: int, device: int | None) -> None:
        if sd is None or samples.size == 0:
            return
        try:
            dev_info = sd.query_devices(device, "output")
            device_rate = int(round(float(dev_info.get("default_samplerate", sample_rate))))
        except Exception:
            device_rate = sample_rate

        playback_audio = (
            resample_mono_float32(samples, sample_rate, device_rate)
            if device_rate > 0 and device_rate != sample_rate
            else samples
        )
        sd.play(playback_audio, samplerate=device_rate, device=device, blocking=True)

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                with self._lock:
                    stale = item.turn_id in self._cancelled_turns or (
                        self._active_turn_id is not None and item.turn_id != self._active_turn_id
                    )
                    device = self.output_device
                    if not stale:
                        self._is_playing = True
                if stale:
                    continue

                if item.on_started is not None:
                    try:
                        item.on_started()
                    except Exception:
                        pass

                play_callable = self._play_fn or self._default_play
                try:
                    play_callable(item.samples, item.sample_rate, device)
                except Exception:
                    pass
            finally:
                with self._lock:
                    self._is_playing = False
                    if self._queue.empty():
                        self._idle_event.set()
                self._queue.task_done()


class FakeAudioRecorder:
    """Deterministic recorder test double returning preloaded audio samples."""

    def __init__(self, audio: CapturedAudio | None = None) -> None:
        self._audio = audio or CapturedAudio(
            samples=np.full(STT_TARGET_SAMPLE_RATE, 0.1, dtype=np.float32),
            sample_rate=STT_TARGET_SAMPLE_RATE,
            duration_seconds=1.0,
            rms=0.1,
        )
        self._recording = False
        self._started_at: float | None = None
        self.start_count = 0
        self.cancel_count = 0

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def live_rms(self) -> float:
        return float(self._audio.rms) if self._recording else 0.0

    @property
    def recording_elapsed_seconds(self) -> float:
        if not self._recording or self._started_at is None:
            return 0.0
        return max(0.0, time.monotonic() - self._started_at)

    def set_next_audio(self, audio: CapturedAudio) -> None:
        self._audio = audio

    def start(self, *, device: int | None = None) -> None:
        self._recording = True
        self._started_at = time.monotonic()
        self.start_count += 1

    def stop(self) -> CapturedAudio:
        self._recording = False
        self._started_at = None
        return self._audio

    def cancel(self) -> None:
        self._recording = False
        self._started_at = None
        self.cancel_count += 1
