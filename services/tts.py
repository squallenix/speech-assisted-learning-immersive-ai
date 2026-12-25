"""Local CPU text-to-speech (Kokoro ONNX + Windows SAPI offline fallback) and test double.

All model weights are read strictly from workspace `models/kokoro/`, and any
temporary WAV file created by Windows SAPI lives under workspace `.cache/tmp/`
and is deleted immediately after loading samples into memory.
"""

from __future__ import annotations

import base64
import platform
import subprocess
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

from core.events import CancellationToken

KOKORO_MODEL_FILENAME = "kokoro-v1.0.onnx"
KOKORO_VOICES_FILENAME = "voices-v1.0.bin"

DEFAULT_KOKORO_VOICES: tuple[str, ...] = (
    "af_heart",
    "af_bella",
    "af_nicole",
    "af_sarah",
    "am_adam",
    "am_michael",
    "am_fenrir",
    "bm_george",
)

_KOKORO_LANG_LABELS: dict[str, str] = {
    "a": "US",
    "b": "UK",
    "e": "Spanish",
    "f": "French",
    "h": "Hindi",
    "i": "Italian",
    "j": "Japanese",
    "p": "Portuguese",
    "z": "Chinese",
}

_KOKORO_GENDER_LABELS: dict[str, str] = {
    "f": "Female",
    "m": "Male",
}


def list_kokoro_voices(models_dir: Path | str) -> list[str]:
    """Return available Kokoro voice IDs from `voices-v1.0.bin` (English voices sorted first)."""
    voices_path = Path(models_dir) / KOKORO_VOICES_FILENAME
    if not voices_path.is_file():
        return list(DEFAULT_KOKORO_VOICES)
    try:
        with np.load(str(voices_path)) as archive:
            names = [str(k).strip() for k in archive.files if str(k).strip()]
    except Exception:
        return list(DEFAULT_KOKORO_VOICES)
    if not names:
        return list(DEFAULT_KOKORO_VOICES)

    def _sort_key(voice_id: str) -> tuple[int, str]:
        if voice_id == "af_heart":
            return (0, voice_id)
        if voice_id.startswith(("af_", "am_")):
            return (1, voice_id)
        if voice_id.startswith(("bf_", "bm_")):
            return (2, voice_id)
        return (3, voice_id)

    return sorted(set(names), key=_sort_key)


def format_kokoro_voice_label(voice_id: str) -> str:
    """Format a Kokoro voice ID such as `af_heart` into a readable dropdown label."""
    cleaned = (voice_id or "").strip()
    if len(cleaned) >= 4 and cleaned[2] == "_":
        lang = _KOKORO_LANG_LABELS.get(cleaned[0].lower())
        gender = _KOKORO_GENDER_LABELS.get(cleaned[1].lower())
        name = cleaned[3:].replace("_", " ").title()
        if lang and gender:
            return f"{cleaned} — {lang} {gender} ({name})"
    return cleaned


class TTSError(RuntimeError):
    """Recoverable local text-to-speech error."""


@dataclass(slots=True)
class SynthesizedAudio:
    samples: np.ndarray  # float32 mono
    sample_rate: int
    duration_seconds: float
    backend: str


@runtime_checkable
class TTSService(Protocol):
    @property
    def backend_name(self) -> str: ...

    def is_available(self) -> bool: ...

    def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float | None = None,
        cancel_token: CancellationToken | None = None,
    ) -> SynthesizedAudio | None: ...


class KokoroONNXTTS:
    """Lazy CPU Kokoro ONNX synthesizer reading weights from workspace `models/kokoro/`."""

    def __init__(
        self,
        *,
        models_dir: Path | str,
        default_voice: str = "af_heart",
        default_speed: float = 1.0,
        lang: str = "en-us",
    ) -> None:
        self.models_dir = Path(models_dir)
        self.default_voice = default_voice
        self.default_speed = default_speed
        self.lang = lang
        self._engine: Any | None = None

    @property
    def model_path(self) -> Path:
        return self.models_dir / KOKORO_MODEL_FILENAME

    @property
    def voices_path(self) -> Path:
        return self.models_dir / KOKORO_VOICES_FILENAME

    @property
    def backend_name(self) -> str:
        return f"kokoro-onnx ({self.default_voice})"

    def has_local_weights(self) -> bool:
        return self.model_path.is_file() and self.voices_path.is_file()

    def is_available(self) -> bool:
        try:
            import kokoro_onnx  # noqa: F401
        except ImportError:
            return False
        return self.has_local_weights()

    def _ensure_engine(self) -> Any:
        if self._engine is not None:
            return self._engine
        if not self.has_local_weights():
            raise TTSError(
                f"Kokoro ONNX model files missing in {self.models_dir}. "
                "Download explicitly with: python scripts/download_voice_models.py --kokoro"
            )
        try:
            from kokoro_onnx import Kokoro
        except ImportError as exc:
            raise TTSError("kokoro-onnx is not installed. Install M2 voice dependencies.") from exc

        try:
            self._engine = Kokoro(str(self.model_path), str(self.voices_path))
        except Exception as exc:
            raise TTSError(f"Failed to load Kokoro ONNX engine: {exc}") from exc
        return self._engine

    def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float | None = None,
        cancel_token: CancellationToken | None = None,
    ) -> SynthesizedAudio | None:
        cleaned = text.strip()
        if not cleaned or (cancel_token is not None and cancel_token.is_cancelled):
            return None

        engine = self._ensure_engine()
        chosen_voice = (voice or self.default_voice).strip() or "af_heart"
        chosen_speed = float(speed if speed is not None else self.default_speed)
        try:
            samples, sample_rate = engine.create(
                cleaned,
                voice=chosen_voice,
                speed=chosen_speed,
                lang=self.lang,
            )
        except Exception as exc:
            raise TTSError(f"Kokoro synthesis failed: {exc}") from exc

        if cancel_token is not None and cancel_token.is_cancelled:
            return None

        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        sr = int(sample_rate)
        duration = round(arr.size / float(sr), 3) if sr > 0 else 0.0
        return SynthesizedAudio(
            samples=arr,
            sample_rate=sr,
            duration_seconds=duration,
            backend=f"kokoro-onnx ({chosen_voice})",
        )


def _speed_to_sapi_rate(speed: float) -> int:
    """Map multiplier speed (0.5..2.0) to Windows SAPI Rate (-5..+5)."""
    clamped = max(0.5, min(2.0, speed))
    if clamped >= 1.0:
        return int(round((clamped - 1.0) * 5.0))
    return int(round((clamped - 1.0) * 10.0))


def _read_wav_as_mono_float32(wav_path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        raw_bytes = wf.readframes(wf.getnframes())

    if sample_width == 2:
        data = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 1:
        data = (np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sample_width == 4:
        data = np.frombuffer(raw_bytes, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise TTSError(f"Unsupported WAV sample width from SAPI: {sample_width} bytes")

    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data.reshape(-1), int(sample_rate)


class WindowsSapiTTS:
    """Offline Windows System.Speech fallback writing temp WAV strictly inside workspace `.cache/tmp/`."""

    def __init__(
        self,
        *,
        temp_dir: Path | str,
        default_speed: float = 1.0,
    ) -> None:
        self.temp_dir = Path(temp_dir)
        self.default_speed = default_speed

    @property
    def backend_name(self) -> str:
        return "windows-sapi"

    def is_available(self) -> bool:
        return platform.system() == "Windows"

    def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float | None = None,
        cancel_token: CancellationToken | None = None,
    ) -> SynthesizedAudio | None:
        del voice  # Use OS default English voice unless explicitly extended later.
        cleaned = text.strip()
        if not cleaned or (cancel_token is not None and cancel_token.is_cancelled):
            return None
        if not self.is_available():
            raise TTSError("Windows SAPI TTS fallback is only available on Windows.")

        self.temp_dir.mkdir(parents=True, exist_ok=True)
        wav_path = self.temp_dir / f"sapi_{uuid.uuid4().hex}.wav"
        rate = _speed_to_sapi_rate(float(speed if speed is not None else self.default_speed))

        # Base64-encode text and path so arbitrary punctuation/quotes cannot break PowerShell parsing.
        b64_text = base64.b64encode(cleaned.encode("utf-8")).decode("ascii")
        b64_path = base64.b64encode(str(wav_path).encode("utf-8")).decode("ascii")
        ps_script = (
            "Add-Type -AssemblyName System.Speech; "
            "$t = [System.Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('"
            + b64_text
            + "')); "
            "$p = [System.Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('"
            + b64_path
            + "')); "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$s.Rate = {rate}; "
            "$s.SetOutputToWaveFile($p); "
            "$s.Speak($t); "
            "$s.Dispose();"
        )

        try:
            proc = subprocess.run(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", ps_script],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if proc.returncode != 0:
                stderr = (proc.stderr or "").strip()
                raise TTSError(f"Windows SAPI synthesis failed (exit {proc.returncode}): {stderr}")
            if not wav_path.is_file():
                raise TTSError("Windows SAPI did not produce output WAV.")
            if cancel_token is not None and cancel_token.is_cancelled:
                return None

            samples, sample_rate = _read_wav_as_mono_float32(wav_path)
            duration = round(samples.size / float(sample_rate), 3) if sample_rate > 0 else 0.0
            return SynthesizedAudio(
                samples=samples,
                sample_rate=sample_rate,
                duration_seconds=duration,
                backend=self.backend_name,
            )
        except TTSError:
            raise
        except Exception as exc:
            raise TTSError(f"Windows SAPI error: {exc}") from exc
        finally:
            try:
                wav_path.unlink(missing_ok=True)
            except OSError:
                pass


class AutoTTSService:
    """Selects Kokoro ONNX when local weights exist, else Windows SAPI fallback."""

    def __init__(
        self,
        *,
        mode: Literal["auto", "kokoro", "os", "off"] = "auto",
        kokoro: KokoroONNXTTS,
        os_fallback: WindowsSapiTTS,
    ) -> None:
        self.mode = mode
        self.kokoro = kokoro
        self.os_fallback = os_fallback

    def reconfigure(
        self,
        *,
        mode: Literal["auto", "kokoro", "os", "off"] | None = None,
        voice: str | None = None,
        speed: float | None = None,
    ) -> None:
        if mode is not None:
            self.mode = mode
        if voice is not None and voice.strip():
            self.kokoro.default_voice = voice.strip()
        if speed is not None:
            self.kokoro.default_speed = speed
            self.os_fallback.default_speed = speed

    def _active_backend(self) -> TTSService | None:
        if self.mode == "off":
            return None
        if self.mode == "kokoro":
            return self.kokoro
        if self.mode == "os":
            return self.os_fallback
        # auto: prefer Kokoro when local weights exist, else offline Windows SAPI.
        if self.kokoro.is_available():
            return self.kokoro
        if self.os_fallback.is_available():
            return self.os_fallback
        return None

    @property
    def backend_name(self) -> str:
        active = self._active_backend()
        return active.backend_name if active is not None else "off"

    def is_available(self) -> bool:
        active = self._active_backend()
        return bool(active and active.is_available())

    def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float | None = None,
        cancel_token: CancellationToken | None = None,
    ) -> SynthesizedAudio | None:
        active = self._active_backend()
        if active is None:
            return None
        return active.synthesize(text, voice=voice, speed=speed, cancel_token=cancel_token)


class FakeTTSService:
    """Deterministic offline TTS test double recording every synthesized clause."""

    def __init__(self, *, sample_rate: int = 16_000, duration_seconds: float = 0.05) -> None:
        self.sample_rate = sample_rate
        self.duration_seconds = duration_seconds
        self.spoken_clauses: list[str] = []

    @property
    def backend_name(self) -> str:
        return "fake-tts"

    def is_available(self) -> bool:
        return True

    def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float | None = None,
        cancel_token: CancellationToken | None = None,
    ) -> SynthesizedAudio | None:
        del voice, speed
        cleaned = text.strip()
        if not cleaned or (cancel_token is not None and cancel_token.is_cancelled):
            return None
        self.spoken_clauses.append(cleaned)
        num_samples = max(1, int(self.sample_rate * self.duration_seconds))
        t = np.linspace(0.0, self.duration_seconds, num=num_samples, endpoint=False, dtype=np.float32)
        wave_samples = 0.1 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
        return SynthesizedAudio(
            samples=wave_samples,
            sample_rate=self.sample_rate,
            duration_seconds=self.duration_seconds,
            backend=self.backend_name,
        )
