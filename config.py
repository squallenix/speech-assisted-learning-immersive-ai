"""Application configuration and secret resolution for Local Study Companion."""

from __future__ import annotations

import os
from ipaddress import ip_address
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

try:
    import keyring
    from keyring.errors import KeyringError
except ImportError:  # pragma: no cover - optional fallback if keyring is absent
    keyring = None  # type: ignore[assignment]
    KeyringError = Exception  # type: ignore[misc, assignment]


KEYRING_SERVICE_NAME = "local-study-companion"
LOCAL_API_KEY_ACCOUNT = "local_api_key"
CLOUD_API_KEY_ACCOUNT = "cloud_api_key"
TAVILY_API_KEY_ACCOUNT = "tavily_api_key"
BRAVE_API_KEY_ACCOUNT = "brave_api_key"

InferenceModeSetting = Literal["local", "hybrid_manual", "hybrid_auto"]


def is_loopback_url(url: str) -> bool:
    """Return True if *url* targets a loopback host (localhost, 127.0.0.0/8, ::1)."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False
    if host == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


class SecretStore:
    """Wrapper over OS credential storage (Windows Credential Manager via keyring)."""

    def __init__(self, service_name: str = KEYRING_SERVICE_NAME) -> None:
        self.service_name = service_name

    @property
    def available(self) -> bool:
        return keyring is not None

    def get_secret(self, account: str) -> str | None:
        if keyring is None:
            return None
        try:
            value = keyring.get_password(self.service_name, account)
        except KeyringError:
            return None
        return value if value else None

    def set_secret(self, account: str, secret: str) -> bool:
        if keyring is None:
            return False
        try:
            keyring.set_password(self.service_name, account, secret)
            return True
        except KeyringError:
            return False

    def delete_secret(self, account: str) -> bool:
        if keyring is None:
            return False
        try:
            keyring.delete_password(self.service_name, account)
            return True
        except KeyringError:
            return False


class AppConfig(BaseSettings):
    """Typed runtime configuration loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Local LM Studio configuration
    local_base_url: str = Field(default="http://127.0.0.1:1234/v1")
    local_api_key: SecretStr | None = Field(default=None)
    local_model_id: str = Field(default="")
    local_context_tokens: int = Field(default=8192, ge=1024, le=131072)
    local_temperature: float | None = Field(default=0.3, ge=0.0, le=2.0)
    local_max_output_tokens: int | None = Field(default=512, ge=32, le=8192)
    local_reasoning_effort: str | None = Field(default=None)
    local_request_timeout_seconds: float = Field(default=60.0, ge=5.0, le=600.0)
    allow_non_loopback_local_url: bool = Field(default=False)

    # Optional cloud advisor configuration (strictly disabled by default)
    cloud_enabled: bool = Field(default=False)
    cloud_base_url: str = Field(default="https://integrate.api.nvidia.com/v1")
    cloud_api_key: SecretStr | None = Field(default=None)
    cloud_model_id: str = Field(default="")
    cloud_request_timeout_seconds: float = Field(default=20.0, ge=5.0, le=120.0)

    # Modes and external access
    default_mode: InferenceModeSetting = Field(default="local")
    allow_web_search: bool = Field(default=False)
    search_academic_enabled: bool = Field(default=True)
    search_cache_enabled: bool = Field(default=True)
    searxng_base_url: str = Field(default="")
    tavily_api_key: SecretStr | None = Field(default=None)
    brave_api_key: SecretStr | None = Field(default=None)

    # Voice pipeline settings (M2 — CPU-only STT/TTS, in-memory audio by default)
    voice_output_enabled: bool = Field(default=True)
    stt_model_size: str = Field(default="base.en")
    stt_language: str | None = Field(default="en")
    stt_compute_type: str = Field(default="int8")
    stt_cpu_threads: int = Field(default=4, ge=1, le=32)
    stt_hotwords: str = Field(default="")
    tts_backend: Literal["auto", "kokoro", "os", "off"] = Field(default="auto")
    tts_voice: str = Field(default="af_heart")
    tts_speed: float = Field(default=1.0, ge=0.5, le=2.0)
    tts_prosody_enabled: bool = Field(default=True)
    audio_input_device: int | None = Field(default=None)
    audio_output_device: int | None = Field(default=None)
    save_raw_audio: bool = Field(default=False)

    # Optional hands-free VAD & barge-in (M6 — OFF by default; push-to-talk remains primary)
    vad_enabled: bool = Field(default=False)
    vad_barge_in_enabled: bool = Field(default=False)
    vad_speech_threshold: float = Field(default=0.35, ge=0.05, le=0.95)
    vad_min_speech_ms: int = Field(default=150, ge=50, le=1500)
    vad_silence_endpoint_ms: int = Field(default=800, ge=250, le=3000)
    vad_pre_roll_ms: int = Field(default=300, ge=0, le=1000)
    vad_speech_pad_ms: int = Field(default=300, ge=0, le=1000)

    # Experimental inference settings (M6 — strictly separated from baseline defaults)
    experimental_kv_cache_quant: Literal["default", "q8_0", "q4_0"] = Field(default="default")
    experimental_flash_attention: bool | None = Field(default=None)
    experimental_speculative_decoding: bool = Field(default=False)
    experimental_extra_body_json: str = Field(default="")

    # Knowledge ingestion & hybrid retrieval settings (M3)
    embedding_model_id: str = Field(default="BAAI/bge-small-en-v1.5")
    embedding_cpu_threads: int = Field(default=4, ge=1, le=32)
    chunk_target_tokens: int = Field(default=380, ge=100, le=480)
    chunk_overlap_tokens: int = Field(default=50, ge=0, le=120)
    retrieval_top_k: int = Field(default=4, ge=1, le=12)
    direct_context_max_tokens: int = Field(default=1200, ge=256, le=4096)

    # Local storage roots (kept inside workspace directory rather than C:\Users)
    study_materials_dir: Path = Field(default=Path("study_materials"))
    study_data_dir: Path = Field(default=Path("study_data"))
    cache_dir: Path = Field(default=Path(".cache"))
    models_dir: Path = Field(default=Path("models"))

    @field_validator("local_api_key", "cloud_api_key", "tavily_api_key", "brave_api_key", mode="before")
    @classmethod
    def _empty_secret_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("stt_language", mode="before")
    @classmethod
    def _normalize_stt_language(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, str):
            cleaned = value.strip().lower()
            return None if (not cleaned or cleaned == "auto") else cleaned
        return value

    @field_validator("audio_input_device", "audio_output_device", "experimental_flash_attention", "local_reasoning_effort", mode="before")
    @classmethod
    def _empty_device_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("local_base_url", "cloud_base_url")
    @classmethod
    def _validate_http_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        parsed = urlparse(cleaned)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(f"URL must use http or https with a valid host: {value!r}")
        return cleaned

    @property
    def local_url_is_loopback(self) -> bool:
        return is_loopback_url(self.local_base_url)

    @property
    def db_path(self) -> Path:
        return self.study_data_dir / "app.sqlite3"

    @property
    def vector_index_dir(self) -> Path:
        return self.study_data_dir / "vector_index"

    @property
    def downloaded_sources_dir(self) -> Path:
        return self.study_data_dir / "downloaded_sources"

    @property
    def prepared_topics_dir(self) -> Path:
        return self.study_data_dir / "prepared_topics"

    @property
    def generated_notes_dir(self) -> Path:
        return self.study_data_dir / "generated_notes"

    @property
    def session_exports_dir(self) -> Path:
        return self.study_data_dir / "session_exports"

    @property
    def audio_debug_dir(self) -> Path:
        return self.study_data_dir / "audio_debug"

    @property
    def resolved_cache_dir(self) -> Path:
        return self.cache_dir.resolve()

    @property
    def resolved_models_dir(self) -> Path:
        return self.models_dir.resolve()

    @property
    def whisper_models_dir(self) -> Path:
        return self.resolved_models_dir / "faster-whisper"

    @property
    def kokoro_models_dir(self) -> Path:
        return self.resolved_models_dir / "kokoro"

    @property
    def fastembed_models_dir(self) -> Path:
        return self.resolved_models_dir / "fastembed"

    @property
    def silero_vad_model_path(self) -> Path:
        return self.resolved_models_dir / "silero-vad" / "silero_vad.onnx"

    def ensure_data_dirs(self) -> None:
        """Create local storage and cache directories on disk if they do not exist."""
        for directory in (
            self.study_materials_dir,
            self.study_data_dir,
            self.vector_index_dir,
            self.downloaded_sources_dir,
            self.prepared_topics_dir,
            self.generated_notes_dir,
            self.session_exports_dir,
            self.cache_dir,
            self.cache_dir / "tmp",
            self.models_dir,
            self.models_dir / "faster-whisper",
            self.models_dir / "kokoro",
            self.models_dir / "fastembed",
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def configure_local_cache_env(self) -> dict[str, str]:
        """Point ML/audio/package cache env vars into the local workspace directory.

        Prevents third-party libraries from downloading resources onto the C: drive.
        """
        cache_root = self.resolved_cache_dir
        models_root = self.resolved_models_dir
        mapping = {
            "PIP_CACHE_DIR": str(cache_root / "pip"),
            "XDG_CACHE_HOME": str(cache_root / "xdg"),
            "HF_HOME": str(models_root / "huggingface"),
            "HUGGINGFACE_HUB_CACHE": str(models_root / "huggingface" / "hub"),
            "FASTEMBED_CACHE_PATH": str(models_root / "fastembed"),
            "TORCH_HOME": str(models_root / "torch"),
        }
        for env_key, target_path in mapping.items():
            Path(target_path).mkdir(parents=True, exist_ok=True)
            os.environ.setdefault(env_key, target_path)
        return mapping

    def resolve_local_api_key(self, secret_store: SecretStore | None = None) -> str | None:
        """Prefer OS keyring when present, falling back to environment `.env` value."""
        if secret_store is not None:
            stored = secret_store.get_secret(LOCAL_API_KEY_ACCOUNT)
            if stored:
                return stored
        return self.local_api_key.get_secret_value() if self.local_api_key else None

    def resolve_cloud_api_key(self, secret_store: SecretStore | None = None) -> str | None:
        """Prefer OS keyring when present, falling back to environment `.env` value."""
        if secret_store is not None:
            stored = secret_store.get_secret(CLOUD_API_KEY_ACCOUNT)
            if stored:
                return stored
        return self.cloud_api_key.get_secret_value() if self.cloud_api_key else None

    def resolve_tavily_api_key(self, secret_store: SecretStore | None = None) -> str | None:
        """Prefer OS keyring when present, falling back to environment `.env` value."""
        if secret_store is not None:
            stored = secret_store.get_secret(TAVILY_API_KEY_ACCOUNT)
            if stored:
                return stored
        return self.tavily_api_key.get_secret_value() if self.tavily_api_key else None

    def resolve_brave_api_key(self, secret_store: SecretStore | None = None) -> str | None:
        """Prefer OS keyring when present, falling back to environment `.env` value."""
        if secret_store is not None:
            stored = secret_store.get_secret(BRAVE_API_KEY_ACCOUNT)
            if stored:
                return stored
        return self.brave_api_key.get_secret_value() if self.brave_api_key else None

    def safe_summary(self, secret_store: SecretStore | None = None) -> dict[str, Any]:
        """Return a redacted configuration summary safe for logs and diagnostics."""
        return {
            "local_base_url": self.local_base_url,
            "local_url_is_loopback": self.local_url_is_loopback,
            "local_api_key_configured": bool(self.resolve_local_api_key(secret_store)),
            "local_model_id": self.local_model_id or "(auto/unselected)",
            "local_context_tokens": self.local_context_tokens,
            "cloud_enabled": self.cloud_enabled,
            "cloud_base_url": self.cloud_base_url,
            "cloud_api_key_configured": bool(self.resolve_cloud_api_key(secret_store)),
            "cloud_model_id": self.cloud_model_id or "(unselected)",
            "default_mode": self.default_mode,
            "allow_web_search": self.allow_web_search,
            "search_academic_enabled": self.search_academic_enabled,
            "search_cache_enabled": self.search_cache_enabled,
            "searxng_configured": bool(self.searxng_base_url.strip()),
            "tavily_api_key_configured": bool(self.resolve_tavily_api_key(secret_store)),
            "brave_api_key_configured": bool(self.resolve_brave_api_key(secret_store)),
            "study_materials_dir": str(self.study_materials_dir),
            "study_data_dir": str(self.study_data_dir),
            "cache_dir": str(self.cache_dir),
            "models_dir": str(self.models_dir),
            "db_path": str(self.db_path),
            "voice_output_enabled": self.voice_output_enabled,
            "stt_model_size": self.stt_model_size,
            "stt_language": self.stt_language or "auto",
            "stt_compute_type": self.stt_compute_type,
            "stt_cpu_threads": self.stt_cpu_threads,
            "tts_backend": self.tts_backend,
            "tts_voice": self.tts_voice,
            "tts_speed": self.tts_speed,
            "tts_prosody_enabled": self.tts_prosody_enabled,
            "audio_input_device": self.audio_input_device,
            "audio_output_device": self.audio_output_device,
            "save_raw_audio": self.save_raw_audio,
            "embedding_model_id": self.embedding_model_id,
            "chunk_target_tokens": self.chunk_target_tokens,
            "chunk_overlap_tokens": self.chunk_overlap_tokens,
            "retrieval_top_k": self.retrieval_top_k,
            "direct_context_max_tokens": self.direct_context_max_tokens,
            "vad_enabled": self.vad_enabled,
            "vad_barge_in_enabled": self.vad_barge_in_enabled,
            "vad_speech_threshold": self.vad_speech_threshold,
            "vad_min_speech_ms": self.vad_min_speech_ms,
            "experimental_kv_cache_quant": self.experimental_kv_cache_quant,
        }


def load_config(**overrides: Any) -> AppConfig:
    """Load application configuration, optionally applying explicit keyword overrides."""
    return AppConfig(**overrides)
