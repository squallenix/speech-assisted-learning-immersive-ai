"""Tests for application configuration, loopback validation, and secret redaction."""

from __future__ import annotations

from pathlib import Path

import pytest

from config import AppConfig, SecretStore, is_loopback_url


class _MemorySecretStore(SecretStore):
    def __init__(self, initial: dict[str, str] | None = None) -> None:
        super().__init__(service_name="test-service")
        self._secrets = dict(initial or {})

    @property
    def available(self) -> bool:
        return True

    def get_secret(self, account: str) -> str | None:
        return self._secrets.get(account)

    def set_secret(self, account: str, secret: str) -> bool:
        self._secrets[account] = secret
        return True

    def delete_secret(self, account: str) -> bool:
        return self._secrets.pop(account, None) is not None


def test_default_config_is_local_only_and_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "CLOUD_ENABLED",
        "ALLOW_WEB_SEARCH",
        "DEFAULT_MODE",
        "LOCAL_BASE_URL",
        "CLOUD_API_KEY",
        "LOCAL_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    cfg = AppConfig(_env_file=None)
    assert cfg.default_mode == "local"
    assert cfg.cloud_enabled is False
    assert cfg.allow_web_search is False
    assert cfg.local_context_tokens == 8192
    assert cfg.local_url_is_loopback is True
    assert cfg.resolve_cloud_api_key() is None


def test_is_loopback_url_detection() -> None:
    assert is_loopback_url("http://127.0.0.1:1234/v1") is True
    assert is_loopback_url("http://localhost:1234/v1") is True
    assert is_loopback_url("http://[::1]:1234/v1") is True
    assert is_loopback_url("http://192.168.1.50:1234/v1") is False
    assert is_loopback_url("https://integrate.api.nvidia.com/v1") is False


def test_safe_summary_never_exposes_raw_secrets() -> None:
    secret_value = "nvapi-super-secret-value-12345"
    cfg = AppConfig(
        _env_file=None,
        cloud_api_key=secret_value,
        local_api_key="local-secret-999",
    )
    summary = cfg.safe_summary()
    serialized = str(summary)
    assert secret_value not in serialized
    assert "local-secret-999" not in serialized
    assert summary["cloud_api_key_configured"] is True
    assert summary["local_api_key_configured"] is True


def test_secret_store_prefers_keyring_over_env() -> None:
    cfg = AppConfig(_env_file=None, cloud_api_key="env-key")
    store = _MemorySecretStore({"cloud_api_key": "keyring-key"})
    assert cfg.resolve_cloud_api_key(store) == "keyring-key"
    assert cfg.resolve_cloud_api_key(None) == "env-key"


def test_ensure_data_dirs_creates_expected_layout(tmp_path: Path) -> None:
    cfg = AppConfig(
        _env_file=None,
        study_materials_dir=tmp_path / "materials",
        study_data_dir=tmp_path / "data",
    )
    cfg.ensure_data_dirs()
    assert cfg.study_materials_dir.is_dir()
    assert cfg.vector_index_dir.is_dir()
    assert cfg.downloaded_sources_dir.is_dir()
    assert cfg.prepared_topics_dir.is_dir()
    assert cfg.generated_notes_dir.is_dir()
    assert cfg.session_exports_dir.is_dir()
    assert cfg.cache_dir.is_dir()
    assert cfg.models_dir.is_dir()


def test_configure_local_cache_env_stays_in_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in ("PIP_CACHE_DIR", "XDG_CACHE_HOME", "HF_HOME", "HUGGINGFACE_HUB_CACHE", "FASTEMBED_CACHE_PATH", "TORCH_HOME"):
        monkeypatch.delenv(var, raising=False)

    cfg = AppConfig(
        _env_file=None,
        cache_dir=tmp_path / ".cache",
        models_dir=tmp_path / "models",
    )
    mapping = cfg.configure_local_cache_env()
    for target in mapping.values():
        resolved = Path(target).resolve()
        assert resolved.is_dir()
        assert tmp_path.resolve() in resolved.parents


def test_apply_persisted_settings_reloads_cloud_and_web_without_secrets(tmp_path: Path) -> None:
    from app import apply_persisted_settings
    from storage.sqlite import SQLiteStorage

    cfg = AppConfig(
        _env_file=None,
        study_materials_dir=tmp_path / "materials",
        study_data_dir=tmp_path / "data",
    )
    cfg.ensure_data_dirs()
    storage = SQLiteStorage(cfg.db_path)
    storage.initialize()
    storage.set_setting("local.base_url", "http://127.0.0.1:1235/v1")
    storage.set_setting("local.model_id", "qwen3.5-9b")
    storage.set_setting("cloud.enabled", True)
    storage.set_setting("cloud.base_url", "https://openrouter.ai/api/v1/")
    storage.set_setting("cloud.model_id", "nvidia/nemotron-3.5-super-vl:free")
    storage.set_setting("cloud.timeout_seconds", 30.0)
    storage.set_setting("privacy.allow_web_search", True)

    apply_persisted_settings(cfg, storage)
    assert cfg.local_base_url == "http://127.0.0.1:1235/v1"
    assert cfg.local_model_id == "qwen3.5-9b"
    assert cfg.cloud_enabled is True
    assert cfg.cloud_base_url == "https://openrouter.ai/api/v1"
    assert cfg.cloud_model_id == "nvidia/nemotron-3.5-super-vl:free"
    assert cfg.cloud_request_timeout_seconds == 30.0
    assert cfg.allow_web_search is True
    assert cfg.resolve_cloud_api_key() is None
