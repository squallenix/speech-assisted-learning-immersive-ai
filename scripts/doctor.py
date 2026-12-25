"""Environment and runtime diagnostics for Local Study Companion.

Checks Python runtime, installed packages, SQLite WAL/FTS5 support, storage paths,
optional local LM Studio endpoint reachability, audio library availability, and
redacted cloud settings (never prints or logs real secrets).
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sqlite3
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

from config import AppConfig, SecretStore, load_config
from services.audio import list_audio_devices
from services.retrieval import FastEmbedCPU
from services.stt import FasterWhisperSTT
from services.tts import KokoroONNXTTS
from services.vad import create_vad_detector
from storage.sqlite import SQLiteStorage


@dataclass(slots=True)
class CheckResult:
    name: str
    status: str  # "ok", "warn", "fail", "info"
    detail: str


def _package_version(package_name: str) -> str | None:
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def check_python_version() -> CheckResult:
    ver = sys.version_info
    version_str = f"{ver.major}.{ver.minor}.{ver.micro} ({platform.architecture()[0]})"
    if (ver.major, ver.minor) == (3, 12):
        return CheckResult("python", "ok", f"Python {version_str} (pinned 3.12 target)")
    if (ver.major, ver.minor) == (3, 11):
        return CheckResult("python", "warn", f"Python {version_str} (3.12 is the pinned primary target)")
    return CheckResult("python", "fail", f"Python {version_str} is outside pinned 3.12 target")


def check_sqlite_capabilities(db_path: Path) -> CheckResult:
    try:
        storage = SQLiteStorage(db_path)
        storage.initialize()
        journal_mode = storage.get_journal_mode()
        with storage.connection() as conn:
            compile_opts = {
                str(r[0]) for r in conn.execute("PRAGMA compile_options;").fetchall()
            }
        has_fts5 = any("FTS5" in opt.upper() for opt in compile_opts)
        if journal_mode == "wal" and has_fts5:
            return CheckResult(
                "sqlite",
                "ok",
                f"SQLite {sqlite3.sqlite_version}, journal_mode=wal, FTS5 enabled ({db_path})",
            )
        return CheckResult(
            "sqlite",
            "warn",
            f"SQLite {sqlite3.sqlite_version}, journal_mode={journal_mode}, FTS5={has_fts5}",
        )
    except Exception as exc:
        return CheckResult("sqlite", "fail", f"SQLite check failed: {exc}")


def check_local_llm_server(config: AppConfig, *, probe_network: bool = True) -> CheckResult:
    if not probe_network:
        return CheckResult("local_llm_server", "info", "Network probe skipped.")
    models_url = f"{config.local_base_url}/models"
    try:
        with httpx.Client(timeout=2.0) as client:
            response = client.get(models_url)
        if response.status_code == 200:
            payload = response.json()
            models = [m.get("id", "") for m in payload.get("data", []) if isinstance(m, dict)]
            model_summary = ", ".join(models[:5]) if models else "no models loaded"
            return CheckResult(
                "local_llm_server",
                "ok",
                f"Reachable at {config.local_base_url} (models: {model_summary})",
            )
        return CheckResult(
            "local_llm_server",
            "warn",
            f"Responded with HTTP {response.status_code} at {models_url}",
        )
    except Exception as exc:
        return CheckResult(
            "local_llm_server",
            "warn",
            f"Not reachable at {config.local_base_url} ({type(exc).__name__}). Start LM Studio local server for M1+.",
        )


def check_packages() -> list[CheckResult]:
    core_pkgs = ["pydantic", "pydantic-settings", "httpx", "openai", "keyring", "pytest"]
    optional_pkgs = [
        ("PySide6", "M1 UI"),
        ("sounddevice", "M2 Audio"),
        ("numpy", "M2 Audio"),
        ("faster-whisper", "M2 STT"),
        ("kokoro-onnx", "M2 TTS"),
        ("fastembed", "M3 Embeddings"),
        ("chromadb", "M3 Vector DB"),
        ("PyMuPDF", "M3 PDF"),
        ("ddgs", "M4 Web"),
        ("trafilatura", "M4 Web"),
    ]

    results: list[CheckResult] = []
    missing_core: list[str] = []
    present_core: list[str] = []
    for pkg in core_pkgs:
        ver = _package_version(pkg)
        if ver:
            present_core.append(f"{pkg}=={ver}")
        else:
            missing_core.append(pkg)

    if missing_core:
        results.append(
            CheckResult("core_packages", "fail", f"Missing core packages: {', '.join(missing_core)}")
        )
    else:
        results.append(CheckResult("core_packages", "ok", ", ".join(present_core)))

    installed_opt: list[str] = []
    pending_opt: list[str] = []
    for pkg, milestone in optional_pkgs:
        ver = _package_version(pkg)
        if ver:
            installed_opt.append(f"{pkg}=={ver}")
        else:
            pending_opt.append(f"{pkg} ({milestone})")

    detail = (
        f"Installed: {', '.join(installed_opt) if installed_opt else 'none'}; "
        f"Pending for later milestones: {', '.join(pending_opt) if pending_opt else 'none'}"
    )
    results.append(CheckResult("optional_packages", "info", detail))
    return results


def check_audio_devices() -> CheckResult:
    try:
        inputs, outputs = list_audio_devices()
        if inputs and outputs:
            return CheckResult(
                "audio_devices",
                "ok",
                f"{len(inputs)} input(s), {len(outputs)} output(s) detected locally.",
            )
        return CheckResult(
            "audio_devices",
            "warn",
            f"Incomplete audio device setup (inputs={len(inputs)}, outputs={len(outputs)}).",
        )
    except Exception as exc:
        return CheckResult("audio_devices", "warn", f"Audio query failed: {exc}")


def check_voice_models(config: AppConfig) -> CheckResult:
    stt = FasterWhisperSTT(
        model_size=config.stt_model_size,
        compute_type=config.stt_compute_type,
        cpu_threads=config.stt_cpu_threads,
        download_root=config.whisper_models_dir,
        local_files_only=True,
    )
    kokoro = KokoroONNXTTS(models_dir=config.kokoro_models_dir, default_voice=config.tts_voice)
    vad_detector = create_vad_detector(config.silero_vad_model_path, allow_bundled_silero=True)
    # Force schema detection so doctor prints silero-vad-onnx-v6 / v5 cleanly when available.
    if hasattr(vad_detector, "_ensure_session"):
        try:
            vad_detector._ensure_session()
        except Exception:
            pass
    whisper_ok = stt.has_local_weights()
    kokoro_ok = kokoro.has_local_weights()
    if whisper_ok and kokoro_ok:
        return CheckResult(
            "voice_models",
            "ok",
            f"Whisper '{config.stt_model_size}', Kokoro ONNX, and VAD '{vad_detector.backend_name}' "
            f"ready ({config.resolved_models_dir}).",
        )
    missing: list[str] = []
    if not whisper_ok:
        missing.append(f"Whisper '{config.stt_model_size}' ({config.whisper_models_dir})")
    if not kokoro_ok:
        missing.append(f"Kokoro ONNX ({config.kokoro_models_dir}; Windows SAPI fallback available)")
    return CheckResult(
        "voice_models",
        "info",
        f"VAD '{vad_detector.backend_name}' active. Not downloaded yet: {'; '.join(missing)}. "
        f"Run scripts/download_voice_models.py to download into workspace models/.",
    )


def check_rag_models(config: AppConfig) -> CheckResult:
    embedder = FastEmbedCPU(
        model_name=config.embedding_model_id,
        cache_dir=config.fastembed_models_dir,
        threads=config.embedding_cpu_threads,
        local_files_only=True,
    )
    topic_dirs = []
    if config.study_materials_dir.is_dir():
        topic_dirs = [d.name for d in sorted(config.study_materials_dir.iterdir()) if d.is_dir() and not d.name.startswith(".")]
    if embedder.has_local_weights():
        return CheckResult(
            "rag_models",
            "ok",
            f"FastEmbed '{config.embedding_model_id}' cached in {config.fastembed_models_dir}; topic folders={len(topic_dirs)}.",
        )
    return CheckResult(
        "rag_models",
        "info",
        f"FastEmbed '{config.embedding_model_id}' not downloaded yet (FTS5 keyword search still works). "
        f"Download explicitly with scripts/download_voice_models.py --embed. Topic folders={len(topic_dirs)}.",
    )


def check_cloud_config(config: AppConfig, secret_store: SecretStore | None = None) -> CheckResult:
    key_present = bool(config.resolve_cloud_api_key(secret_store))
    if not config.cloud_enabled:
        return CheckResult(
            "cloud_advisor",
            "ok",
            f"Disabled by default (CLOUD_ENABLED=false, key_configured={key_present}). No cloud calls made.",
        )
    if not key_present:
        return CheckResult(
            "cloud_advisor",
            "warn",
            "CLOUD_ENABLED=true but no CLOUD_API_KEY is configured in keyring or environment.",
        )
    return CheckResult(
        "cloud_advisor",
        "info",
        f"Enabled (endpoint={config.cloud_base_url}, model={config.cloud_model_id or 'unselected'}, key_configured=True). Not probed in doctor.",
    )


def run_doctor(
    config: AppConfig | None = None,
    *,
    probe_local_server: bool = True,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Run all non-destructive diagnostic checks and return a redacted report."""
    cfg = config or load_config()
    secret_store = SecretStore()
    effective_db_path = db_path or cfg.db_path

    checks: list[CheckResult] = [
        check_python_version(),
        *check_packages(),
        check_sqlite_capabilities(effective_db_path),
        check_audio_devices(),
        check_voice_models(cfg),
        check_rag_models(cfg),
        CheckResult(
            "web_research",
            "ok" if not cfg.allow_web_search else "info",
            f"ALLOW_WEB_SEARCH={cfg.allow_web_search} ({'disabled by default' if not cfg.allow_web_search else 'enabled by user'})",
        ),
        CheckResult(
            "local_url_safety",
            "ok" if cfg.local_url_is_loopback else "warn",
            f"LOCAL_BASE_URL={cfg.local_base_url} (loopback={cfg.local_url_is_loopback})",
        ),
        check_local_llm_server(cfg, probe_network=probe_local_server),
        check_cloud_config(cfg, secret_store),
    ]

    return {
        "ok": all(c.status != "fail" for c in checks),
        "config": cfg.safe_summary(secret_store),
        "checks": [asdict(c) for c in checks],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local Study Companion environment doctor")
    parser.add_argument("--json", action="store_true", help="Output JSON report")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip probing the local LM Studio HTTP endpoint",
    )
    args = parser.parse_args(argv)

    report = run_doctor(probe_local_server=not args.offline)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print("Local Study Companion — Doctor Report")
        print("=" * 42)
        for item in report["checks"]:
            tag = item["status"].upper().ljust(4)
            print(f"[{tag}] {item['name']}: {item['detail']}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
