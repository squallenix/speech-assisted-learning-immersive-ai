"""Opt-in downloader for local M2 voice models (keeps all files inside workspace `models/`).

Never run automatically during tests or app startup. Downloads only when invoked
explicitly by the user.

Examples:
    .\\.venv\\Scripts\\python.exe scripts/download_voice_models.py --stt base.en
    .\\.venv\\Scripts\\python.exe scripts/download_voice_models.py --kokoro
    .\\.venv\\Scripts\\python.exe scripts/download_voice_models.py --all
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import httpx

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from config import load_config
from services.tts import KOKORO_MODEL_FILENAME, KOKORO_VOICES_FILENAME

# Official kokoro-onnx v1.0 release assets.
KOKORO_ASSET_URLS: dict[str, str] = {
    KOKORO_MODEL_FILENAME: (
        "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
    ),
    KOKORO_VOICES_FILENAME: (
        "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"
    ),
}


def download_whisper(model_size: str, target_dir: Path) -> None:
    from faster_whisper import download_model

    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading faster-whisper '{model_size}' into {target_dir} ...")
    resolved = download_model(model_size, output_dir=str(target_dir / model_size))
    print(f"Saved Whisper model to: {resolved}")


def _stream_download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {dest.name} -> {dest} ...")
    try:
        with httpx.stream("GET", url, follow_redirects=True, timeout=300.0) as resp:
            resp.raise_for_status()
            with tmp_path.open("wb") as handle:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    if chunk:
                        handle.write(chunk)
        tmp_path.replace(dest)
        print(f"Saved {dest.name} ({dest.stat().st_size / (1024 * 1024):.1f} MB)")
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def download_kokoro(target_dir: Path) -> None:
    for filename, url in KOKORO_ASSET_URLS.items():
        dest = target_dir / filename
        if dest.is_file() and dest.stat().st_size > 0:
            print(f"Already exists: {dest} (skipping)")
            continue
        _stream_download(url, dest)


def download_embedder(model_name: str, target_dir: Path) -> None:
    from fastembed import TextEmbedding

    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading FastEmbed '{model_name}' into {target_dir} ...")
    TextEmbedding(model_name=model_name, cache_dir=str(target_dir), providers=["CPUExecutionProvider"])
    print(f"Saved FastEmbed model to: {target_dir}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download local STT/TTS models into workspace models/ (never C:\\)."
    )
    parser.add_argument(
        "--stt",
        metavar="MODEL",
        help="Download faster-whisper model (e.g. base.en, small.en)",
    )
    parser.add_argument(
        "--kokoro",
        action="store_true",
        help="Download Kokoro ONNX v1.0 model and voices bin",
    )
    parser.add_argument(
        "--embed",
        action="store_true",
        help="Download FastEmbed CPU embedding model (BAAI/bge-small-en-v1.5) into models/fastembed/",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download default faster-whisper, Kokoro ONNX, and FastEmbed embedding models",
    )
    args = parser.parse_args(argv)

    if not (args.stt or args.kokoro or args.embed or args.all):
        parser.print_help()
        return 1

    config = load_config()
    config.ensure_data_dirs()
    config.configure_local_cache_env()

    stt_model = args.stt or (config.stt_model_size if args.all else None)
    if stt_model:
        download_whisper(stt_model, config.whisper_models_dir)
    if args.kokoro or args.all:
        download_kokoro(config.kokoro_models_dir)
    if args.embed or args.all:
        download_embedder(config.embedding_model_id, config.fastembed_models_dir)

    print("Done. All downloaded models are stored inside:", config.resolved_models_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
