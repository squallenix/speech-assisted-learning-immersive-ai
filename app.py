"""Main entrypoint for Local Study Companion.

M4 launches the PySide6 desktop window wired to the local LM Studio provider,
half-duplex push-to-talk CPU voice pipeline, topic-scoped hybrid RAG, optional
SSRF-safe web research (OFF by default), Markdown note exports, and misconception
review. `--fake` uses offline fakes with zero downloads or external network calls.
"""

from __future__ import annotations

import argparse
import sys

from config import SecretStore, load_config
from core.context import ContextBuilder
from core.controller import StudyController
from core.routing import HybridRouter
from providers.cloud import CloudAdvisorProvider
from providers.fake import FakeLLMProvider
from providers.lmstudio import LMStudioProvider
from scripts.doctor import main as doctor_main
from services.audio import AudioPlaybackQueue, FakeAudioRecorder, SoundDeviceRecorder
from services.ingestion import IngestionService
from services.memory import StudyMemoryService
from services.notes import NoteExportService
from services.prepare import PrepareSessionService
from services.privacy import PrivacyGuard
from services.retrieval import (
    ChromaVectorStore,
    FakeHashEmbedder,
    FastEmbedCPU,
    HybridRetriever,
    InMemoryVectorStore,
)
from services.stt import FakeSTTService, FasterWhisperSTT
from services.tts import AutoTTSService, FakeTTSService, KokoroONNXTTS, WindowsSapiTTS
from services.vad import VADEndpointTracker, create_vad_detector
from services.vocabulary import VocabularyService
from services.voice_pipeline import VoicePipeline
from services.web import WebResearchService
from storage.sqlite import SQLiteStorage

APP_VERSION = "1.0.0"


def apply_persisted_settings(config: AppConfig, storage: SQLiteStorage) -> None:
    """Reload non-secret persisted UI settings (local, cloud, web, voice, mode) into *config*."""
    saved_base_url = storage.get_setting("local.base_url")
    if isinstance(saved_base_url, str) and saved_base_url.strip():
        config.local_base_url = saved_base_url.strip()
    saved_model_id = storage.get_setting("local.model_id")
    if isinstance(saved_model_id, str) and saved_model_id.strip():
        config.local_model_id = saved_model_id.strip()
    saved_ctx = storage.get_setting("local.context_tokens")
    if isinstance(saved_ctx, int) and 1024 <= saved_ctx <= 131072:
        config.local_context_tokens = saved_ctx
    saved_temp = storage.get_setting("local.temperature")
    if isinstance(saved_temp, (int, float)) and 0.0 <= float(saved_temp) <= 2.0:
        config.local_temperature = float(saved_temp)
    saved_max_tok = storage.get_setting("local.max_output_tokens")
    if isinstance(saved_max_tok, int) and 32 <= saved_max_tok <= 8192:
        config.local_max_output_tokens = saved_max_tok
    saved_effort = storage.get_setting("local.reasoning_effort")
    if isinstance(saved_effort, str):
        config.local_reasoning_effort = saved_effort.strip() or None

    saved_cloud_enabled = storage.get_setting("cloud.enabled")
    if isinstance(saved_cloud_enabled, bool):
        config.cloud_enabled = saved_cloud_enabled
    saved_cloud_url = storage.get_setting("cloud.base_url")
    if isinstance(saved_cloud_url, str) and saved_cloud_url.strip():
        config.cloud_base_url = saved_cloud_url.strip().rstrip("/")
    saved_cloud_model = storage.get_setting("cloud.model_id")
    if isinstance(saved_cloud_model, str) and saved_cloud_model.strip():
        config.cloud_model_id = saved_cloud_model.strip()
    saved_cloud_timeout = storage.get_setting("cloud.timeout_seconds")
    if isinstance(saved_cloud_timeout, (int, float)) and saved_cloud_timeout > 0:
        config.cloud_request_timeout_seconds = float(saved_cloud_timeout)

    saved_inf_mode = storage.get_setting("inference.mode")
    if isinstance(saved_inf_mode, str) and saved_inf_mode in {"local", "hybrid_manual", "hybrid_auto"}:
        config.default_mode = saved_inf_mode if config.cloud_enabled else "local"  # type: ignore[assignment]

    saved_allow_web = storage.get_setting("privacy.allow_web_search")
    if isinstance(saved_allow_web, bool):
        config.allow_web_search = saved_allow_web

    saved_tts_enabled = storage.get_setting("ui.tts_enabled")
    if isinstance(saved_tts_enabled, bool):
        config.voice_output_enabled = saved_tts_enabled

    saved_stt_model = storage.get_setting("voice.stt_model_size")
    if isinstance(saved_stt_model, str) and saved_stt_model.strip():
        config.stt_model_size = saved_stt_model.strip()
    saved_stt_lang = storage.get_setting("voice.stt_language")
    if saved_stt_lang is not None:
        cleaned_lang = str(saved_stt_lang).strip().lower()
        config.stt_language = None if (not cleaned_lang or cleaned_lang == "auto") else cleaned_lang
    saved_hotwords = storage.get_setting("voice.stt_hotwords")
    if isinstance(saved_hotwords, str):
        config.stt_hotwords = saved_hotwords
    saved_tts_backend = storage.get_setting("voice.tts_backend")
    if isinstance(saved_tts_backend, str) and saved_tts_backend in {"auto", "kokoro", "os", "off"}:
        config.tts_backend = saved_tts_backend  # type: ignore[assignment]
    saved_tts_voice = storage.get_setting("voice.tts_voice")
    if isinstance(saved_tts_voice, str) and saved_tts_voice.strip():
        config.tts_voice = saved_tts_voice.strip()
    saved_tts_speed = storage.get_setting("voice.tts_speed")
    if isinstance(saved_tts_speed, (int, float)) and 0.5 <= float(saved_tts_speed) <= 2.0:
        config.tts_speed = float(saved_tts_speed)
    saved_prosody = storage.get_setting("voice.tts_prosody_enabled")
    if isinstance(saved_prosody, bool):
        config.tts_prosody_enabled = saved_prosody
    saved_vad = storage.get_setting("voice.vad_enabled")
    if isinstance(saved_vad, bool):
        config.vad_enabled = saved_vad
    saved_vad_barge = storage.get_setting("voice.vad_barge_in_enabled")
    if isinstance(saved_vad_barge, bool):
        config.vad_barge_in_enabled = saved_vad_barge
    saved_vad_thr = storage.get_setting("voice.vad_speech_threshold")
    if isinstance(saved_vad_thr, (int, float)) and 0.05 <= float(saved_vad_thr) <= 0.95:
        config.vad_speech_threshold = float(saved_vad_thr)
    saved_raw_wav = storage.get_setting("voice.save_raw_audio")
    if isinstance(saved_raw_wav, bool):
        config.save_raw_audio = saved_raw_wav
    saved_in_dev = storage.get_setting("voice.audio_input_device")
    if saved_in_dev is None or isinstance(saved_in_dev, int):
        config.audio_input_device = saved_in_dev
    saved_out_dev = storage.get_setting("voice.audio_output_device")
    if saved_out_dev is None or isinstance(saved_out_dev, int):
        config.audio_output_device = saved_out_dev

    saved_kv = storage.get_setting("experimental.kv_cache_quant")
    if isinstance(saved_kv, str) and saved_kv in {"default", "q8_0", "q4_0"}:
        config.experimental_kv_cache_quant = saved_kv  # type: ignore[assignment]

    saved_academic = storage.get_setting("search.academic_enabled")
    if isinstance(saved_academic, bool):
        config.search_academic_enabled = saved_academic
    saved_searxng = storage.get_setting("search.searxng_base_url")
    if isinstance(saved_searxng, str):
        config.searxng_base_url = saved_searxng.strip().rstrip("/")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local Study Companion")
    parser.add_argument("--version", action="store_true", help="Print version and exit")
    parser.add_argument("--doctor", action="store_true", help="Run environment diagnostics")
    parser.add_argument("--init-db", action="store_true", help="Initialize local storage and SQLite schema")
    parser.add_argument(
        "--fake",
        action="store_true",
        help="Launch UI using offline fake LLM/STT/TTS/audio/embeddings",
    )
    args = parser.parse_args(argv)

    if args.version:
        print(f"local-study-companion {APP_VERSION}")
        return 0

    if args.doctor:
        return doctor_main([])

    config = load_config()
    config.ensure_data_dirs()
    config.configure_local_cache_env()

    storage = SQLiteStorage(config.db_path)
    applied = storage.initialize()

    if args.init_db:
        print(f"Initialized SQLite database at {config.db_path} (new migrations: {applied})")
        return 0

    from PySide6.QtWidgets import QApplication
    from ui.main_window import MainWindow
    from ui.theme import apply_carbon_theme

    vad_detector = create_vad_detector(
        None if args.fake else config.silero_vad_model_path,
        allow_bundled_silero=not args.fake,
    )
    vad_tracker = VADEndpointTracker(
        vad_detector,
        speech_threshold=config.vad_speech_threshold,
        min_speech_ms=config.vad_min_speech_ms,
        silence_endpoint_ms=config.vad_silence_endpoint_ms,
        pre_roll_ms=config.vad_pre_roll_ms,
        speech_pad_ms=config.vad_speech_pad_ms,
    )

    if args.fake:
        provider = FakeLLMProvider(model_id="fake-local-demo")
        recorder = FakeAudioRecorder()
        stt = FakeSTTService()
        tts = FakeTTSService()
        player = AudioPlaybackQueue(
            output_device=None,
            play_fn=lambda _samples, _sr, _dev: None,
            stop_fn=lambda: None,
        )
        embedder = FakeHashEmbedder()
        vector_store = InMemoryVectorStore()
        web_service = WebResearchService(
            config=config,
            storage=storage,
            search_fn=lambda _q, _n: [],
        )
    else:
        secret_store = SecretStore()
        apply_persisted_settings(config, storage)

        provider = LMStudioProvider(
            base_url=config.local_base_url,
            api_key=config.resolve_local_api_key(secret_store),
            model_id=config.local_model_id,
            timeout_seconds=config.local_request_timeout_seconds,
        )
        recorder = SoundDeviceRecorder()
        stt = FasterWhisperSTT(
            model_size=config.stt_model_size,
            compute_type=config.stt_compute_type,
            cpu_threads=config.stt_cpu_threads,
            download_root=config.whisper_models_dir,
            local_files_only=True,
            language=config.stt_language,
            hotwords=config.stt_hotwords,
            vad_detector=vad_detector,
            vad_threshold=config.vad_speech_threshold,
            vad_min_speech_ms=config.vad_min_speech_ms,
        )
        kokoro = KokoroONNXTTS(
            models_dir=config.kokoro_models_dir,
            default_voice=config.tts_voice,
            default_speed=config.tts_speed,
        )
        sapi = WindowsSapiTTS(
            temp_dir=config.resolved_cache_dir / "tmp",
            default_speed=config.tts_speed,
        )
        tts = AutoTTSService(mode=config.tts_backend, kokoro=kokoro, os_fallback=sapi)
        player = AudioPlaybackQueue(output_device=config.audio_output_device)
        embedder = FastEmbedCPU(
            model_name=config.embedding_model_id,
            cache_dir=config.fastembed_models_dir,
            threads=config.embedding_cpu_threads,
            local_files_only=True,
        )
        vector_store = ChromaVectorStore(persist_dir=config.vector_index_dir)
        web_service = WebResearchService(
            config=config,
            storage=storage,
            secret_store=secret_store,
        )

    ingestion_service = IngestionService(
        config=config,
        storage=storage,
        embedder=embedder,
        vector_store=vector_store,
    )
    ingestion_service.sync_topic_folders()

    retriever = HybridRetriever(
        storage=storage,
        embedder=embedder,
        vector_store=vector_store,
        config=config,
    )
    prepare_service = PrepareSessionService(
        config=config,
        storage=storage,
        ingestion_service=ingestion_service,
        local_provider=provider,
    )
    context_builder = ContextBuilder(
        max_context_tokens=config.local_context_tokens,
        max_output_tokens=config.local_max_output_tokens or 512,
    )
    note_service = NoteExportService(config=config, storage=storage)
    memory_service = StudyMemoryService(storage=storage)
    vocabulary_service = VocabularyService(storage=storage)
    privacy_guard = PrivacyGuard(config=config, storage=storage)
    router = HybridRouter()
    cloud_provider = CloudAdvisorProvider(
        base_url=config.cloud_base_url,
        api_key=None if args.fake else config.resolve_cloud_api_key(SecretStore()),
        model_id=config.cloud_model_id,
        timeout_seconds=config.cloud_request_timeout_seconds,
    )

    controller = StudyController(
        config=config,
        storage=storage,
        local_provider=provider,
        ingestion_service=ingestion_service,
        retriever=retriever,
        prepare_service=prepare_service,
        context_builder=context_builder,
        web_service=web_service,
        note_service=note_service,
        memory_service=memory_service,
        cloud_provider=cloud_provider,
        privacy_guard=privacy_guard,
        router=router,
        vocabulary_service=vocabulary_service,
    )
    voice_pipeline = VoicePipeline(
        controller=controller,
        recorder=recorder,
        stt=stt,
        tts=tts,
        player=player,
        config=config,
        vad_tracker=vad_tracker,
        vocabulary_service=vocabulary_service,
    )

    qt_app = QApplication(sys.argv)
    qt_app.setApplicationName("Local Study Companion")
    qt_app.setStyle("Fusion")
    apply_carbon_theme(qt_app)
    window = MainWindow(controller, voice_pipeline=voice_pipeline)
    window.show()
    try:
        return int(qt_app.exec())
    finally:
        if hasattr(vector_store, "close"):
            vector_store.close()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
