"""Core headless PySide6 smoke tests: streaming, cancellation, settings, and PTT."""

from __future__ import annotations

from pathlib import Path

from core.controller import StudyController
from providers.fake import FakeLLMProvider, FakeScriptedResponse
from services.audio import AudioPlaybackQueue, FakeAudioRecorder
from services.stt import FakeSTTService
from services.tts import FakeTTSService
from services.voice_pipeline import VoicePipeline
from storage.sqlite import SQLiteStorage
from tests.ui_test_helpers import ensure_qt_app, make_ui_config, pump_events_until
from ui.main_window import MainWindow
from ui.settings import SettingsDialog


def test_main_window_streams_reply_and_updates_diagnostics(tmp_path: Path) -> None:
    app = ensure_qt_app()
    cfg = make_ui_config(tmp_path)
    storage = SQLiteStorage(cfg.db_path)
    provider = FakeLLMProvider(
        model_id="qwen-3.5-4b-fake",
        scripted_responses=[
            FakeScriptedResponse(
                chunks=["Checkpointing ", "persists graph state."],
                reasoning_chunks=["internal reasoning check"],
            )
        ],
    )
    controller = StudyController(config=cfg, storage=storage, local_provider=provider)
    window = MainWindow(controller, auto_check_health=True)

    try:
        assert pump_events_until(app, lambda: "Connected" in window.connection_badge.text())
        assert window.model_combo.currentText() == "qwen-3.5-4b-fake"

        window.input_edit.setText("Does checkpointing need a vector database?")
        window.send_current_input()

        assert pump_events_until(
            app,
            lambda: (not window._streaming_active)
            and ("persists graph state." in window.transcript_view.toPlainText()),
        )
        assert "internal reasoning check" in window.reasoning_view.toPlainText()
        assert "Status: completed" in window.diagnostics_view.toPlainText()
        assert window.stop_btn.isEnabled() is False
        assert window.send_btn.isEnabled() is True
    finally:
        window.close()
        app.processEvents()


def test_main_window_cancel_button_stops_turn(tmp_path: Path) -> None:
    app = ensure_qt_app()
    cfg = make_ui_config(tmp_path)
    storage = SQLiteStorage(cfg.db_path)
    provider = FakeLLMProvider(
        scripted_responses=[
            FakeScriptedResponse(
                chunks=["Chunk1 ", "Chunk2 ", "Chunk3 ", "Chunk4 ", "Chunk5 "],
                delay_per_chunk_seconds=0.05,
            )
        ]
    )
    controller = StudyController(config=cfg, storage=storage, local_provider=provider)
    window = MainWindow(controller, auto_check_health=False)

    try:
        window.input_edit.setText("Stream slowly please")
        window.send_current_input()

        assert pump_events_until(app, lambda: "Chunk1" in window.transcript_view.toPlainText())
        window.stop_generation()

        assert pump_events_until(app, lambda: not window._streaming_active)
        assert "Status: cancelled" in window.diagnostics_view.toPlainText()
    finally:
        window.close()
        app.processEvents()


def test_settings_dialog_returns_edited_values(tmp_path: Path) -> None:
    ensure_qt_app()
    cfg = make_ui_config(tmp_path)
    dialog = SettingsDialog(cfg)
    dialog.base_url_edit.setText("http://127.0.0.1:1234/v1/")
    dialog.model_id_edit.setText("qwen3.5-4b")
    dialog.context_spin.setValue(4096)
    vals = dialog.values()
    assert vals["base_url"] == "http://127.0.0.1:1234/v1"
    assert vals["model_id"] == "qwen3.5-4b"
    assert vals["context_tokens"] == 4096
    assert "tts_backend" in vals
    assert "stt_model_size" in vals
    dialog.close()


def test_main_window_push_to_talk_auto_and_edit_modes(tmp_path: Path) -> None:
    app = ensure_qt_app()
    cfg = make_ui_config(tmp_path)
    storage = SQLiteStorage(cfg.db_path)
    provider = FakeLLMProvider(
        scripted_responses=[
            FakeScriptedResponse(chunks=["Yes, checkpointing saves graph execution state."])
        ]
    )
    controller = StudyController(config=cfg, storage=storage, local_provider=provider)
    recorder = FakeAudioRecorder()
    stt = FakeSTTService(transcript="Checkpointing saves graph state.")
    tts = FakeTTSService()
    player = AudioPlaybackQueue(play_fn=lambda _s, _sr, _d: None, stop_fn=lambda: None)
    voice = VoicePipeline(
        controller=controller, recorder=recorder, stt=stt, tts=tts, player=player, config=cfg
    )
    window = MainWindow(controller, voice_pipeline=voice, auto_check_health=False)

    try:
        # 1. Edit-before-send mode populates input box without calling LLM.
        window.edit_transcript_checkbox.setChecked(True)
        window.toggle_push_to_talk()
        assert window._recording_active is True
        window.toggle_push_to_talk()
        assert pump_events_until(
            app, lambda: window.input_edit.text() == "Checkpointing saves graph state."
        )
        assert len(provider.recorded_requests) == 0

        # 2. Auto-send mode transcribes, streams LLM reply, and synthesizes TTS.
        window.input_edit.clear()
        window.edit_transcript_checkbox.setChecked(False)
        window.toggle_push_to_talk()
        window.toggle_push_to_talk()
        assert pump_events_until(
            app,
            lambda: (not window._streaming_active)
            and ("saves graph execution state." in window.transcript_view.toPlainText()),
        )
        assert len(tts.spoken_clauses) >= 1
        assert "First Audio:" in window.diagnostics_view.toPlainText()
        assert "STT:" in window.diagnostics_view.toPlainText()
    finally:
        window.close()
        app.processEvents()
