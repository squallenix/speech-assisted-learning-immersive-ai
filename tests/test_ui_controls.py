"""Regression tests for Carbon Studio controls, menus, toggles, voice badges, and cloud status."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from app import apply_persisted_settings
from core.controller import StudyController
from core.schemas import InferenceMode, StudyMode
from providers.cloud import CloudAdvisorProvider
from providers.fake import FakeLLMProvider, FakeScriptedResponse
from services.audio import STT_TARGET_SAMPLE_RATE, AudioPlaybackQueue, CapturedAudio, FakeAudioRecorder
from services.stt import FakeSTTService, STTError
from services.tts import FakeTTSService
from services.voice_pipeline import VoicePipeline
from services.web import WebResearchService
from storage.sqlite import SQLiteStorage
from tests.ui_test_helpers import ensure_qt_app, make_ui_config, pump_events_until
from ui.main_window import MainWindow


def test_main_window_voice_feedback_badge_rejection_and_stt_error_reset(tmp_path: Path) -> None:
    app = ensure_qt_app()
    cfg = make_ui_config(tmp_path)
    storage = SQLiteStorage(cfg.db_path)
    controller = StudyController(config=cfg, storage=storage, local_provider=FakeLLMProvider())
    silent = CapturedAudio(
        samples=np.zeros(STT_TARGET_SAMPLE_RATE, dtype=np.float32),
        sample_rate=STT_TARGET_SAMPLE_RATE,
        duration_seconds=1.0,
        rms=0.0,
        peak_rms=0.0,
    )
    stt = FakeSTTService(transcript="Should not be used")
    voice = VoicePipeline(
        controller=controller,
        recorder=FakeAudioRecorder(audio=silent),
        stt=stt,
        tts=FakeTTSService(),
        player=AudioPlaybackQueue(play_fn=lambda _s, _sr, _d: None, stop_fn=lambda: None),
        config=cfg,
    )
    window = MainWindow(controller, voice_pipeline=voice, auto_check_health=False)

    try:
        window.toggle_push_to_talk()
        assert window._recording_active is True
        assert "REC" in window.voice_badge.text()
        window.toggle_push_to_talk()

        assert pump_events_until(
            app, lambda: (not window._streaming_active) and ("Mic silent" in window.voice_badge.text())
        )
        diag = window.diagnostics_view.toPlainText()
        assert "[Audio]" in diag
        assert "[STT]" in diag
        assert "Accepted: False" in diag
        assert window.input_edit.isEnabled() is True
        assert window.send_btn.isEnabled() is True
        assert window.mic_level_bar.value() == 0

        def _boom(*_args, **_kwargs):
            raise STTError("Simulated Whisper failure")

        stt.transcribe = _boom  # type: ignore[method-assign]
        window.toggle_push_to_talk()
        window.toggle_push_to_talk()
        assert pump_events_until(
            app, lambda: (not window._streaming_active) and ("Mic error" in window.voice_badge.text())
        )
        assert window.input_edit.isEnabled() is True
        assert window.send_btn.isEnabled() is True
        assert window.stop_btn.isEnabled() is False
    finally:
        window.close()
        app.processEvents()


def test_main_window_test_button_shows_cloud_connection_status(tmp_path: Path) -> None:
    app = ensure_qt_app()
    cfg = make_ui_config(
        tmp_path,
        cloud_enabled=True,
        cloud_base_url="https://openrouter.ai/api/v1",
        cloud_model_id="nvidia/nemotron-3.5-super-vl:free",
    )
    storage = SQLiteStorage(cfg.db_path)

    class _MockCloudClient:
        def __init__(self) -> None:
            self.models = SimpleNamespace(list=self._list)

        async def _list(self):
            return SimpleNamespace(
                data=[
                    SimpleNamespace(id="other/model-1"),
                    SimpleNamespace(id="nvidia/nemotron-3.5-super-vl:free"),
                ]
            )

    cloud = CloudAdvisorProvider(
        base_url=cfg.cloud_base_url,
        api_key="test-key",
        model_id=cfg.cloud_model_id,
        client=_MockCloudClient(),
    )
    controller = StudyController(
        config=cfg,
        storage=storage,
        local_provider=FakeLLMProvider(model_id="qwen3.5-9b"),
        cloud_provider=cloud,
    )
    window = MainWindow(controller, auto_check_health=False)

    try:
        window.trigger_health_check()
        assert pump_events_until(
            app,
            lambda: ("Connected" in window.connection_badge.text())
            and ("Cloud: Connected" in window.cloud_badge.text()),
        )
        diag = window.diagnostics_view.toPlainText()
        assert "Cloud Advisor: OK" in diag
        assert "nvidia/nemotron-3.5-super-vl:free (in catalog: yes)" in diag

        cfg.cloud_enabled = False
        window.trigger_health_check()
        assert window.cloud_badge.text() == "Cloud: Off"
    finally:
        window.close()
        app.processEvents()


def test_main_window_carbon_studio_theme_and_listening_strip(tmp_path: Path) -> None:
    app = ensure_qt_app()
    cfg = make_ui_config(tmp_path)
    storage = SQLiteStorage(cfg.db_path)
    controller = StudyController(config=cfg, storage=storage, local_provider=FakeLLMProvider())
    voice = VoicePipeline(
        controller=controller,
        recorder=FakeAudioRecorder(),
        stt=FakeSTTService(transcript="Hello"),
        tts=FakeTTSService(),
        player=AudioPlaybackQueue(play_fn=lambda _s, _sr, _d: None, stop_fn=lambda: None),
        config=cfg,
    )
    window = MainWindow(controller, voice_pipeline=voice, auto_check_health=False)
    try:
        assert "#0E0E10" in window.styleSheet()
        assert window.listening_strip.isHidden() is True

        window.toggle_push_to_talk()
        assert window._recording_active is True
        assert window.listening_strip.isHidden() is False
        assert "LISTENING" in window.sidebar_status_label.text()

        window.stop_generation()
        assert window._recording_active is False
        assert window.listening_strip.isHidden() is True
    finally:
        window.close()
        app.processEvents()


def test_main_window_every_button_menu_and_toggle_works(tmp_path: Path) -> None:
    app = ensure_qt_app()
    cfg = make_ui_config(
        tmp_path,
        allow_web_search=False,
        voice_output_enabled=True,
        cloud_enabled=True,
        cloud_base_url="https://openrouter.ai/api/v1",
        cloud_model_id="nvidia/nemotron-3.5-super-vl:free",
    )
    storage = SQLiteStorage(cfg.db_path)
    storage.initialize()
    web = WebResearchService(config=cfg, storage=storage, search_fn=lambda _q, _n: [])
    cloud = CloudAdvisorProvider(base_url=cfg.cloud_base_url, api_key="k", model_id=cfg.cloud_model_id)
    provider = FakeLLMProvider(
        model_id="qwen3.5-9b",
        scripted_responses=[FakeScriptedResponse(chunks=["Exam question: What is thread_id?"])],
    )
    controller = StudyController(
        config=cfg, storage=storage, local_provider=provider, web_service=web, cloud_provider=cloud
    )
    voice = VoicePipeline(
        controller=controller,
        recorder=FakeAudioRecorder(),
        stt=FakeSTTService(),
        tts=FakeTTSService(),
        player=AudioPlaybackQueue(play_fn=lambda _s, _sr, _d: None, stop_fn=lambda: None),
        config=cfg,
    )
    window = MainWindow(controller, voice_pipeline=voice, auto_check_health=False)
    try:
        # Hamburger toggles left sidebar.
        assert window.sidebar_pane.isHidden() is False
        window.hamburger_btn.setChecked(False)
        assert window.sidebar_pane.isHidden() is True
        window.hamburger_btn.setChecked(True)
        assert window.sidebar_pane.isHidden() is False

        # Inspector button and × close button stay synchronized.
        assert window.inspector_pane.isHidden() is False
        window.insp_close_btn.click()
        assert window.inspector_pane.isHidden() is True
        assert window.toggle_right_pane_btn.isChecked() is False
        window.toggle_right_pane_btn.setChecked(True)
        assert window.inspector_pane.isHidden() is False

        # All 5 rail buttons reveal the target panel/tab.
        window.rail_sources_btn.click()
        assert window.right_tabs.currentIndex() == 0
        window.rail_diag_btn.click()
        assert window.right_tabs.currentIndex() == 2
        window.rail_notes_btn.click()
        assert window.right_tabs.currentIndex() == 3
        window.hamburger_btn.setChecked(False)
        window.rail_topics_btn.click()
        assert window.sidebar_pane.isHidden() is False
        assert window.hamburger_btn.isChecked() is True
        window.rail_chats_btn.click()
        assert window.sidebar_pane.isHidden() is False

        # Web & TTS pill toggles sync bidirectionally with Tools menu & backing checkboxes.
        assert window.tools_search_action.isEnabled() is False
        assert window.tools_fetch_action.isEnabled() is False
        window.web_toggle_btn.setChecked(True)
        assert window.allow_web_checkbox.isChecked() is True
        assert controller.config.allow_web_search is True
        assert window.tools_search_action.isEnabled() is True
        assert window.tools_fetch_action.isEnabled() is True

        assert window.tts_toggle_btn.text() == "TTS: On"
        window.tts_toggle_btn.setChecked(False)
        assert window.voice_output_checkbox.isChecked() is False
        assert window.tts_toggle_btn.text() == "TTS: Off"

        window.edit_before_send_action.setChecked(True)
        assert window.edit_transcript_checkbox.isChecked() is True
        window.edit_before_send_action.setChecked(False)
        assert window.edit_transcript_checkbox.isChecked() is False

        # Workspace menu updates mode & label.
        window.study_mode_actions[StudyMode.RESEARCH.value].trigger()
        assert controller.study_mode == StudyMode.RESEARCH
        assert "Research" in window.model_menu_btn.text()

        # Verify Cloud empty-input guidance.
        window.input_edit.clear()
        window.verify_with_cloud_input()
        assert "Type a claim or question" in window.status_bar.currentMessage()

        # Topics broaden toggle syncs with controller.
        window.broaden_scope_action.setChecked(True)
        assert controller.broaden_topic_scope is True
        window.broaden_scope_action.setChecked(False)
        assert controller.broaden_topic_scope is False

        # Ask Exam Question auto-switches to Exam mode and submits.
        window.tools_exam_action.trigger()
        assert controller.study_mode == StudyMode.EXAM
        assert pump_events_until(
            app,
            lambda: (not window._streaming_active)
            and ("Exam question:" in window.transcript_view.toPlainText()),
        )

        # New & Delete session actions work cleanly.
        before_count = window.session_list.count()
        window.new_session_btn.click()
        assert window.session_list.count() == before_count + 1
        window.delete_session_action.trigger()
        assert window.session_list.count() == before_count
    finally:
        window.close()
        app.processEvents()


def test_main_window_persists_menu_toggles_panels_and_model_across_restart(tmp_path: Path) -> None:
    app = ensure_qt_app()
    cfg1 = make_ui_config(
        tmp_path,
        allow_web_search=False,
        voice_output_enabled=True,
        cloud_enabled=True,
        cloud_base_url="https://openrouter.ai/api/v1",
        cloud_model_id="nvidia/nemotron-3.5-super-vl:free",
    )
    storage = SQLiteStorage(cfg1.db_path)
    storage.initialize()
    web1 = WebResearchService(config=cfg1, storage=storage, search_fn=lambda _q, _n: [])
    cloud1 = CloudAdvisorProvider(base_url=cfg1.cloud_base_url, api_key="k", model_id=cfg1.cloud_model_id)
    controller1 = StudyController(
        config=cfg1,
        storage=storage,
        local_provider=FakeLLMProvider(model_id="initial-model"),
        web_service=web1,
        cloud_provider=cloud1,
    )
    voice1 = VoicePipeline(
        controller=controller1,
        recorder=FakeAudioRecorder(),
        stt=FakeSTTService(),
        tts=FakeTTSService(),
        player=AudioPlaybackQueue(play_fn=lambda _s, _sr, _d: None, stop_fn=lambda: None),
        config=cfg1,
    )
    win1 = MainWindow(controller1, voice_pipeline=voice1, auto_check_health=False)
    try:
        # Change menus, toggles, panels, tab, and model.
        win1.hamburger_btn.setChecked(False)
        win1.toggle_right_pane_btn.setChecked(False)
        win1.right_tabs.setCurrentIndex(2)
        win1.study_mode_actions[StudyMode.RESEARCH.value].trigger()
        win1.inference_mode_actions[InferenceMode.HYBRID_MANUAL.value].trigger()
        assert win1.inference_mode_pill.text() == "Hybrid Manual"
        win1.web_toggle_btn.setChecked(True)
        win1.tts_toggle_btn.setChecked(False)
        win1.listening_edit_checkbox.setChecked(True)
        assert win1.edit_transcript_checkbox.isChecked() is True
        assert win1.edit_before_send_action.isChecked() is True
        win1.broaden_scope_action.setChecked(True)
        win1._select_model_from_menu("qwen3.5-9b-custom")
        storage.set_setting("cloud.enabled", True)
        # Verify Speech Pipeline labels exist in Diagnostics tab.
        assert win1.pipeline_stt_label.text() == "--"
        assert win1.pipeline_llm_label.text() == "--"
        assert win1.pipeline_tts_label.text() == "--"
    finally:
        win1.close()
        app.processEvents()

    # Simulate app restart on a fresh config + controller + window pointing to same SQLite DB.
    cfg2 = make_ui_config(
        tmp_path,
        local_model_id="env-default-model",
        allow_web_search=False,
        voice_output_enabled=True,
        cloud_enabled=False,
    )
    apply_persisted_settings(cfg2, storage)
    assert cfg2.local_model_id == "qwen3.5-9b-custom"
    assert cfg2.cloud_enabled is True
    assert cfg2.allow_web_search is True
    assert cfg2.voice_output_enabled is False
    assert cfg2.default_mode == InferenceMode.HYBRID_MANUAL.value

    web2 = WebResearchService(config=cfg2, storage=storage, search_fn=lambda _q, _n: [])
    cloud2 = CloudAdvisorProvider(base_url=cfg2.cloud_base_url, api_key="k", model_id=cfg2.cloud_model_id)
    controller2 = StudyController(
        config=cfg2,
        storage=storage,
        local_provider=FakeLLMProvider(model_id=cfg2.local_model_id),
        web_service=web2,
        cloud_provider=cloud2,
    )
    voice2 = VoicePipeline(
        controller=controller2,
        recorder=FakeAudioRecorder(),
        stt=FakeSTTService(),
        tts=FakeTTSService(),
        player=AudioPlaybackQueue(play_fn=lambda _s, _sr, _d: None, stop_fn=lambda: None),
        config=cfg2,
    )
    win2 = MainWindow(controller2, voice_pipeline=voice2, auto_check_health=False)
    try:
        assert win2.sidebar_pane.isHidden() is True
        assert win2.hamburger_btn.isChecked() is False
        assert win2.inspector_pane.isHidden() is True
        assert win2.toggle_right_pane_btn.isChecked() is False
        assert win2.right_tabs.currentIndex() == 2
        assert controller2.study_mode == StudyMode.RESEARCH
        assert "Research" in win2.model_menu_btn.text()
        assert "qwen3.5-9b-custom" in win2.model_menu_btn.text()
        assert controller2.inference_mode == InferenceMode.HYBRID_MANUAL
        assert win2.inference_mode_pill.text() == "Hybrid Manual"
        assert win2.web_toggle_btn.isChecked() is True
        assert win2.tts_toggle_btn.isChecked() is False
        assert win2.tts_toggle_btn.text() == "TTS: Off"
        assert win2.edit_transcript_checkbox.isChecked() is True
        assert win2.edit_before_send_action.isChecked() is True
        assert win2.listening_edit_checkbox.isChecked() is True
        assert win2.broaden_scope_action.isChecked() is True
        assert controller2.broaden_topic_scope is True
    finally:
        win2.close()
        app.processEvents()


def test_knowledge_stack_toggle_icons_and_kokoro_voice_select(tmp_path: Path) -> None:
    from services.tts import list_kokoro_voices
    from ui.icons import svg_icon
    from ui.settings import SettingsDialog

    app = ensure_qt_app()
    assert not svg_icon("mic").isNull()
    assert not svg_icon("eye-off").isNull()

    cfg = make_ui_config(tmp_path)
    storage = SQLiteStorage(cfg.db_path)
    storage.initialize()
    controller = StudyController(config=cfg, storage=storage, local_provider=FakeLLMProvider())
    win1 = MainWindow(controller, auto_check_health=False)
    try:
        assert win1.knowledge_stack_box.isHidden() is False
        assert win1.show_knowledge_stack_action.isChecked() is True
        assert win1.sessions_show_ks_action.isChecked() is True

        # Hide via header button — syncs both menu checkboxes.
        win1.hide_knowledge_stack_btn.click()
        assert win1.knowledge_stack_box.isHidden() is True
        assert win1.show_knowledge_stack_action.isChecked() is False
        assert win1.sessions_show_ks_action.isChecked() is False
    finally:
        win1.close()
        app.processEvents()

    # Hidden state persists across restart; clicking Topics rail button reveals it again.
    win2 = MainWindow(controller, auto_check_health=False)
    try:
        assert win2.knowledge_stack_box.isHidden() is True
        assert win2.show_knowledge_stack_action.isChecked() is False
        win2.rail_topics_btn.click()
        assert win2.knowledge_stack_box.isHidden() is False
        assert win2.show_knowledge_stack_action.isChecked() is True
        assert win2.sessions_show_ks_action.isChecked() is True
    finally:
        win2.close()
        app.processEvents()

    # Kokoro voice dropdown must be non-editable and return exact voice IDs.
    real_models = Path("models/kokoro")
    if real_models.is_dir():
        cfg.models_dir = Path("models")
    voices = list_kokoro_voices(cfg.kokoro_models_dir)
    assert "af_heart" in voices and "am_fenrir" in voices
    dialog = SettingsDialog(cfg)
    try:
        assert dialog.tts_voice_combo.isEditable() is False
        data_values = [dialog.tts_voice_combo.itemData(i) for i in range(dialog.tts_voice_combo.count())]
        assert "af_heart" in data_values
        assert "am_fenrir" in data_values
        fenrir_idx = data_values.index("am_fenrir")
        dialog.tts_voice_combo.setCurrentIndex(fenrir_idx)
        assert dialog.values()["tts_voice"] == "am_fenrir"
    finally:
        dialog.close()


def test_rehear_voice_button_appears_and_replays_when_tts_off(tmp_path: Path) -> None:
    import re
    from PySide6.QtCore import QUrl

    app = ensure_qt_app()
    cfg = make_ui_config(tmp_path, voice_output_enabled=False)
    storage = SQLiteStorage(cfg.db_path)
    storage.initialize()
    provider = FakeLLMProvider(
        model_id="qwen3.5-9b",
        scripted_responses=[FakeScriptedResponse(chunks=["Perplexity measures model surprise."])],
    )
    controller = StudyController(config=cfg, storage=storage, local_provider=provider)
    tts = FakeTTSService()
    voice = VoicePipeline(
        controller=controller,
        recorder=FakeAudioRecorder(),
        stt=FakeSTTService(),
        tts=tts,
        player=AudioPlaybackQueue(play_fn=lambda _s, _sr, _d: None, stop_fn=lambda: None),
        config=cfg,
    )
    window = MainWindow(controller, voice_pipeline=voice, auto_check_health=False)
    try:
        window.input_edit.setText("What is perplexity?")
        window.send_current_input()
        assert pump_events_until(
            app,
            lambda: (not window._streaming_active)
            and ("Re-hear voice" in window.transcript_view.toPlainText()),
        )
        assert tts.spoken_clauses == []
        html = window.transcript_view.toHtml()
        match = re.search(r"replay://msg/(\d+)", html)
        assert match is not None
        msg_id = int(match.group(1))

        window.transcript_view.anchorClicked.emit(QUrl(f"replay://msg/{msg_id}"))
        assert pump_events_until(
            app,
            lambda: any("Perplexity measures model surprise." in c for c in tts.spoken_clauses)
            and window._replaying_message_id is None,
        )
        assert window.stop_btn.isEnabled() is False
    finally:
        window.close()
        app.processEvents()
