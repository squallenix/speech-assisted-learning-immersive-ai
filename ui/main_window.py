"""Main PySide6 desktop window for Local Study Companion (Carbon Studio layout)."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QCloseEvent, QColor, QFont, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import QInputDialog, QMainWindow, QMessageBox, QPushButton

from core.controller import StudyController, TurnMetrics
from core.schemas import InferenceMode, MessageStatus, ProviderHealth, StudyMode
from services.privacy import FIRST_USE_CLOUD_DISCLOSURE
from services.stt import STTResult
from services.text_normalizer import normalize_user_input
from services.voice_pipeline import VoicePipeline
from ui.formatters import (
    format_health_diagnostics,
    format_turn_diagnostics,
    format_tutor_message_html,
    format_tutor_stream_header_html,
    format_user_message_html,
)
from ui.icons import svg_icon
from ui.layout_builder import build_main_window_ui
from ui.settings import SettingsDialog
from ui.study_mixin import StudyActionsMixin
from ui.theme import PRIMARY, SUCCESS, TEXT, TEXT_MUTED, apply_carbon_theme, pill_style
from ui.voice_mixin import VoiceWindowMixin
from ui.workers import AsyncControllerWorker


class MainWindow(QMainWindow, VoiceWindowMixin, StudyActionsMixin):
    """Streamlined Carbon Studio desktop window coordinating local voice, RAG & cloud."""

    def __init__(
        self,
        controller: StudyController,
        *,
        voice_pipeline: VoicePipeline | None = None,
        auto_check_health: bool = True,
        parent: Any | None = None,
    ) -> None:
        super().__init__(parent)
        self.controller = controller
        self.voice_pipeline = voice_pipeline
        self.worker = AsyncControllerWorker(controller, voice_pipeline=voice_pipeline, parent=self)

        self._streaming_active = False
        self._recording_active = False
        self._preparing_active = False
        self._active_ui_turn_id: str | None = None
        self._active_stream_buffer: list[str] = []
        self._active_reasoning_buffer: list[str] = []
        self._current_session_id: int | None = None
        self._current_topic_id: int | None = controller.active_topic_id
        self._last_stt_result: STTResult | None = None
        self._last_local_health: ProviderHealth | None = None
        self._last_cloud_health: ProviderHealth | None = None
        self._last_web_query: str = ""
        self._restoring_ui_state = False
        self._replaying_message_id: int | None = None
        self._message_text_by_id: dict[int, str] = {}

        self._mic_meter_timer = QTimer(self)
        self._mic_meter_timer.setInterval(50)
        self._mic_meter_timer.timeout.connect(self._update_mic_meter)

        self.setWindowTitle("Local Study Companion")
        self.resize(1140, 700)
        self.setMinimumSize(900, 580)
        apply_carbon_theme(self)

        build_main_window_ui(self)
        self._connect_signals()

        self.worker.start_loop()
        self._populate_topics_list(self.controller.list_topics())
        self._restore_ui_state()
        self._refresh_sessions_list(select_first=True)
        self._refresh_misconceptions_list()
        if auto_check_health:
            self.trigger_health_check()

    def _set_active_rail(self, active_btn: QPushButton) -> None:
        for btn in self._rail_buttons:
            is_active = btn is active_btn
            btn.setProperty("active", is_active)
            icon_name = btn.property("iconName")
            if icon_name:
                btn.setIcon(
                    svg_icon(
                        str(icon_name),
                        color=PRIMARY if is_active else TEXT_MUTED,
                        active_color=PRIMARY,
                        size=18,
                    )
                )
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def _connect_signals(self) -> None:
        self.send_btn.clicked.connect(self.send_current_input)
        self.input_edit.returnPressed.connect(self.send_current_input)
        self.stop_btn.clicked.connect(self.stop_generation)
        self.ptt_btn.clicked.connect(self.toggle_push_to_talk)
        self.refresh_models_btn.clicked.connect(self.trigger_health_check)
        self.settings_btn.clicked.connect(self.open_settings)
        self.new_session_btn.clicked.connect(self.create_new_session)
        self.delete_session_btn.clicked.connect(self.delete_selected_session)
        self.refresh_topics_btn.clicked.connect(self.sync_topics)
        self.prepare_session_btn.clicked.connect(self.prepare_selected_topic)
        self.local_only_checkbox.toggled.connect(self._on_local_only_toggled)
        self.broaden_scope_checkbox.toggled.connect(self._on_broaden_scope_toggled)
        self.topic_list.currentItemChanged.connect(self._on_topic_item_changed)
        self.session_list.currentItemChanged.connect(self._on_session_item_changed)
        self.study_mode_combo.currentIndexChanged.connect(self._on_study_mode_changed)
        self.inference_combo.currentIndexChanged.connect(self._on_inference_mode_changed)
        self.model_combo.currentTextChanged.connect(self._on_model_changed)
        self.verify_cloud_btn.clicked.connect(self.verify_with_cloud_input)
        self.skip_cloud_btn.clicked.connect(self.skip_cloud_advisory)

        self.worker.health_checked.connect(self._on_health_checked)
        self.worker.cloud_health_checked.connect(self._on_cloud_health_checked)
        self.worker.text_delta.connect(self._on_text_delta)
        self.worker.reasoning_delta.connect(self._on_reasoning_delta)
        self.worker.state_changed.connect(self._on_state_changed)
        self.worker.turn_finished.connect(self._on_turn_finished)
        self.worker.error_occurred.connect(self._on_error_occurred)
        self.worker.transcript_ready.connect(self._on_transcript_ready)
        self.worker.stt_finished.connect(self._on_stt_finished)
        self.worker.voice_status.connect(self._on_voice_status)
        self.worker.topics_updated.connect(self._on_topics_updated)
        self.worker.prepare_progress.connect(self._on_prepare_progress)
        self.worker.prepare_finished.connect(self._on_prepare_finished)
        self.worker.web_results_ready.connect(self._on_web_results_ready)
        self.worker.replay_started.connect(self._on_replay_started)
        self.worker.replay_finished.connect(self._on_replay_finished)
        self.transcript_view.anchorClicked.connect(self._on_transcript_anchor_clicked)

        self.allow_web_checkbox.toggled.connect(self._on_allow_web_toggled)
        self.web_toggle_btn.toggled.connect(self._on_web_pill_toggled)
        self.voice_output_checkbox.toggled.connect(self._on_tts_checkbox_toggled)
        self.tts_toggle_btn.toggled.connect(self._on_tts_pill_toggled)
        self.edit_transcript_checkbox.toggled.connect(self._sync_edit_action_from_checkbox)
        self.edit_before_send_action.toggled.connect(self._sync_edit_checkbox_from_action)
        self.listening_edit_checkbox.toggled.connect(self._sync_edit_from_listening_strip)

        self.research_web_btn.clicked.connect(self.prompt_web_search)
        self.fetch_url_btn.clicked.connect(self.prompt_fetch_url)
        self.exam_question_btn.clicked.connect(self.ask_exam_question)
        self.tools_search_action.triggered.connect(self.prompt_web_search)
        self.tools_fetch_action.triggered.connect(self.prompt_fetch_url)
        self.tools_exam_action.triggered.connect(self.ask_exam_question)
        self.tools_verify_cloud_action.triggered.connect(lambda: self.verify_with_cloud_input())

        self.hamburger_btn.toggled.connect(self._on_toggle_sidebar)
        self.toggle_right_pane_btn.toggled.connect(self._on_toggle_inspector_checked)
        self.right_tabs.currentChanged.connect(self._on_inspector_tab_changed)
        self.hide_knowledge_stack_btn.clicked.connect(lambda: self._set_knowledge_stack_visible(False))
        self.show_knowledge_stack_action.toggled.connect(lambda checked: self._set_knowledge_stack_visible(checked))
        self.sessions_show_ks_action.toggled.connect(lambda checked: self._set_knowledge_stack_visible(checked))

        self.delete_session_action.triggered.connect(self.delete_selected_session)
        self.export_session_action.triggered.connect(self.export_current_session_note)
        self.scan_topics_action.triggered.connect(self.sync_topics)
        self.local_only_action.toggled.connect(lambda checked: self.local_only_checkbox.setChecked(checked))
        self.broaden_scope_action.toggled.connect(lambda checked: self.broaden_scope_checkbox.setChecked(checked))

        self.study_mode_group.triggered.connect(self._on_study_mode_action)
        self.inference_mode_group.triggered.connect(self._on_inference_mode_action)
        self.menu_refresh_action.triggered.connect(self.trigger_health_check)
        self.menu_scan_action.triggered.connect(self.sync_topics)
        self.menu_export_action.triggered.connect(self.export_current_session_note)
        self.menu_settings_action.triggered.connect(self.open_settings)

        self.add_mc_btn.clicked.connect(self.prompt_add_misconception)
        self.resolve_mc_btn.clicked.connect(self.resolve_selected_misconception)
        self.delete_mc_btn.clicked.connect(self.delete_selected_misconception)
        self.export_note_btn.clicked.connect(self.export_current_session_note)
        self.save_web_source_btn.clicked.connect(self.save_latest_web_source)
        self.save_learn_sources_btn.clicked.connect(lambda: self.save_and_learn_web_sources())

        self.rail_chats_btn.clicked.connect(self._rail_show_chats)
        self.rail_topics_btn.clicked.connect(self._rail_show_topics)
        self.rail_sources_btn.clicked.connect(lambda: self._rail_open_inspector_tab(0, self.rail_sources_btn))
        self.rail_diag_btn.clicked.connect(lambda: self._rail_open_inspector_tab(2, self.rail_diag_btn))
        self.rail_notes_btn.clicked.connect(lambda: self._rail_open_inspector_tab(3, self.rail_notes_btn))

    # --- Menu & Toggle Sync + Persistence ---

    def _save_ui_setting(self, key: str, value: Any) -> None:
        if self._restoring_ui_state:
            return
        self.controller.storage.set_setting(key, value)

    def _restore_ui_state(self) -> None:
        """Restore saved menu, toggle, panel, tab, topic, and window-size preferences from SQLite."""
        self._restoring_ui_state = True
        try:
            storage = self.controller.storage

            saved_size = storage.get_setting("ui.window_size")
            if (
                isinstance(saved_size, list)
                and len(saved_size) == 2
                and all(isinstance(v, int) for v in saved_size)
            ):
                min_sz = self.minimumSize()
                self.resize(max(min_sz.width(), saved_size[0]), max(min_sz.height(), saved_size[1]))

            saved_model = storage.get_setting("local.model_id")
            if isinstance(saved_model, str) and saved_model.strip():
                model_id = saved_model.strip()
                self.model_combo.blockSignals(True)
                if self.model_combo.findText(model_id) == -1:
                    self.model_combo.addItem(model_id)
                self.model_combo.setCurrentText(model_id)
                self.model_combo.blockSignals(False)
                self.controller.set_local_model(model_id, persist=False)

            saved_study_mode = storage.get_setting("ui.study_mode")
            if isinstance(saved_study_mode, str):
                idx = self.study_mode_combo.findData(saved_study_mode)
                if idx >= 0:
                    self.study_mode_combo.blockSignals(True)
                    self.study_mode_combo.setCurrentIndex(idx)
                    self.study_mode_combo.blockSignals(False)
                    self.controller.set_study_mode(StudyMode(saved_study_mode), persist=False)
                    act = self.study_mode_actions.get(saved_study_mode)
                    if act is not None:
                        act.blockSignals(True)
                        act.setChecked(True)
                        act.blockSignals(False)

            saved_inf = storage.get_setting("inference.mode")
            if isinstance(saved_inf, str) and saved_inf in {"local", "hybrid_manual", "hybrid_auto"}:
                if saved_inf == "local" or self.controller.config.cloud_enabled:
                    idx = self.inference_combo.findData(saved_inf)
                    if idx >= 0:
                        self.inference_combo.blockSignals(True)
                        self.inference_combo.setCurrentIndex(idx)
                        self.inference_combo.blockSignals(False)
                        self.controller.inference_mode = InferenceMode(saved_inf)
                        self.controller.config.default_mode = saved_inf  # type: ignore[assignment]
                        act = self.inference_mode_actions.get(saved_inf)
                        if act is not None:
                            act.blockSignals(True)
                            act.setChecked(True)
                            act.blockSignals(False)

            saved_tts = storage.get_setting("ui.tts_enabled")
            if isinstance(saved_tts, bool):
                self.controller.config.voice_output_enabled = saved_tts
                self.voice_output_checkbox.blockSignals(True)
                self.voice_output_checkbox.setChecked(saved_tts)
                self.voice_output_checkbox.blockSignals(False)
                self.tts_toggle_btn.blockSignals(True)
                self.tts_toggle_btn.setChecked(saved_tts)
                self.tts_toggle_btn.setText("TTS: On" if saved_tts else "TTS: Off")
                self.tts_toggle_btn.setIcon(
                    svg_icon("volume-2" if saved_tts else "volume-x", color=TEXT_MUTED, active_color=PRIMARY, size=13)
                )
                self.tts_toggle_btn.blockSignals(False)

            saved_edit = storage.get_setting("ui.edit_before_send")
            if isinstance(saved_edit, bool):
                self._apply_edit_before_send(saved_edit, persist=False)

            saved_broaden = storage.get_setting("ui.broaden_topic_scope")
            if isinstance(saved_broaden, bool):
                self.controller.broaden_topic_scope = saved_broaden
                for w in (self.broaden_scope_checkbox, self.broaden_scope_action):
                    w.blockSignals(True)
                    w.setChecked(saved_broaden)
                    w.blockSignals(False)

            saved_sidebar = storage.get_setting("ui.sidebar_visible")
            if isinstance(saved_sidebar, bool):
                self.sidebar_pane.setVisible(saved_sidebar)
                self.hamburger_btn.blockSignals(True)
                self.hamburger_btn.setChecked(saved_sidebar)
                self.hamburger_btn.blockSignals(False)

            saved_ks = storage.get_setting("ui.knowledge_stack_visible")
            if isinstance(saved_ks, bool):
                self._set_knowledge_stack_visible(saved_ks, persist=False)

            saved_inspector = storage.get_setting("ui.inspector_visible")
            if isinstance(saved_inspector, bool):
                self.inspector_pane.setVisible(saved_inspector)
                self.toggle_right_pane_btn.blockSignals(True)
                self.toggle_right_pane_btn.setChecked(saved_inspector)
                self.toggle_right_pane_btn.blockSignals(False)

            saved_tab = storage.get_setting("ui.inspector_tab")
            if isinstance(saved_tab, int) and 0 <= saved_tab < self.right_tabs.count():
                self.right_tabs.blockSignals(True)
                self.right_tabs.setCurrentIndex(saved_tab)
                self.right_tabs.blockSignals(False)

            saved_topic_id = storage.get_setting("ui.active_topic_id")
            if isinstance(saved_topic_id, int):
                for row in range(self.topic_list.count()):
                    item = self.topic_list.item(row)
                    if item is not None and item.data(Qt.ItemDataRole.UserRole) == saved_topic_id:
                        self.topic_list.setCurrentRow(row)
                        break

            self._update_model_menu_label()
        finally:
            self._restoring_ui_state = False

    def _update_model_menu_label(self) -> None:
        model = (self.controller.selected_model_id or self.model_combo.currentText() or "Select model").strip()
        if len(model) > 22:
            model = model[:19] + "..."
        mode_labels = {
            StudyMode.DISCUSSION.value: "Discussion",
            StudyMode.RESEARCH.value: "Research",
            StudyMode.EXAM.value: "Exam",
        }
        self.model_menu_btn.setText(f"{model} · {mode_labels.get(self.controller.study_mode.value, 'Discussion')} ▾")
        if hasattr(self, "inference_mode_pill"):
            inf_labels = {
                InferenceMode.LOCAL.value: "Local Only",
                InferenceMode.HYBRID_MANUAL.value: "Hybrid Manual",
                InferenceMode.HYBRID_AUTO.value: "Hybrid Auto",
            }
            self.inference_mode_pill.setText(
                inf_labels.get(self.controller.inference_mode.value, "Local Only")
            )

    def _rebuild_models_submenu(self) -> None:
        self.models_submenu.clear()
        current = (self.controller.selected_model_id or self.model_combo.currentText()).strip()
        items = [self.model_combo.itemText(i) for i in range(self.model_combo.count())]
        if current and current not in items:
            items.insert(0, current)
        if not items:
            empty_act = self.models_submenu.addAction("(No models detected — click Test / Refresh)")
            empty_act.setEnabled(False)
        else:
            for model_id in items:
                act = QAction(model_id, self)
                act.setCheckable(True)
                act.setChecked(model_id == current)
                act.triggered.connect(lambda _checked=False, m=model_id: self._select_model_from_menu(m))
                self.models_submenu.addAction(act)
        self.models_submenu.addSeparator()
        custom_act = self.models_submenu.addAction("Enter Custom Model ID...")
        custom_act.triggered.connect(self._prompt_custom_model_id)

    def _select_model_from_menu(self, model_id: str) -> None:
        if self.model_combo.findText(model_id) == -1:
            self.model_combo.addItem(model_id)
        self.model_combo.setCurrentText(model_id)
        self._update_model_menu_label()

    def _prompt_custom_model_id(self) -> None:
        val, ok = QInputDialog.getText(
            self,
            "Custom Local Model ID",
            "Model identifier loaded in LM Studio:",
            text=self.controller.selected_model_id or self.model_combo.currentText(),
        )
        if ok and val.strip():
            self._select_model_from_menu(val.strip())

    def _on_study_mode_action(self, action: QAction) -> None:
        idx = self.study_mode_combo.findData(action.data())
        if idx >= 0:
            self.study_mode_combo.setCurrentIndex(idx)

    def _on_inference_mode_action(self, action: QAction) -> None:
        idx = self.inference_combo.findData(action.data())
        if idx >= 0:
            self.inference_combo.setCurrentIndex(idx)

    def _on_toggle_sidebar(self, visible: bool) -> None:
        self.sidebar_pane.setVisible(visible)
        self._save_ui_setting("ui.sidebar_visible", bool(visible))

    def _set_inspector_visible(self, visible: bool) -> None:
        self.inspector_pane.setVisible(visible)
        self.toggle_right_pane_btn.blockSignals(True)
        self.toggle_right_pane_btn.setChecked(visible)
        self.toggle_right_pane_btn.blockSignals(False)
        self._save_ui_setting("ui.inspector_visible", bool(visible))

    def _on_toggle_inspector_checked(self, visible: bool) -> None:
        self.inspector_pane.setVisible(visible)
        self._save_ui_setting("ui.inspector_visible", bool(visible))

    def _on_inspector_tab_changed(self, index: int) -> None:
        if index >= 0:
            self._save_ui_setting("ui.inspector_tab", int(index))

    def _on_web_pill_toggled(self, checked: bool) -> None:
        if self.allow_web_checkbox.isChecked() != checked:
            self.allow_web_checkbox.setChecked(checked)

    def _on_allow_web_toggled(self, checked: bool) -> None:
        self.controller.set_allow_web_search(checked)
        self.web_toggle_btn.blockSignals(True)
        self.web_toggle_btn.setChecked(checked)
        self.web_toggle_btn.blockSignals(False)
        has_web = self.controller.web_service is not None
        for ctrl in (self.research_web_btn, self.fetch_url_btn, self.tools_search_action, self.tools_fetch_action):
            ctrl.setEnabled(has_web and checked)

    def _on_tts_pill_toggled(self, checked: bool) -> None:
        if self.voice_output_checkbox.isChecked() != checked:
            self.voice_output_checkbox.setChecked(checked)
        self.tts_toggle_btn.setText("TTS: On" if checked else "TTS: Off")
        self.tts_toggle_btn.setIcon(
            svg_icon("volume-2" if checked else "volume-x", color=TEXT_MUTED, active_color=PRIMARY, size=13)
        )
        self.controller.config.voice_output_enabled = bool(checked)
        self._save_ui_setting("ui.tts_enabled", bool(checked))

    def _on_tts_checkbox_toggled(self, checked: bool) -> None:
        self.tts_toggle_btn.blockSignals(True)
        self.tts_toggle_btn.setChecked(checked)
        self.tts_toggle_btn.setText("TTS: On" if checked else "TTS: Off")
        self.tts_toggle_btn.setIcon(
            svg_icon("volume-2" if checked else "volume-x", color=TEXT_MUTED, active_color=PRIMARY, size=13)
        )
        self.tts_toggle_btn.blockSignals(False)
        self.controller.config.voice_output_enabled = bool(checked)
        self._save_ui_setting("ui.tts_enabled", bool(checked))

    def _apply_edit_before_send(self, checked: bool, *, persist: bool = True) -> None:
        for widget in (
            self.edit_transcript_checkbox,
            self.edit_before_send_action,
            self.listening_edit_checkbox,
        ):
            widget.blockSignals(True)
            widget.setChecked(checked)
            widget.blockSignals(False)
        if persist:
            self._save_ui_setting("ui.edit_before_send", bool(checked))

    def _sync_edit_action_from_checkbox(self, checked: bool) -> None:
        self._apply_edit_before_send(checked)

    def _sync_edit_checkbox_from_action(self, checked: bool) -> None:
        self._apply_edit_before_send(checked)

    def _sync_edit_from_listening_strip(self, checked: bool) -> None:
        self._apply_edit_before_send(checked)

    def _set_knowledge_stack_visible(self, visible: bool, *, persist: bool = True) -> None:
        show = bool(visible)
        self.knowledge_stack_box.setVisible(show)
        for act in (self.show_knowledge_stack_action, self.sessions_show_ks_action):
            act.blockSignals(True)
            act.setChecked(show)
            act.blockSignals(False)
        if persist:
            self._save_ui_setting("ui.knowledge_stack_visible", show)

    def _rail_show_chats(self) -> None:
        self.sidebar_pane.setVisible(True)
        self.hamburger_btn.blockSignals(True)
        self.hamburger_btn.setChecked(True)
        self.hamburger_btn.blockSignals(False)
        self._save_ui_setting("ui.sidebar_visible", True)
        self.session_list.setFocus()
        self._set_active_rail(self.rail_chats_btn)

    def _rail_show_topics(self) -> None:
        self.sidebar_pane.setVisible(True)
        self.hamburger_btn.blockSignals(True)
        self.hamburger_btn.setChecked(True)
        self.hamburger_btn.blockSignals(False)
        self._save_ui_setting("ui.sidebar_visible", True)
        self._set_knowledge_stack_visible(True)
        self.topic_list.setFocus()
        self._set_active_rail(self.rail_topics_btn)

    def _rail_open_inspector_tab(self, tab_index: int, btn: QPushButton) -> None:
        self._set_inspector_visible(True)
        self.right_tabs.setCurrentIndex(tab_index)
        self._set_active_rail(btn)

    # --- Health, Settings & Turn Control ---

    def _set_cloud_badge(self, text: str, *, tone: str = "off", tooltip: str = "") -> None:
        self.cloud_badge.setText(text)
        self.cloud_badge.setStyleSheet(pill_style(tone, compact=True))
        if tooltip:
            self.cloud_badge.setToolTip(tooltip)

    def trigger_health_check(self) -> None:
        self.connection_badge.setText("Checking...")
        self.connection_badge.setStyleSheet(pill_style("checking", compact=True))
        self.worker.request_health_check()
        if self.controller.config.cloud_enabled and self.controller.cloud_provider is not None:
            self._set_cloud_badge("Cloud: Checking...", tone="checking", tooltip=f"Checking {self.controller.config.cloud_base_url}")
            self.worker.request_cloud_health_check()
        else:
            self._last_cloud_health = None
            self._set_cloud_badge("Cloud: Off", tone="off", tooltip="Cloud advisor is disabled in Settings.")

    def open_settings(self) -> None:
        dialog = SettingsDialog(
            self.controller.config,
            parent=self,
            vocabulary_service=getattr(self.controller, "vocabulary_service", None),
        )
        if dialog.exec() != SettingsDialog.DialogCode.Accepted:
            return
        vals = dialog.values()
        self.controller.update_local_settings(
            base_url=vals["base_url"],
            model_id=vals["model_id"],
            context_tokens=vals["context_tokens"],
            temperature=vals["temperature"],
            max_output_tokens=vals["max_output_tokens"],
            reasoning_effort=vals.get("local_reasoning_effort"),
            reasoning_effort_specified=("local_reasoning_effort" in vals),
        )
        if self.voice_pipeline is not None:
            self.voice_pipeline.update_voice_settings(
                input_device=vals["audio_input_device"],
                output_device=vals["audio_output_device"],
                stt_model_size=vals["stt_model_size"],
                stt_language=vals.get("stt_language"),
                stt_hotwords=vals["stt_hotwords"],
                tts_backend=vals["tts_backend"],
                tts_voice=vals["tts_voice"],
                tts_speed=vals["tts_speed"],
                tts_prosody_enabled=vals.get("tts_prosody_enabled"),
                save_raw_audio=vals.get("save_raw_audio"),
                vad_speech_threshold=vals.get("vad_speech_threshold"),
                language_specified=("stt_language" in vals),
            )
            self.controller.storage.set_setting("voice.stt_model_size", vals.get("stt_model_size") or "base.en")
            self.controller.storage.set_setting("voice.stt_language", vals.get("stt_language") or "auto")
            self.controller.storage.set_setting("voice.stt_hotwords", vals.get("stt_hotwords") or "")
            self.controller.storage.set_setting("voice.tts_backend", vals.get("tts_backend") or "auto")
            self.controller.storage.set_setting("voice.tts_voice", vals.get("tts_voice") or "af_heart")
            self.controller.storage.set_setting("voice.tts_speed", float(vals.get("tts_speed", 1.0)))
            self.controller.storage.set_setting("voice.tts_prosody_enabled", bool(vals.get("tts_prosody_enabled", True)))
            self.controller.storage.set_setting("voice.vad_enabled", bool(vals.get("vad_enabled", False)))
            self.controller.storage.set_setting("voice.vad_barge_in_enabled", bool(vals.get("vad_barge_in_enabled", False)))
            self.controller.storage.set_setting("voice.vad_speech_threshold", float(vals.get("vad_speech_threshold", 0.35)))
            self.controller.storage.set_setting("voice.save_raw_audio", bool(vals.get("save_raw_audio", False)))
            self.controller.storage.set_setting("voice.audio_input_device", vals.get("audio_input_device"))
            self.controller.storage.set_setting("voice.audio_output_device", vals.get("audio_output_device"))
        if "experimental_kv_cache_quant" in vals:
            self.controller.config.experimental_kv_cache_quant = vals["experimental_kv_cache_quant"]
            self.controller.storage.set_setting(
                "experimental.kv_cache_quant", str(vals["experimental_kv_cache_quant"])
            )
        if vals["model_id"]:
            self.model_combo.setCurrentText(vals["model_id"])
        if "allow_web_search" in vals:
            self.allow_web_checkbox.setChecked(bool(vals["allow_web_search"]))
        if "search_academic_enabled" in vals and hasattr(self.controller, "update_search_settings"):
            self.controller.update_search_settings(
                academic_enabled=bool(vals["search_academic_enabled"]),
                searxng_base_url=str(vals.get("searxng_base_url") or ""),
                tavily_api_key=vals.get("tavily_api_key"),
            )
        if "cloud_enabled" in vals:
            self.controller.update_cloud_settings(
                enabled=bool(vals["cloud_enabled"]),
                base_url=str(vals["cloud_base_url"]),
                model_id=str(vals["cloud_model_id"]),
                timeout_seconds=float(vals["cloud_timeout_seconds"]),
                api_key=vals.get("cloud_api_key"),
            )
            cloud_on = self.controller.cloud_provider is not None and self.controller.config.cloud_enabled
            self.verify_cloud_btn.setEnabled(cloud_on)
            self.tools_verify_cloud_action.setEnabled(cloud_on)
        self._update_model_menu_label()
        self.trigger_health_check()

    def _prepare_for_turn_ui(self) -> None:
        self._streaming_active = True
        self._active_ui_turn_id = None
        self._active_stream_buffer = []
        self._active_reasoning_buffer = []
        self.reasoning_view.clear()
        self.send_btn.setEnabled(False)
        self.input_edit.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.stop_btn.setVisible(True)

    def _reset_turn_ui(self) -> None:
        self._streaming_active = False
        self._recording_active = False
        self._mic_meter_timer.stop()
        self.mic_level_bar.setValue(0)
        self.ptt_btn.setText("Speak (Ctrl+Space)")
        self._set_speak_recording_style(False)
        self.sidebar_status_label.setText("IDLE · Local-only")
        self._sidebar_dot.setStyleSheet(f"color: {SUCCESS}; font-size: 10px;")
        self.send_btn.setEnabled(True)
        self.input_edit.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.stop_btn.setVisible(False)

    def send_current_input(self) -> None:
        text = normalize_user_input(self.input_edit.text()).strip()
        if not text or self._streaming_active or self._recording_active:
            return
        self.input_edit.clear()
        if self._current_session_id is None:
            self._current_session_id = self.controller.create_session("New Study Session")
            self._refresh_sessions_list(select_session_id=self._current_session_id)
        self._prepare_for_turn_ui()
        self._append_transcript_block("You", text, role="user")
        self._begin_assistant_stream_block()
        speak = bool(self.voice_pipeline is not None and self.voice_output_checkbox.isChecked())
        self.worker.submit_turn(text, session_id=self._current_session_id, speak_output=speak)

    def ask_exam_question(self) -> None:
        if self._streaming_active or self._recording_active:
            return
        if self.controller.study_mode != StudyMode.EXAM:
            idx = self.study_mode_combo.findData(StudyMode.EXAM.value)
            if idx >= 0:
                self.study_mode_combo.setCurrentIndex(idx)
            else:
                self.controller.set_study_mode(StudyMode.EXAM)
        self.controller.reset_exam_state()
        self.input_edit.setText("Ask me one focused exam question on the active topic.")
        self.send_current_input()

    def stop_generation(self) -> None:
        if self._streaming_active or self._recording_active or self._replaying_message_id is not None:
            self.worker.cancel_turn()
            if self._recording_active:
                self._reset_turn_ui()
            if self._replaying_message_id is not None:
                self._on_replay_finished(self._replaying_message_id)
            self.status_bar.showMessage("Cancelling current turn...")

    # --- Transcript & Rendering ---

    def _append_transcript_block(
        self,
        speaker: str,
        text: str,
        *,
        role: str,
        status: str = "completed",
        message_id: int | None = None,
    ) -> None:
        block = (
            format_user_message_html(speaker, text)
            if role == "user"
            else format_tutor_message_html(
                speaker,
                text,
                status,
                message_id=message_id,
                is_replaying=(message_id is not None and message_id == self._replaying_message_id),
            )
        )
        self.transcript_view.append(block)
        self._scroll_transcript_bottom()

    def _on_transcript_anchor_clicked(self, url: QUrl) -> None:
        if url.scheme() != "replay":
            return
        raw_id = url.path().strip("/")
        if raw_id.isdigit():
            self.replay_message(int(raw_id))

    def replay_message(self, message_id: int) -> None:
        if self._replaying_message_id == message_id:
            self.worker.cancel_turn()
            self._replaying_message_id = None
            if not self._streaming_active and not self._recording_active:
                self.stop_btn.setEnabled(False)
                self.stop_btn.setVisible(False)
            if self._current_session_id is not None:
                self._render_session_transcript(self._current_session_id, preserve_scroll=True)
            self.status_bar.showMessage("Voice replay stopped.")
            return
        if self._streaming_active or self._recording_active:
            self.status_bar.showMessage("Wait for the active turn to finish before replaying voice.")
            return
        if self.voice_pipeline is None or not self.voice_pipeline.tts.is_available():
            self.status_bar.showMessage("Voice playback is not available.")
            return
        text = self._message_text_by_id.get(message_id)
        if not text and self._current_session_id is not None:
            for msg in self.controller.get_session_messages(self._current_session_id):
                if int(msg["id"]) == message_id:
                    text = str(msg["content"])
                    self._message_text_by_id[message_id] = text
                    break
        if not text or not text.strip():
            self.status_bar.showMessage("No text found to replay.")
            return
        self.worker.replay_message_audio(message_id, text)

    def _on_replay_started(self, message_id: int) -> None:
        self._replaying_message_id = message_id
        self.stop_btn.setEnabled(True)
        self.stop_btn.setVisible(True)
        self.status_bar.showMessage("Replaying voice...")
        if self._current_session_id is not None:
            self._render_session_transcript(self._current_session_id, preserve_scroll=True)

    def _on_replay_finished(self, message_id: int) -> None:
        if self._replaying_message_id == message_id:
            self._replaying_message_id = None
        if not self._streaming_active and not self._recording_active:
            self.stop_btn.setEnabled(False)
            self.stop_btn.setVisible(False)
            self.status_bar.showMessage("IDLE | Local-only mode")
        if self._current_session_id is not None:
            self._render_session_transcript(self._current_session_id, preserve_scroll=True)

    def _body_char_format(self) -> QTextCharFormat:
        fmt = QTextCharFormat()
        fmt.setForeground(QColor(TEXT))
        fmt.setFontWeight(QFont.Weight.Normal)
        fmt.setFontPointSize(11)
        return fmt

    def _begin_assistant_stream_block(self) -> None:
        self.transcript_view.append(format_tutor_stream_header_html())
        cursor = self.transcript_view.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertBlock()
        cursor.setCharFormat(self._body_char_format())
        self.transcript_view.setTextCursor(cursor)

    def _scroll_transcript_bottom(self) -> None:
        cursor = self.transcript_view.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.transcript_view.setTextCursor(cursor)

    # --- Core Signal Slots ---

    def _on_model_changed(self, text: str) -> None:
        if text.strip():
            self.controller.set_local_model(text.strip())
        self._update_model_menu_label()

    def _on_study_mode_changed(self, _index: int) -> None:
        mode_val = self.study_mode_combo.currentData()
        if not mode_val:
            return
        mode = StudyMode(str(mode_val))
        self.controller.set_study_mode(mode)
        act = self.study_mode_actions.get(mode.value)
        if act is not None:
            act.blockSignals(True)
            act.setChecked(True)
            act.blockSignals(False)
        self._update_model_menu_label()

    def _on_inference_mode_changed(self, _index: int) -> None:
        val = self.inference_combo.currentData()
        if not val:
            return
        mode = InferenceMode(str(val))
        try:
            self.controller.set_inference_mode(mode)
            target_mode = mode.value
            self.status_bar.showMessage(f"Inference mode: {mode.value} (local always speaks)")
        except ValueError as exc:
            self.inference_combo.blockSignals(True)
            self.inference_combo.setCurrentIndex(0)
            self.inference_combo.blockSignals(False)
            target_mode = InferenceMode.LOCAL.value
            self.status_bar.showMessage(str(exc))
        act = self.inference_mode_actions.get(target_mode)
        if act is not None:
            act.blockSignals(True)
            act.setChecked(True)
            act.blockSignals(False)
        self._update_model_menu_label()

    def _render_health_diagnostics(self) -> None:
        text = format_health_diagnostics(
            self._last_local_health,
            self._last_cloud_health,
            local_base_url=self.controller.config.local_base_url,
            local_is_loopback=self.controller.config.local_url_is_loopback,
            selected_model_id=self.controller.selected_model_id or "",
            cloud_enabled=self.controller.config.cloud_enabled,
            cloud_base_url=self.controller.config.cloud_base_url,
            cloud_model_id=self.controller.config.cloud_model_id,
            inference_mode_value=self.controller.inference_mode.value,
            stt_info=self.voice_pipeline.stt.backend_name if self.voice_pipeline else "disabled",
            tts_info=self.voice_pipeline.tts.backend_name if self.voice_pipeline else "disabled",
        )
        self.diagnostics_view.setPlainText(text)

    def _on_health_checked(self, health: ProviderHealth) -> None:
        self._last_local_health = health
        if health.ok:
            count = len(health.available_models)
            latency = f"{health.latency_ms:.0f} ms" if health.latency_ms is not None else "?"
            if count > 0:
                self.connection_badge.setText(f"Connected · {latency}")
                self.connection_badge.setToolTip(
                    f"Local LM Studio Endpoint: {health.base_url}\nModels ({count}): {', '.join(health.available_models[:10])}"
                )
                self.connection_badge.setStyleSheet(pill_style("ok", compact=True))
            else:
                self.connection_badge.setText(f"No model · {latency}")
                self.connection_badge.setToolTip(f"Endpoint: {health.base_url}\nNo model loaded in LM Studio.")
                self.connection_badge.setStyleSheet(pill_style("warn", compact=True))

            current = self.controller.selected_model_id or (health.selected_model or "")
            self.model_combo.blockSignals(True)
            self.model_combo.clear()
            for model in health.available_models:
                self.model_combo.addItem(model)
            if current:
                if self.model_combo.findText(current) == -1:
                    self.model_combo.addItem(current)
                self.model_combo.setCurrentText(current)
                self.controller.set_local_model(current, persist=False)
            self.model_combo.blockSignals(False)
            self._update_model_menu_label()
        else:
            self.connection_badge.setText("Local: Offline")
            self.connection_badge.setStyleSheet(pill_style("error", compact=True))
        self._render_health_diagnostics()

    def _on_cloud_health_checked(self, health: ProviderHealth) -> None:
        self._last_cloud_health = health
        if health.ok:
            latency = f"{health.latency_ms:.0f} ms" if health.latency_ms is not None else "?"
            sel = health.selected_model or self.controller.config.cloud_model_id or "(none)"
            tooltip = (
                f"Endpoint: {health.base_url}\n"
                f"Selected model: {sel}\n"
                f"Latency: {latency}\n"
                f"Available models returned: {len(health.available_models)}"
            )
            self._set_cloud_badge("Cloud: Connected", tone="ok", tooltip=tooltip)
        else:
            self._set_cloud_badge("Cloud: Error", tone="error", tooltip=health.error or "Connection failed")
        self._render_health_diagnostics()

    def _on_text_delta(self, turn_id: str, chunk: str) -> None:
        if not self._streaming_active:
            return
        if self._active_ui_turn_id is None:
            self._active_ui_turn_id = turn_id
        elif turn_id != self._active_ui_turn_id:
            return
        self._active_stream_buffer.append(chunk)
        cursor = self.transcript_view.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText(chunk, self._body_char_format())
        self.transcript_view.setTextCursor(cursor)

    def _on_reasoning_delta(self, turn_id: str, chunk: str) -> None:
        if not self._streaming_active:
            return
        if self._active_ui_turn_id is not None and turn_id != self._active_ui_turn_id:
            return
        self._active_reasoning_buffer.append(chunk)
        self.reasoning_view.insertPlainText(chunk)

    def _confirm_cloud_preview(self, user_text: str) -> bool:
        if self.controller.privacy_guard is None:
            return False
        if self.controller.privacy_guard.is_topic_approved_for_session(self._current_topic_id):
            return True
        outbound = self.controller.preview_cloud_outbound(user_text, [])
        if outbound.blocked_reason:
            QMessageBox.warning(self, "Cloud Blocked (Privacy)", outbound.blocked_reason)
            return False
        msg = QMessageBox(self)
        msg.setWindowTitle("Approve Outbound Cloud Context")
        msg.setText(FIRST_USE_CLOUD_DISCLOSURE)
        msg.setInformativeText("Approve sending this sanitized context to your cloud advisor?")
        msg.setDetailedText(outbound.preview_text)
        approve_btn = msg.addButton("Approve for Topic Session", QMessageBox.ButtonRole.AcceptRole)
        msg.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        msg.exec()
        if msg.clickedButton() == approve_btn:
            self.controller.privacy_guard.acknowledge_consent()
            self.controller.privacy_guard.approve_topic_for_session(self._current_topic_id)
            return True
        return False

    def verify_with_cloud_input(self, *, cloud_approved: bool | None = None) -> None:
        text = normalize_user_input(self.input_edit.text()).strip()
        if self._streaming_active or self._recording_active:
            return
        if not self.controller.config.cloud_enabled or self.controller.cloud_provider is None:
            self.status_bar.showMessage("Enable cloud advisor in Settings first.")
            return
        if not text:
            self.status_bar.showMessage("Type a claim or question first to verify with Cloud.")
            self.input_edit.setFocus()
            return
        approved = cloud_approved if cloud_approved is not None else self._confirm_cloud_preview(text)
        if not approved:
            self.status_bar.showMessage("Cloud verification cancelled; running local-only instead.")
            return
        self.input_edit.clear()
        if self._current_session_id is None:
            self._current_session_id = self.controller.create_session("New Study Session")
            self._refresh_sessions_list(select_session_id=self._current_session_id)
        self._prepare_for_turn_ui()
        self._append_transcript_block("You", text, role="user")
        self._begin_assistant_stream_block()
        self.worker.submit_turn(
            text, session_id=self._current_session_id, speak_output=False, verify_with_cloud=True, cloud_approved=True
        )

    def skip_cloud_advisory(self) -> None:
        if self.worker.skip_cloud():
            self.skip_cloud_btn.setEnabled(False)
            self.status_bar.showMessage("Skipping cloud advisory — continuing locally...")

    def _on_state_changed(self, state_value: str) -> None:
        is_advising = state_value == "advising"
        self.skip_cloud_btn.setEnabled(is_advising)
        self.skip_cloud_btn.setVisible(is_advising)
        self.sidebar_status_label.setText(f"{state_value.upper()} · {self.controller.inference_mode.value}")
        self.status_bar.showMessage(f"{state_value.upper()} | {self.controller.inference_mode.value}")

    def _on_error_occurred(self, _turn_id: str, message: str) -> None:
        was_recording = self._recording_active
        self._preparing_active = False
        self.prepare_session_btn.setEnabled(self._current_topic_id is not None)
        if self._streaming_active or self._recording_active:
            self._reset_turn_ui()
        if was_recording or "microphone" in message.lower() or "stt" in message.lower():
            self._set_voice_badge("Mic error", tone="error")
        self.status_bar.showMessage(f"ERROR: {message}")

    def _on_turn_finished(self, metrics: TurnMetrics) -> None:
        self._reset_turn_ui()
        self.skip_cloud_btn.setEnabled(False)
        self.skip_cloud_btn.setVisible(False)
        self.input_edit.setFocus()

        self._current_session_id = metrics.session_id
        self._refresh_sessions_list(select_session_id=metrics.session_id)
        if metrics.evidence_passages or metrics.retrieval_coverage is not None or metrics.web_search_query is not None:
            self._render_sources_panel(
                metrics.evidence_passages, coverage=metrics.retrieval_coverage, retrieval_ms=metrics.retrieval_ms
            )

        if metrics.advisory_packet is not None:
            self.advisory_view.setPlainText(metrics.advisory_packet.model_dump_json(indent=2))
        elif metrics.cloud_fallback_reason:
            self.advisory_view.setPlainText(f"[{metrics.cloud_status or 'fallback'}] {metrics.cloud_fallback_reason}")
        else:
            self.advisory_view.setPlainText("Cloud advisor not consulted for this turn.")

        if metrics.web_search_query is not None:
            self._last_web_query = metrics.web_search_query
        self._refresh_web_save_buttons()

        stt_log = None
        if metrics.stt_ms is not None and self._last_stt_result is not None:
            stt_log = self._last_stt_result.format_diagnostic_log()
            self._last_stt_result = None
        self.diagnostics_view.setPlainText(format_turn_diagnostics(metrics, stt_diagnostic_log=stt_log))
        if hasattr(self, "pipeline_stt_label"):
            self.pipeline_stt_label.setText(f"{metrics.stt_ms:.0f} ms" if metrics.stt_ms is not None else "--")
            llm_ms = metrics.ttft_ms if metrics.ttft_ms is not None else metrics.total_latency_ms
            self.pipeline_llm_label.setText(f"{llm_ms:.0f} ms" if llm_ms is not None else "--")
            self.pipeline_tts_label.setText(
                f"{metrics.first_audio_ms:.0f} ms" if metrics.first_audio_ms is not None else "--"
            )

        if metrics.status == MessageStatus.ERROR and metrics.error:
            self.status_bar.showMessage(f"Local model error: {metrics.error}")
        elif metrics.status == MessageStatus.CANCELLED:
            self.status_bar.showMessage("Turn cancelled — ready for next message.")
        else:
            self.status_bar.showMessage("IDLE | Local-only mode (turn saved)")

    def closeEvent(self, event: QCloseEvent) -> None:
        self._save_ui_setting("ui.window_size", [int(self.width()), int(self.height())])
        self._mic_meter_timer.stop()
        self.worker.stop_loop()
        super().closeEvent(event)
