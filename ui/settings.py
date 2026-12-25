"""Tabbed settings dialog for Local Study Companion (balanced for standard & HiDPI screens)."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from config import AppConfig, is_loopback_url
from services.audio import list_audio_devices
from services.tts import format_kokoro_voice_label, list_kokoro_voices
from services.vad import create_vad_detector
from ui.theme import BORDER, ERROR, SUCCESS, SURFACE_LOWEST, TEXT_MUTED, apply_carbon_theme


def _make_form_tab() -> tuple[QWidget, QFormLayout]:
    tab = QWidget()
    form = QFormLayout(tab)
    form.setContentsMargins(12, 12, 12, 12)
    form.setVerticalSpacing(10)
    form.setHorizontalSpacing(14)
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
    return tab, form


def _make_path_label(path_text: str) -> QLineEdit:
    field = QLineEdit(path_text)
    field.setReadOnly(True)
    field.setCursorPosition(0)
    field.setToolTip(path_text)
    field.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    field.setStyleSheet(
        f"color: {TEXT_MUTED}; background: {SURFACE_LOWEST}; border: 1px solid {BORDER}; border-radius: 6px; padding: 4px 6px;"
    )
    return field


class SettingsDialog(QDialog):
    """Editable local inference, voice, cloud, vocabulary, and storage settings in compact tabs."""

    def __init__(
        self,
        config: AppConfig,
        parent: Any | None = None,
        *,
        vocabulary_service: Any | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Local Study Companion — Settings")
        self.resize(700, 540)
        self.setMinimumSize(600, 440)
        apply_carbon_theme(self)
        self._config = config
        self._vocabulary_service = vocabulary_service

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        self.tabs = QTabWidget()

        # --- Tab 1: Local LLM ---
        llm_tab, llm_form = _make_form_tab()

        self.base_url_edit = QLineEdit(config.local_base_url)
        self.base_url_edit.textChanged.connect(self._update_loopback_hint)
        llm_form.addRow("Local LM Studio URL:", self.base_url_edit)

        self.loopback_hint = QLabel("")
        self.loopback_hint.setWordWrap(True)
        llm_form.addRow("", self.loopback_hint)

        self.model_id_edit = QLineEdit(config.local_model_id)
        self.model_id_edit.setPlaceholderText("Leave empty to auto-select loaded model")
        llm_form.addRow("Local Model ID:", self.model_id_edit)

        self.context_spin = QSpinBox()
        self.context_spin.setRange(1024, 131072)
        self.context_spin.setSingleStep(1024)
        self.context_spin.setValue(config.local_context_tokens)
        llm_form.addRow("Context Budget (tokens):", self.context_spin)

        self.temperature_spin = QDoubleSpinBox()
        self.temperature_spin.setRange(0.0, 2.0)
        self.temperature_spin.setSingleStep(0.05)
        self.temperature_spin.setDecimals(2)
        self.temperature_spin.setValue(
            config.local_temperature if config.local_temperature is not None else 0.3
        )
        llm_form.addRow("Temperature:", self.temperature_spin)

        self.max_tokens_spin = QSpinBox()
        self.max_tokens_spin.setRange(32, 8192)
        self.max_tokens_spin.setSingleStep(64)
        self.max_tokens_spin.setValue(config.local_max_output_tokens or 512)
        llm_form.addRow("Max Output Tokens:", self.max_tokens_spin)

        self.reasoning_effort_combo = QComboBox()
        self.reasoning_effort_combo.setEditable(True)
        for effort_label, effort_val in (
            ("Model default (unset)", ""),
            ("none (fastest for Qwen 3.5)", "none"),
            ("low", "low"),
            ("medium", "medium"),
            ("high", "high"),
        ):
            self.reasoning_effort_combo.addItem(effort_label, effort_val)
        cur_effort = config.local_reasoning_effort or ""
        matched = False
        for idx in range(self.reasoning_effort_combo.count()):
            if self.reasoning_effort_combo.itemData(idx) == cur_effort:
                self.reasoning_effort_combo.setCurrentIndex(idx)
                matched = True
                break
        if not matched:
            self.reasoning_effort_combo.setCurrentText(cur_effort)
        llm_form.addRow("Reasoning Effort:", self.reasoning_effort_combo)

        self.tabs.addTab(llm_tab, "Local LLM")

        # --- Tab 2: Voice & Audio ---
        voice_tab, voice_form = _make_form_tab()
        inputs, outputs = list_audio_devices()

        self.input_device_combo = QComboBox()
        self.input_device_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.input_device_combo.setMinimumContentsLength(16)
        self.input_device_combo.setMinimumWidth(220)
        self.input_device_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.input_device_combo.addItem("System Default", None)
        for dev in inputs:
            self.input_device_combo.addItem(f"[{dev.index}] {dev.name}", dev.index)
        self._select_combo_data(self.input_device_combo, config.audio_input_device)
        voice_form.addRow("Input Microphone:", self.input_device_combo)

        self.output_device_combo = QComboBox()
        self.output_device_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.output_device_combo.setMinimumContentsLength(16)
        self.output_device_combo.setMinimumWidth(220)
        self.output_device_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.output_device_combo.addItem("System Default", None)
        for dev in outputs:
            self.output_device_combo.addItem(f"[{dev.index}] {dev.name}", dev.index)
        self._select_combo_data(self.output_device_combo, config.audio_output_device)
        voice_form.addRow("Output Speaker:", self.output_device_combo)

        self.stt_model_combo = QComboBox()
        self.stt_model_combo.setEditable(True)
        for model in ("base.en", "small.en", "base", "small", "medium"):
            self.stt_model_combo.addItem(model)
        self.stt_model_combo.setCurrentText(config.stt_model_size)
        voice_form.addRow("STT Model (CPU INT8):", self.stt_model_combo)

        self.stt_language_combo = QComboBox()
        self.stt_language_combo.addItem("English (en)", "en")
        self.stt_language_combo.addItem("Auto-detect (multilingual)", "")
        self._select_combo_data(self.stt_language_combo, config.stt_language or "")
        voice_form.addRow("STT Language:", self.stt_language_combo)

        self.stt_hotwords_edit = QLineEdit(config.stt_hotwords)
        self.stt_hotwords_edit.setPlaceholderText("Optional terms, e.g. LangGraph, BM25, RRF")
        voice_form.addRow("STT Hotwords:", self.stt_hotwords_edit)

        self.tts_backend_combo = QComboBox()
        self.tts_backend_combo.addItem("Auto (Kokoro, else OS voice)", "auto")
        self.tts_backend_combo.addItem("Kokoro ONNX (CPU)", "kokoro")
        self.tts_backend_combo.addItem("Windows SAPI (OS fallback)", "os")
        self.tts_backend_combo.addItem("Off", "off")
        self._select_combo_data(self.tts_backend_combo, config.tts_backend)
        voice_form.addRow("TTS Backend:", self.tts_backend_combo)

        self.tts_voice_combo = QComboBox()
        self.tts_voice_combo.setEditable(False)
        available_voices = list_kokoro_voices(config.kokoro_models_dir)
        cur_voice = (config.tts_voice or "af_heart").strip()
        if cur_voice and cur_voice not in available_voices:
            available_voices = [cur_voice, *available_voices]
        for voice in available_voices:
            self.tts_voice_combo.addItem(format_kokoro_voice_label(voice), voice)
        self._select_combo_data(self.tts_voice_combo, cur_voice)
        voice_form.addRow("Kokoro Voice:", self.tts_voice_combo)

        self.tts_speed_spin = QDoubleSpinBox()
        self.tts_speed_spin.setRange(0.50, 2.00)
        self.tts_speed_spin.setSingleStep(0.05)
        self.tts_speed_spin.setDecimals(2)
        self.tts_speed_spin.setValue(config.tts_speed)
        voice_form.addRow("Speech Speed:", self.tts_speed_spin)

        self.tts_prosody_checkbox = QCheckBox("Natural prosody && smooth click-free pauses")
        self.tts_prosody_checkbox.setChecked(bool(getattr(config, "tts_prosody_enabled", True)))
        voice_form.addRow("Prosody:", self.tts_prosody_checkbox)

        self.vad_enabled_checkbox = QCheckBox("Enable optional hands-free VAD (use headphones)")
        self.vad_enabled_checkbox.setChecked(config.vad_enabled)
        voice_form.addRow("VAD:", self.vad_enabled_checkbox)

        self.vad_barge_in_checkbox = QCheckBox("Allow VAD barge-in interruption")
        self.vad_barge_in_checkbox.setChecked(config.vad_barge_in_enabled)
        voice_form.addRow("", self.vad_barge_in_checkbox)

        self.vad_threshold_spin = QDoubleSpinBox()
        self.vad_threshold_spin.setRange(0.05, 0.95)
        self.vad_threshold_spin.setSingleStep(0.05)
        self.vad_threshold_spin.setDecimals(2)
        self.vad_threshold_spin.setValue(config.vad_speech_threshold)
        voice_form.addRow("VAD Speech Threshold:", self.vad_threshold_spin)

        vad_detector_info = create_vad_detector(config.silero_vad_model_path, allow_bundled_silero=True)
        vad_hint = QLabel(f"Active VAD backend: {vad_detector_info.backend_name}")
        vad_hint.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
        voice_form.addRow("", vad_hint)

        self.save_raw_audio_checkbox = QCheckBox(
            "Save debug WAV inside study_data/audio_debug/ (off by default)"
        )
        self.save_raw_audio_checkbox.setChecked(config.save_raw_audio)
        voice_form.addRow("Voice Debug WAV:", self.save_raw_audio_checkbox)

        self.tabs.addTab(voice_tab, "Voice && Audio")

        # --- Tab 3: Cloud & Privacy ---
        cloud_tab, cloud_form = _make_form_tab()

        self.cloud_enabled_checkbox = QCheckBox("Enable optional cloud advisor (local always speaks)")
        self.cloud_enabled_checkbox.setChecked(config.cloud_enabled)
        cloud_form.addRow("Cloud Advisor:", self.cloud_enabled_checkbox)

        self.cloud_base_url_edit = QLineEdit(config.cloud_base_url)
        cloud_form.addRow("Cloud Base URL:", self.cloud_base_url_edit)

        self.cloud_model_id_edit = QLineEdit(config.cloud_model_id)
        self.cloud_model_id_edit.setPlaceholderText("Copy exact model ID from NVIDIA Build model card")
        cloud_form.addRow("Cloud Model ID:", self.cloud_model_id_edit)

        self.cloud_api_key_edit = QLineEdit()
        self.cloud_api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.cloud_api_key_edit.setPlaceholderText("Saved to Windows Credential Manager (never SQLite)")
        cloud_form.addRow("Cloud API Key:", self.cloud_api_key_edit)

        self.cloud_timeout_spin = QSpinBox()
        self.cloud_timeout_spin.setRange(5, 120)
        self.cloud_timeout_spin.setValue(int(round(config.cloud_request_timeout_seconds)))
        cloud_form.addRow("Cloud Timeout (s):", self.cloud_timeout_spin)

        cloud_notice = QLabel(
            "Selected claims & permitted excerpts leave device under provider terms. "
            "No raw audio, whole folders, secrets, or paid fallback."
        )
        cloud_notice.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
        cloud_notice.setWordWrap(True)
        cloud_form.addRow("", cloud_notice)

        self.allow_web_checkbox = QCheckBox("Allow optional web search && URL fetching")
        self.allow_web_checkbox.setChecked(config.allow_web_search)
        cloud_form.addRow("Web Research:", self.allow_web_checkbox)

        self.search_academic_checkbox = QCheckBox("Academic APIs (arXiv, OpenAlex, Crossref — free)")
        self.search_academic_checkbox.setChecked(bool(getattr(config, "search_academic_enabled", True)))
        cloud_form.addRow("", self.search_academic_checkbox)

        self.tavily_api_key_edit = QLineEdit()
        self.tavily_api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.tavily_api_key_edit.setPlaceholderText("Optional Tavily key (Windows Credential Manager)")
        cloud_form.addRow("Tavily API Key:", self.tavily_api_key_edit)

        self.searxng_url_edit = QLineEdit(str(getattr(config, "searxng_base_url", "") or ""))
        self.searxng_url_edit.setPlaceholderText("Optional self-hosted URL, e.g. http://127.0.0.1:8080")
        cloud_form.addRow("SearXNG Base URL:", self.searxng_url_edit)

        self.tabs.addTab(cloud_tab, "Cloud && Privacy")

        # --- Tab 4: Vocabulary & Pronunciation ---
        vocab_tab = QWidget()
        vocab_layout = QVBoxLayout(vocab_tab)
        vocab_layout.setContentsMargins(12, 12, 12, 12)
        vocab_layout.setSpacing(8)
        vocab_hint = QLabel(
            "Confirmed terms feed dynamic Whisper hotwords and optional aliases. "
            "Pronunciation overrides apply ONLY to spoken TTS, never displayed text."
        )
        vocab_hint.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
        vocab_hint.setWordWrap(True)
        vocab_layout.addWidget(vocab_hint)

        self.vocab_list = QListWidget()
        vocab_layout.addWidget(self.vocab_list, stretch=1)

        vocab_form = QFormLayout()
        vocab_form.setVerticalSpacing(6)
        self.vocab_term_edit = QLineEdit()
        self.vocab_term_edit.setPlaceholderText("Canonical term, e.g. Test-Time Training")
        vocab_form.addRow("Term:", self.vocab_term_edit)

        self.vocab_alias_edit = QLineEdit()
        self.vocab_alias_edit.setPlaceholderText("Optional STT aliases, comma-separated (e.g. TTL, TTT)")
        vocab_form.addRow("Aliases:", self.vocab_alias_edit)

        self.vocab_pron_edit = QLineEdit()
        self.vocab_pron_edit.setPlaceholderText("Optional spoken override for TTS (e.g. Ess-Que-Lite)")
        vocab_form.addRow("Spoken TTS:", self.vocab_pron_edit)
        vocab_layout.addLayout(vocab_form)

        vocab_btn_row = QHBoxLayout()
        self.vocab_add_btn = QPushButton("Add / Update")
        self.vocab_add_btn.clicked.connect(self._on_vocab_add)
        self.vocab_remove_btn = QPushButton("Remove Selected")
        self.vocab_remove_btn.clicked.connect(self._on_vocab_remove)
        has_vocab = self._vocabulary_service is not None
        self.vocab_add_btn.setEnabled(has_vocab)
        self.vocab_remove_btn.setEnabled(has_vocab)
        vocab_btn_row.addWidget(self.vocab_add_btn)
        vocab_btn_row.addWidget(self.vocab_remove_btn)
        vocab_btn_row.addStretch(1)
        vocab_layout.addLayout(vocab_btn_row)
        self._refresh_vocab_list()

        self.tabs.addTab(vocab_tab, "Vocabulary")

        # --- Tab 4: Storage & Advanced ---
        storage_tab, storage_form = _make_form_tab()

        storage_form.addRow("Study Data Dir:", _make_path_label(str(config.study_data_dir.resolve())))
        storage_form.addRow("Generated Notes Dir:", _make_path_label(str(config.generated_notes_dir.resolve())))
        storage_form.addRow("Cache Dir:", _make_path_label(str(config.resolved_cache_dir)))
        storage_form.addRow("Models Dir:", _make_path_label(str(config.resolved_models_dir)))

        exp_note = QLabel("Experimental inference flags are separated from baseline defaults.")
        exp_note.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
        exp_note.setWordWrap(True)
        storage_form.addRow("", exp_note)

        self.exp_kv_combo = QComboBox()
        for val in ("default", "q8_0", "q4_0"):
            self.exp_kv_combo.addItem(val, val)
        self._select_combo_data(self.exp_kv_combo, config.experimental_kv_cache_quant)
        storage_form.addRow("Experimental KV Quant:", self.exp_kv_combo)

        self.tabs.addTab(storage_tab, "Storage && Advanced")
        self.tabs.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        layout.addWidget(self.tabs, stretch=1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        ok_btn = buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok_btn is not None:
            ok_btn.setObjectName("primaryPill")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._update_loopback_hint(self.base_url_edit.text())

    @staticmethod
    def _select_combo_data(combo: QComboBox, target: Any) -> None:
        for idx in range(combo.count()):
            if combo.itemData(idx) == target:
                combo.setCurrentIndex(idx)
                return

    def _update_loopback_hint(self, text: str) -> None:
        if is_loopback_url(text):
            self.loopback_hint.setText("Loopback address (local-only, no external exposure).")
            self.loopback_hint.setStyleSheet(f"color: {SUCCESS}; font-size: 11px;")
        else:
            self.loopback_hint.setText("Warning: Non-loopback URL. Ensure this endpoint is trusted.")
            self.loopback_hint.setStyleSheet(f"color: {ERROR}; font-size: 11px;")

    def _resolved_reasoning_effort(self) -> str | None:
        idx = self.reasoning_effort_combo.currentIndex()
        text = self.reasoning_effort_combo.currentText().strip()
        if idx >= 0 and self.reasoning_effort_combo.itemText(idx) == text:
            data = self.reasoning_effort_combo.itemData(idx)
            cleaned = str(data or "").strip()
        else:
            cleaned = text
        return cleaned or None

    def _refresh_vocab_list(self) -> None:
        self.vocab_list.clear()
        if self._vocabulary_service is None:
            return
        pron_by_display = {
            str(p.get("display_text") or "").lower(): str(p.get("spoken_override") or "")
            for p in self._vocabulary_service.list_pronunciations()
        }
        for ent in self._vocabulary_service.list_entities():
            name = str(ent.get("canonical_name") or "")
            aliases = ent.get("aliases") or []
            parts = [name]
            if aliases:
                parts.append(f"aliases: {', '.join(aliases)}")
            pron = pron_by_display.get(name.lower())
            if pron:
                parts.append(f"say: '{pron}'")
            item = QListWidgetItem("  |  ".join(parts))
            item.setData(Qt.ItemDataRole.UserRole, int(ent["id"]))
            self.vocab_list.addItem(item)

    def _on_vocab_add(self) -> None:
        if self._vocabulary_service is None:
            return
        term = self.vocab_term_edit.text().strip()
        if not term:
            return
        self._vocabulary_service.add_or_update_entry(
            term,
            alias=self.vocab_alias_edit.text().strip() or None,
            spoken_override=self.vocab_pron_edit.text().strip() or None,
        )
        self.vocab_term_edit.clear()
        self.vocab_alias_edit.clear()
        self.vocab_pron_edit.clear()
        self._refresh_vocab_list()

    def _on_vocab_remove(self) -> None:
        if self._vocabulary_service is None:
            return
        selected = self.vocab_list.currentItem()
        if selected is None:
            return
        entity_id = selected.data(Qt.ItemDataRole.UserRole)
        if entity_id is not None:
            self._vocabulary_service.delete_entity(int(entity_id))
            self._refresh_vocab_list()

    def values(self) -> dict[str, Any]:
        return {
            "base_url": self.base_url_edit.text().strip().rstrip("/"),
            "model_id": self.model_id_edit.text().strip(),
            "context_tokens": int(self.context_spin.value()),
            "temperature": round(float(self.temperature_spin.value()), 2),
            "max_output_tokens": int(self.max_tokens_spin.value()),
            "local_reasoning_effort": self._resolved_reasoning_effort(),
            "audio_input_device": self.input_device_combo.currentData(),
            "audio_output_device": self.output_device_combo.currentData(),
            "stt_model_size": self.stt_model_combo.currentText().strip() or "base.en",
            "stt_language": str(self.stt_language_combo.currentData() or "").strip() or None,
            "stt_hotwords": self.stt_hotwords_edit.text().strip(),
            "tts_backend": str(self.tts_backend_combo.currentData() or "auto"),
            "tts_voice": str(self.tts_voice_combo.currentData() or self.tts_voice_combo.currentText() or "af_heart").strip(),
            "tts_speed": round(float(self.tts_speed_spin.value()), 2),
            "tts_prosody_enabled": self.tts_prosody_checkbox.isChecked(),
            "vad_enabled": self.vad_enabled_checkbox.isChecked(),
            "vad_barge_in_enabled": self.vad_barge_in_checkbox.isChecked(),
            "vad_speech_threshold": round(float(self.vad_threshold_spin.value()), 2),
            "save_raw_audio": self.save_raw_audio_checkbox.isChecked(),
            "experimental_kv_cache_quant": str(self.exp_kv_combo.currentData() or "default"),
            "allow_web_search": self.allow_web_checkbox.isChecked(),
            "search_academic_enabled": self.search_academic_checkbox.isChecked(),
            "tavily_api_key": self.tavily_api_key_edit.text().strip() or None,
            "searxng_base_url": self.searxng_url_edit.text().strip().rstrip("/"),
            "cloud_enabled": self.cloud_enabled_checkbox.isChecked(),
            "cloud_base_url": self.cloud_base_url_edit.text().strip().rstrip("/"),
            "cloud_model_id": self.cloud_model_id_edit.text().strip(),
            "cloud_api_key": self.cloud_api_key_edit.text().strip() or None,
            "cloud_timeout_seconds": float(self.cloud_timeout_spin.value()),
        }
