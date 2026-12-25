"""Widget-tree builder for the Carbon Studio MainWindow layout."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QActionGroup, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMenu,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QTextBrowser,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core.schemas import InferenceMode, StudyMode
from ui.icons import icon_size, svg_icon, svg_pixmap
from ui.theme import ON_PRIMARY, PRIMARY, SUCCESS, SUCCESS_TEXT, TEXT, TEXT_MUTED, pill_style


def _make_rail_button(icon_name: str, tooltip: str, *, active: bool = False) -> QPushButton:
    btn = QPushButton()
    btn.setFixedSize(36, 36)
    btn.setProperty("railButton", True)
    btn.setProperty("active", active)
    btn.setProperty("iconName", icon_name)
    btn.setIcon(svg_icon(icon_name, color=PRIMARY if active else TEXT_MUTED, active_color=PRIMARY, size=18))
    btn.setIconSize(icon_size(18))
    btn.setToolTip(tooltip)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    return btn


def build_icon_rail(w: Any) -> QWidget:
    """Build far-left slim icon rail (brand mark, nav buttons, bottom Settings)."""
    icon_rail = QWidget()
    icon_rail.setObjectName("iconRail")
    icon_rail.setFixedWidth(54)
    rail_layout = QVBoxLayout(icon_rail)
    rail_layout.setContentsMargins(8, 12, 8, 12)
    rail_layout.setSpacing(8)
    rail_layout.setAlignment(Qt.AlignmentFlag.AlignHCenter)

    brand = QLabel()
    brand.setObjectName("railBrand")
    brand.setAlignment(Qt.AlignmentFlag.AlignCenter)
    brand.setFixedSize(36, 36)
    brand.setPixmap(svg_pixmap("book-open", color=PRIMARY, size=18))
    brand.setToolTip("Local Study Companion — Carbon Studio")
    rail_layout.addWidget(brand)
    rail_layout.addSpacing(6)

    w.rail_chats_btn = _make_rail_button("message-square", "Chats & Sessions", active=True)
    w.rail_topics_btn = _make_rail_button("folder-open", "Knowledge Stack / Topics")
    w.rail_sources_btn = _make_rail_button("library", "Sources & Citations")
    w.rail_diag_btn = _make_rail_button("activity", "Diagnostics & Telemetry")
    w.rail_notes_btn = _make_rail_button("notebook-pen", "Notes & Misconceptions")
    w._rail_buttons = [
        w.rail_chats_btn,
        w.rail_topics_btn,
        w.rail_sources_btn,
        w.rail_diag_btn,
        w.rail_notes_btn,
    ]
    for btn in w._rail_buttons:
        rail_layout.addWidget(btn)

    rail_layout.addStretch(1)
    w.settings_btn = _make_rail_button("settings", "Settings")
    rail_layout.addWidget(w.settings_btn)
    return icon_rail


def build_sidebar_pane(w: Any) -> QWidget:
    """Build left collapsible sidebar with Sessions, Knowledge Stack, and status footer."""
    pane = QWidget()
    pane.setObjectName("studioSidebar")
    pane.setMinimumWidth(210)
    pane.setMaximumWidth(340)
    sidebar_layout = QVBoxLayout(pane)
    sidebar_layout.setContentsMargins(0, 0, 0, 0)
    sidebar_layout.setSpacing(0)

    body = QWidget()
    body_layout = QVBoxLayout(body)
    body_layout.setContentsMargins(10, 12, 10, 10)
    body_layout.setSpacing(8)

    # Sessions header + overflow menu + white + New pill
    sessions_hdr = QHBoxLayout()
    sessions_hdr.setSpacing(6)
    sess_title = QLabel("Sessions")
    sess_title.setProperty("role", "sectionTitle")
    sessions_hdr.addWidget(sess_title)
    sessions_hdr.addStretch(1)

    w.delete_session_btn = QPushButton("Delete", pane)
    w.delete_session_btn.setVisible(False)

    w.sessions_menu = QMenu(w)
    w.delete_session_action = w.sessions_menu.addAction("Delete Selected Session")
    w.export_session_action = w.sessions_menu.addAction("Export Session Note")
    w.sessions_menu.addSeparator()
    w.sessions_show_ks_action = QAction("Show Knowledge Stack", w)
    w.sessions_show_ks_action.setCheckable(True)
    w.sessions_show_ks_action.setChecked(True)
    w.sessions_menu.addAction(w.sessions_show_ks_action)

    w.sessions_menu_btn = QPushButton()
    w.sessions_menu_btn.setObjectName("ghostButton")
    w.sessions_menu_btn.setFixedSize(26, 26)
    w.sessions_menu_btn.setIcon(svg_icon("ellipsis", color=TEXT_MUTED, active_color=TEXT, size=15))
    w.sessions_menu_btn.setIconSize(icon_size(15))
    w.sessions_menu_btn.setToolTip("Session actions")
    w.sessions_menu_btn.setMenu(w.sessions_menu)
    sessions_hdr.addWidget(w.sessions_menu_btn)

    w.new_session_btn = QPushButton("New")
    w.new_session_btn.setObjectName("primaryPill")
    w.new_session_btn.setIcon(svg_icon("plus", color=ON_PRIMARY, size=14))
    w.new_session_btn.setIconSize(icon_size(14))
    w.new_session_btn.setToolTip("Start a new study session.")
    sessions_hdr.addWidget(w.new_session_btn)
    body_layout.addLayout(sessions_hdr)

    left_splitter = QSplitter(Qt.Orientation.Vertical)
    left_splitter.setChildrenCollapsible(False)
    left_splitter.setHandleWidth(6)
    w.left_splitter = left_splitter

    w.session_list = QListWidget()
    left_splitter.addWidget(w.session_list)

    topics_box = QWidget()
    w.knowledge_stack_box = topics_box
    topics_layout = QVBoxLayout(topics_box)
    topics_layout.setContentsMargins(0, 8, 0, 0)
    topics_layout.setSpacing(6)

    div_left = QFrame()
    div_left.setObjectName("sidebarDivider")
    topics_layout.addWidget(div_left)

    topics_hdr = QHBoxLayout()
    topics_hdr.setSpacing(4)
    ks_title = QLabel("Knowledge")
    ks_title.setProperty("role", "muted")
    ks_title.setToolTip("Knowledge Stack — Study Topics")
    topics_hdr.addWidget(ks_title)
    topics_hdr.addStretch(1)

    w.refresh_topics_btn = QPushButton("Scan", topics_box)
    w.refresh_topics_btn.setVisible(False)
    w.local_only_checkbox = QCheckBox("Local-only topic", topics_box)
    w.local_only_checkbox.setEnabled(False)
    w.local_only_checkbox.setVisible(False)
    w.broaden_scope_checkbox = QCheckBox("Broaden search across topics", topics_box)
    w.broaden_scope_checkbox.setVisible(False)

    w.topics_menu = QMenu(w)
    w.scan_topics_action = w.topics_menu.addAction("Scan Study Folders")
    w.topics_menu.addSeparator()
    w.local_only_action = QAction("Local-only topic", w)
    w.local_only_action.setCheckable(True)
    w.local_only_action.setEnabled(False)
    w.topics_menu.addAction(w.local_only_action)
    w.broaden_scope_action = QAction("Broaden search across topics", w)
    w.broaden_scope_action.setCheckable(True)
    w.topics_menu.addAction(w.broaden_scope_action)

    w.hide_knowledge_stack_btn = QPushButton()
    w.hide_knowledge_stack_btn.setObjectName("ghostButton")
    w.hide_knowledge_stack_btn.setFixedSize(24, 24)
    w.hide_knowledge_stack_btn.setIcon(svg_icon("eye-off", color=TEXT_MUTED, active_color=TEXT, size=13))
    w.hide_knowledge_stack_btn.setIconSize(icon_size(13))
    w.hide_knowledge_stack_btn.setToolTip("Hide Knowledge Stack")
    w.hide_knowledge_stack_btn.setCursor(Qt.CursorShape.PointingHandCursor)
    topics_hdr.addWidget(w.hide_knowledge_stack_btn)

    w.topics_menu_btn = QPushButton()
    w.topics_menu_btn.setObjectName("ghostButton")
    w.topics_menu_btn.setFixedSize(24, 24)
    w.topics_menu_btn.setIcon(svg_icon("ellipsis", color=TEXT_MUTED, active_color=TEXT, size=14))
    w.topics_menu_btn.setIconSize(icon_size(14))
    w.topics_menu_btn.setToolTip("Topic & privacy options")
    w.topics_menu_btn.setMenu(w.topics_menu)
    topics_hdr.addWidget(w.topics_menu_btn)

    w.prepare_session_btn = QPushButton("Prepare")
    w.prepare_session_btn.setProperty("chipButton", True)
    w.prepare_session_btn.setToolTip("Index changed files and prepare cached topic overview.")
    w.prepare_session_btn.setEnabled(False)
    topics_hdr.addWidget(w.prepare_session_btn)
    topics_layout.addLayout(topics_hdr)

    w.topic_list = QListWidget()
    topics_layout.addWidget(w.topic_list, stretch=1)
    left_splitter.addWidget(topics_box)

    left_splitter.setStretchFactor(0, 5)
    left_splitter.setStretchFactor(1, 5)
    left_splitter.setSizes([340, 320])
    body_layout.addWidget(left_splitter, stretch=1)
    sidebar_layout.addWidget(body, stretch=1)

    footer = QWidget()
    footer.setObjectName("sidebarFooter")
    footer_layout = QHBoxLayout(footer)
    footer_layout.setContentsMargins(12, 8, 12, 8)
    footer_layout.setSpacing(6)
    w._sidebar_dot = QLabel("●")
    w._sidebar_dot.setStyleSheet(f"color: {SUCCESS}; font-size: 10px;")
    footer_layout.addWidget(w._sidebar_dot)
    w.sidebar_status_label = QLabel("IDLE · Local-only")
    w.sidebar_status_label.setProperty("role", "monoMuted")
    footer_layout.addWidget(w.sidebar_status_label, stretch=1)
    sidebar_layout.addWidget(footer)
    return pane


def build_top_bar(w: Any) -> QWidget:
    """Build slim top bar with hamburger toggle, unified model/mode menu, badges, and Inspector."""
    wrap = QWidget()
    wrap.setObjectName("studioTopBar")
    top_bar = QHBoxLayout(wrap)
    top_bar.setContentsMargins(8, 8, 8, 8)
    top_bar.setSpacing(4)

    w.hamburger_btn = QPushButton()
    w.hamburger_btn.setObjectName("hamburgerButton")
    w.hamburger_btn.setFixedSize(30, 30)
    w.hamburger_btn.setCheckable(True)
    w.hamburger_btn.setChecked(True)
    w.hamburger_btn.setIcon(svg_icon("menu", color=TEXT_MUTED, active_color=TEXT, size=16))
    w.hamburger_btn.setIconSize(icon_size(16))
    w.hamburger_btn.setToolTip("Show or hide Sessions & Knowledge Stack sidebar.")
    w.hamburger_btn.setCursor(Qt.CursorShape.PointingHandCursor)
    top_bar.addWidget(w.hamburger_btn)

    # Hidden backing combos synced bidirectionally with workspace_menu.
    w.model_combo = QComboBox(wrap)
    w.model_combo.setEditable(True)
    w.model_combo.setVisible(False)
    if w.controller.selected_model_id:
        w.model_combo.addItem(w.controller.selected_model_id)
        w.model_combo.setCurrentText(w.controller.selected_model_id)

    w.inference_combo = QComboBox(wrap)
    w.inference_combo.setVisible(False)
    w.inference_combo.addItem("Local Only", InferenceMode.LOCAL.value)
    w.inference_combo.addItem("Hybrid Manual", InferenceMode.HYBRID_MANUAL.value)
    w.inference_combo.addItem("Hybrid Auto", InferenceMode.HYBRID_AUTO.value)

    w.study_mode_combo = QComboBox(wrap)
    w.study_mode_combo.setVisible(False)
    w.study_mode_combo.addItem("Discussion", StudyMode.DISCUSSION.value)
    w.study_mode_combo.addItem("Research", StudyMode.RESEARCH.value)
    w.study_mode_combo.addItem("Exam", StudyMode.EXAM.value)

    w.refresh_models_btn = QPushButton("↻", wrap)
    w.refresh_models_btn.setVisible(False)

    w.workspace_menu = QMenu(w)
    w.models_submenu = w.workspace_menu.addMenu("Model")
    w.models_submenu.aboutToShow.connect(w._rebuild_models_submenu)

    w.workspace_menu.addSeparator()
    study_hdr = w.workspace_menu.addAction("Study Mode")
    study_hdr.setEnabled(False)
    w.study_mode_group = QActionGroup(w)
    w.study_mode_group.setExclusive(True)
    w.study_mode_actions = {}
    for label, mode_val in (
        ("Discussion", StudyMode.DISCUSSION.value),
        ("Research", StudyMode.RESEARCH.value),
        ("Exam", StudyMode.EXAM.value),
    ):
        act = QAction(label, w)
        act.setCheckable(True)
        act.setData(mode_val)
        act.setChecked(mode_val == w.controller.study_mode.value)
        w.study_mode_group.addAction(act)
        w.workspace_menu.addAction(act)
        w.study_mode_actions[mode_val] = act

    w.workspace_menu.addSeparator()
    inf_hdr = w.workspace_menu.addAction("Inference Mode")
    inf_hdr.setEnabled(False)
    w.inference_mode_group = QActionGroup(w)
    w.inference_mode_group.setExclusive(True)
    w.inference_mode_actions = {}
    for label, mode_val in (
        ("Local Only", InferenceMode.LOCAL.value),
        ("Hybrid Manual", InferenceMode.HYBRID_MANUAL.value),
        ("Hybrid Auto", InferenceMode.HYBRID_AUTO.value),
    ):
        act = QAction(label, w)
        act.setCheckable(True)
        act.setData(mode_val)
        act.setChecked(mode_val == w.controller.inference_mode.value)
        w.inference_mode_group.addAction(act)
        w.workspace_menu.addAction(act)
        w.inference_mode_actions[mode_val] = act

    w.workspace_menu.addSeparator()
    w.show_knowledge_stack_action = QAction("Show Knowledge Stack", w)
    w.show_knowledge_stack_action.setCheckable(True)
    w.show_knowledge_stack_action.setChecked(True)
    w.workspace_menu.addAction(w.show_knowledge_stack_action)
    w.menu_refresh_action = w.workspace_menu.addAction("Test / Refresh Connections")
    w.menu_scan_action = w.workspace_menu.addAction("Scan Study Folders")
    w.menu_export_action = w.workspace_menu.addAction("Export Session Note")
    w.menu_settings_action = w.workspace_menu.addAction("Settings...")

    w.model_menu_btn = QPushButton("")
    w.model_menu_btn.setObjectName("modelMenuButton")
    w.model_menu_btn.setCursor(Qt.CursorShape.PointingHandCursor)
    w.model_menu_btn.setToolTip("Choose model, study mode, inference mode, or workspace actions.")
    w.model_menu_btn.setMenu(w.workspace_menu)
    top_bar.addWidget(w.model_menu_btn)

    w.inference_mode_pill = QLabel("Local Only")
    w.inference_mode_pill.setObjectName("modeChip")
    w.inference_mode_pill.setToolTip("Active inference routing mode.")
    top_bar.addWidget(w.inference_mode_pill)
    w._update_model_menu_label()

    top_bar.addStretch(1)

    w.connection_badge = QLabel("Checking...")
    w.connection_badge.setStyleSheet(pill_style("checking", compact=True))
    top_bar.addWidget(w.connection_badge)

    w.cloud_badge = QLabel("Cloud: Off")
    w._set_cloud_badge("Cloud: Off", tone="off", tooltip="Cloud advisor is disabled in Settings.")
    top_bar.addWidget(w.cloud_badge)

    w.toggle_right_pane_btn = QPushButton("Inspector")
    w.toggle_right_pane_btn.setProperty("chipButton", True)
    w.toggle_right_pane_btn.setCheckable(True)
    w.toggle_right_pane_btn.setChecked(True)
    w.toggle_right_pane_btn.setIcon(svg_icon("panel-right", color=TEXT_MUTED, active_color=PRIMARY, size=12))
    w.toggle_right_pane_btn.setIconSize(icon_size(12))
    w.toggle_right_pane_btn.setToolTip("Toggle the right Studio Inspector panel.")
    top_bar.addWidget(w.toggle_right_pane_btn)
    return wrap


def build_composer_card(w: Any) -> QWidget:
    """Build floating unified voice-first composer card with toggles and Tools menu."""
    outer = QWidget()
    outer_layout = QVBoxLayout(outer)
    outer_layout.setContentsMargins(20, 6, 20, 14)
    outer_layout.setSpacing(0)

    card = QWidget()
    card.setObjectName("composerCard")
    card_layout = QVBoxLayout(card)
    card_layout.setContentsMargins(12, 10, 12, 10)
    card_layout.setSpacing(8)

    # Active Listening Strip (visible only while recording)
    w.listening_strip = QWidget()
    w.listening_strip.setObjectName("listeningStrip")
    listen_layout = QHBoxLayout(w.listening_strip)
    listen_layout.setContentsMargins(12, 6, 10, 6)
    listen_layout.setSpacing(10)

    rec_dot = QLabel("●")
    rec_dot.setStyleSheet("color: #E5484D; font-size: 11px;")
    listen_layout.addWidget(rec_dot)
    listen_lbl = QLabel("Listening · Speak now")
    listen_lbl.setStyleSheet(f"color: {TEXT}; font-size: 12px; font-weight: 600;")
    listen_layout.addWidget(listen_lbl)

    w.mic_level_bar = QProgressBar()
    w.mic_level_bar.setObjectName("micMeter")
    w.mic_level_bar.setRange(0, 100)
    w.mic_level_bar.setValue(0)
    w.mic_level_bar.setTextVisible(False)
    w.mic_level_bar.setFixedSize(120, 8)
    w.mic_level_bar.setToolTip("Live microphone input level while recording.")
    w.mic_level_bar.setEnabled(w.voice_pipeline is not None)
    listen_layout.addWidget(w.mic_level_bar)
    listen_layout.addStretch(1)

    w.listening_edit_checkbox = QCheckBox("Edit before send")
    w.listening_edit_checkbox.setEnabled(w.voice_pipeline is not None)
    w.listening_edit_checkbox.setToolTip("Review transcript in the input box before sending.")
    listen_layout.addWidget(w.listening_edit_checkbox)

    w.stop_listen_btn = QPushButton("Stop")
    w.stop_listen_btn.setObjectName("stopListenButton")
    w.stop_listen_btn.setIcon(svg_icon("square", color="#FFFFFF", size=11))
    w.stop_listen_btn.setIconSize(icon_size(11))
    w.stop_listen_btn.clicked.connect(w.toggle_push_to_talk)
    listen_layout.addWidget(w.stop_listen_btn)
    w.listening_strip.setVisible(False)
    card_layout.addWidget(w.listening_strip)

    # Primary input row
    primary_row = QHBoxLayout()
    primary_row.setSpacing(10)
    w.ptt_btn = QPushButton("Speak (Ctrl+Space)")
    w.ptt_btn.setObjectName("speakButton")
    w.ptt_btn.setProperty("recording", False)
    w.ptt_btn.setIcon(svg_icon("mic", color=ON_PRIMARY, size=15))
    w.ptt_btn.setIconSize(icon_size(15))
    w.ptt_btn.setEnabled(w.voice_pipeline is not None)
    w.ptt_btn.setToolTip("Push-to-talk (Ctrl+Space). Click to start and click again to stop.")
    primary_row.addWidget(w.ptt_btn)

    w.input_edit = QLineEdit()
    w.input_edit.setObjectName("composerInput")
    w.input_edit.setPlaceholderText("Or type your question and press Enter...")
    primary_row.addWidget(w.input_edit, stretch=1)
    card_layout.addLayout(primary_row)

    comp_div = QFrame()
    comp_div.setObjectName("composerDivider")
    card_layout.addWidget(comp_div)

    # Footer pill row
    footer_row = QHBoxLayout()
    footer_row.setSpacing(6)

    w.voice_badge = QLabel("Mic ready" if w.voice_pipeline is not None else "Voice off")
    w.voice_badge.setToolTip("Persistent status of the latest voice capture and STT result.")
    w._set_voice_badge("Mic ready" if w.voice_pipeline is not None else "Voice off", tone="neutral")
    footer_row.addWidget(w.voice_badge)

    # Hidden backing controls kept bidirectionally synced for tests/programmatic callers.
    w.allow_web_checkbox = QCheckBox("Web", card)
    w.allow_web_checkbox.setChecked(w.controller.config.allow_web_search)
    w.allow_web_checkbox.setEnabled(w.controller.web_service is not None)
    w.allow_web_checkbox.setVisible(False)

    w.voice_output_checkbox = QCheckBox("TTS", card)
    w.voice_output_checkbox.setChecked(w.controller.config.voice_output_enabled)
    w.voice_output_checkbox.setEnabled(w.voice_pipeline is not None)
    w.voice_output_checkbox.setVisible(False)

    w.edit_transcript_checkbox = QCheckBox("Edit", card)
    w.edit_transcript_checkbox.setChecked(False)
    w.edit_transcript_checkbox.setEnabled(w.voice_pipeline is not None)
    w.edit_transcript_checkbox.setVisible(False)

    web_on = w.controller.web_service is not None and w.controller.config.allow_web_search
    w.research_web_btn = QPushButton("Search", card)
    w.research_web_btn.setEnabled(web_on)
    w.research_web_btn.setVisible(False)
    w.fetch_url_btn = QPushButton("URL", card)
    w.fetch_url_btn.setEnabled(web_on)
    w.fetch_url_btn.setVisible(False)
    w.exam_question_btn = QPushButton("Exam", card)
    w.exam_question_btn.setVisible(False)
    cloud_on = w.controller.cloud_provider is not None and w.controller.config.cloud_enabled
    w.verify_cloud_btn = QPushButton("Verify Cloud", card)
    w.verify_cloud_btn.setEnabled(cloud_on)
    w.verify_cloud_btn.setVisible(False)

    w.web_toggle_btn = QPushButton("Web")
    w.web_toggle_btn.setProperty("togglePill", True)
    w.web_toggle_btn.setProperty("accent", "web")
    w.web_toggle_btn.setCheckable(True)
    w.web_toggle_btn.setChecked(w.controller.config.allow_web_search)
    w.web_toggle_btn.setEnabled(w.controller.web_service is not None)
    w.web_toggle_btn.setIcon(svg_icon("globe", color=TEXT_MUTED, active_color=SUCCESS_TEXT, size=13))
    w.web_toggle_btn.setIconSize(icon_size(13))
    w.web_toggle_btn.setToolTip("Allow live web search & URL fetching when requested.")
    w.web_toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
    footer_row.addWidget(w.web_toggle_btn)

    tts_on_init = bool(w.controller.config.voice_output_enabled)
    w.tts_toggle_btn = QPushButton("TTS: On" if tts_on_init else "TTS: Off")
    w.tts_toggle_btn.setProperty("togglePill", True)
    w.tts_toggle_btn.setCheckable(True)
    w.tts_toggle_btn.setChecked(tts_on_init)
    w.tts_toggle_btn.setEnabled(w.voice_pipeline is not None)
    w.tts_toggle_btn.setIcon(
        svg_icon("volume-2" if tts_on_init else "volume-x", color=TEXT_MUTED, active_color=PRIMARY, size=13)
    )
    w.tts_toggle_btn.setIconSize(icon_size(13))
    w.tts_toggle_btn.setToolTip("Toggle spoken tutor replies (Kokoro TTS).")
    w.tts_toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
    footer_row.addWidget(w.tts_toggle_btn)

    w.tools_menu = QMenu(w)
    w.edit_before_send_action = QAction("Edit transcript before send", w)
    w.edit_before_send_action.setCheckable(True)
    w.edit_before_send_action.setEnabled(w.voice_pipeline is not None)
    w.tools_menu.addAction(w.edit_before_send_action)
    w.tools_menu.addSeparator()
    w.tools_search_action = w.tools_menu.addAction("Search Web...")
    w.tools_search_action.setEnabled(web_on)
    w.tools_fetch_action = w.tools_menu.addAction("Fetch Public URL...")
    w.tools_fetch_action.setEnabled(web_on)
    w.tools_menu.addSeparator()
    w.tools_exam_action = w.tools_menu.addAction("Ask Exam Question")
    w.tools_verify_cloud_action = w.tools_menu.addAction("Verify with Cloud Advisor")
    w.tools_verify_cloud_action.setEnabled(cloud_on)

    w.tools_menu_btn = QPushButton("Tools ▾")
    w.tools_menu_btn.setProperty("chipButton", True)
    w.tools_menu_btn.setIcon(svg_icon("wrench", color=TEXT_MUTED, active_color=TEXT, size=12))
    w.tools_menu_btn.setIconSize(icon_size(12))
    w.tools_menu_btn.setToolTip("Web search, URL fetch, exam questions, transcript edit & cloud verify.")
    w.tools_menu_btn.setCursor(Qt.CursorShape.PointingHandCursor)
    w.tools_menu_btn.setMenu(w.tools_menu)
    footer_row.addWidget(w.tools_menu_btn)

    footer_row.addStretch(1)

    w.skip_cloud_btn = QPushButton("Skip Cloud")
    w.skip_cloud_btn.setProperty("chipButton", True)
    w.skip_cloud_btn.setEnabled(False)
    w.skip_cloud_btn.setVisible(False)
    footer_row.addWidget(w.skip_cloud_btn)

    w.stop_btn = QPushButton("Stop")
    w.stop_btn.setProperty("chipButton", True)
    w.stop_btn.setEnabled(False)
    w.stop_btn.setVisible(False)
    footer_row.addWidget(w.stop_btn)

    w.send_btn = QPushButton("Send")
    w.send_btn.setObjectName("sendButton")
    w.send_btn.setIcon(svg_icon("arrow-up", color=PRIMARY, size=14))
    w.send_btn.setIconSize(icon_size(14))
    footer_row.addWidget(w.send_btn)

    card_layout.addLayout(footer_row)
    outer_layout.addWidget(card)
    return outer


def build_inspector_pane(w: Any) -> QWidget:
    """Build collapsible right Studio Inspector (Sources, Overview, Diagnostics, Notes)."""
    pane = QWidget()
    pane.setObjectName("studioInspector")
    pane.setMinimumWidth(256)
    layout = QVBoxLayout(pane)
    layout.setContentsMargins(10, 10, 10, 10)
    layout.setSpacing(8)

    hdr = QHBoxLayout()
    title = QLabel("Studio Inspector")
    title.setProperty("role", "sectionTitle")
    hdr.addWidget(title)
    hdr.addStretch(1)
    w.insp_close_btn = QPushButton()
    w.insp_close_btn.setObjectName("ghostButton")
    w.insp_close_btn.setFixedSize(26, 26)
    w.insp_close_btn.setIcon(svg_icon("x", color=TEXT_MUTED, active_color=TEXT, size=15))
    w.insp_close_btn.setIconSize(icon_size(15))
    w.insp_close_btn.setToolTip("Close Studio Inspector")
    w.insp_close_btn.clicked.connect(lambda: w._set_inspector_visible(False))
    hdr.addWidget(w.insp_close_btn)
    layout.addLayout(hdr)

    w.right_tabs = QTabWidget()
    w.right_tabs.tabBar().setExpanding(False)
    w.right_tabs.tabBar().setUsesScrollButtons(True)

    # Tab 0: Sources
    sources_tab = QWidget()
    sources_layout = QVBoxLayout(sources_tab)
    sources_layout.setContentsMargins(0, 0, 0, 0)
    sources_layout.setSpacing(8)
    w.sources_view = QTextEdit()
    w.sources_view.setObjectName("inspectorCard")
    w.sources_view.setReadOnly(True)
    w.sources_view.setPlaceholderText("Retrieved authoritative evidence passages [S1..Sn] appear here.")
    sources_layout.addWidget(w.sources_view, stretch=1)
    w.save_learn_sources_btn = QPushButton("Save && Learn Sources")
    w.save_learn_sources_btn.setObjectName("primaryPill")
    w.save_learn_sources_btn.setEnabled(False)
    w.save_learn_sources_btn.setToolTip(
        "Save all fetched web sources into a Study Topic and index them so the tutor permanently remembers them."
    )
    sources_layout.addWidget(w.save_learn_sources_btn)
    w.right_tabs.addTab(sources_tab, "Sources")

    # Tab 1: Overview
    w.overview_view = QTextEdit()
    w.overview_view.setObjectName("inspectorCard")
    w.overview_view.setReadOnly(True)
    w.overview_view.setPlaceholderText(
        "Select a topic and click 'Prepare' to build a cached topic overview and practice questions."
    )
    w.right_tabs.addTab(w.overview_view, "Overview")

    # Tab 2: Diagnostics
    diag_tab = QWidget()
    diag_layout = QVBoxLayout(diag_tab)
    diag_layout.setContentsMargins(0, 0, 0, 0)
    diag_layout.setSpacing(6)

    pipeline_card = QWidget()
    pipeline_card.setObjectName("pipelineCard")
    pipeline_layout = QHBoxLayout(pipeline_card)
    pipeline_layout.setContentsMargins(10, 6, 10, 6)
    pipeline_layout.setSpacing(10)
    pipe_title = QLabel("Pipeline")
    pipe_title.setProperty("role", "muted")
    pipeline_layout.addWidget(pipe_title)
    pipeline_layout.addStretch(1)
    for label_prefix, attr in (
        ("STT", "pipeline_stt_label"),
        ("LLM", "pipeline_llm_label"),
        ("TTS", "pipeline_tts_label"),
    ):
        lbl_key = QLabel(label_prefix)
        lbl_key.setProperty("role", "monoMuted")
        lbl_val = QLabel("--")
        lbl_val.setProperty("role", "pipelineValue")
        pipeline_layout.addWidget(lbl_key)
        pipeline_layout.addWidget(lbl_val)
        setattr(w, attr, lbl_val)
    diag_layout.addWidget(pipeline_card)

    diag_splitter = QSplitter(Qt.Orientation.Vertical)
    diag_splitter.setChildrenCollapsible(False)
    diag_splitter.setHandleWidth(6)

    for attr, label_text, placeholder, top_pad in (
        ("diagnostics_view", "Connection & Turn Diagnostics", "No turns run yet.", 0),
        ("reasoning_view", "Model Reasoning (Never Spoken)", "Reasoning deltas (if emitted by model) appear here.", 4),
        ("advisory_view", "Cloud Advisory (Never Spoken)", "Validated cloud advisor packets appear here only when consulted.", 4),
    ):
        box = QWidget()
        box_layout = QVBoxLayout(box)
        box_layout.setContentsMargins(0, top_pad, 0, 0)
        box_layout.setSpacing(4)
        lbl = QLabel(label_text)
        lbl.setProperty("role", "muted")
        box_layout.addWidget(lbl)
        edit = QPlainTextEdit()
        edit.setObjectName("monoCard")
        edit.setReadOnly(True)
        if attr == "diagnostics_view":
            edit.setPlainText(placeholder)
        else:
            edit.setPlaceholderText(placeholder)
        box_layout.addWidget(edit, stretch=1)
        setattr(w, attr, edit)
        diag_splitter.addWidget(box)

    diag_splitter.setStretchFactor(0, 4)
    diag_splitter.setStretchFactor(1, 3)
    diag_splitter.setStretchFactor(2, 3)
    diag_splitter.setSizes([260, 180, 180])
    diag_layout.addWidget(diag_splitter)
    w.right_tabs.addTab(diag_tab, "Diagnostics")

    # Tab 3: Notes & Misconceptions
    notes_tab = QWidget()
    notes_layout = QVBoxLayout(notes_tab)
    notes_layout.setContentsMargins(0, 0, 0, 0)
    notes_layout.setSpacing(8)
    mc_lbl = QLabel("Misconceptions Review")
    mc_lbl.setProperty("role", "muted")
    notes_layout.addWidget(mc_lbl)
    w.misconceptions_list = QListWidget()
    w.misconceptions_list.setObjectName("cardList")
    notes_layout.addWidget(w.misconceptions_list, stretch=1)

    mc_btns = QHBoxLayout()
    mc_btns.setSpacing(6)
    w.add_mc_btn = QPushButton("Add")
    w.resolve_mc_btn = QPushButton("Resolve")
    w.delete_mc_btn = QPushButton("Delete")
    mc_btns.addWidget(w.add_mc_btn)
    mc_btns.addWidget(w.resolve_mc_btn)
    mc_btns.addWidget(w.delete_mc_btn)
    notes_layout.addLayout(mc_btns)

    w.export_note_btn = QPushButton("Export Markdown Note")
    w.export_note_btn.setEnabled(w.controller.note_service is not None)
    notes_layout.addWidget(w.export_note_btn)

    w.save_web_source_btn = QPushButton("Save Latest Web Source to Topic")
    w.save_web_source_btn.setEnabled(False)
    notes_layout.addWidget(w.save_web_source_btn)
    w.right_tabs.addTab(notes_tab, "Notes")

    layout.addWidget(w.right_tabs, stretch=1)
    return pane


def build_main_window_ui(w: Any) -> None:
    """Assemble the complete Carbon Studio MainWindow widget tree on *w*."""
    root = QWidget(w)
    root_layout = QHBoxLayout(root)
    root_layout.setContentsMargins(0, 0, 0, 0)
    root_layout.setSpacing(0)

    root_layout.addWidget(build_icon_rail(w))

    w.main_splitter = QSplitter(Qt.Orientation.Horizontal)
    w.main_splitter.setChildrenCollapsible(False)
    w.main_splitter.setHandleWidth(4)

    w.sidebar_pane = build_sidebar_pane(w)
    w.main_splitter.addWidget(w.sidebar_pane)

    center_pane = QWidget()
    center_pane.setObjectName("studioCenter")
    center_pane.setMinimumWidth(460)
    center_layout = QVBoxLayout(center_pane)
    center_layout.setContentsMargins(0, 0, 0, 0)
    center_layout.setSpacing(0)
    center_layout.addWidget(build_top_bar(w))

    w.transcript_view = QTextBrowser()
    w.transcript_view.setObjectName("transcriptView")
    w.transcript_view.setReadOnly(True)
    w.transcript_view.setOpenLinks(False)
    w.transcript_view.setOpenExternalLinks(False)
    w.transcript_view.setPlaceholderText(
        "Select a topic (optional), click Prepare to index materials, "
        "and speak (Ctrl+Space) or type an explanation or technical question."
    )
    center_layout.addWidget(w.transcript_view, stretch=1)
    center_layout.addWidget(build_composer_card(w))
    w.main_splitter.addWidget(center_pane)

    w.inspector_pane = build_inspector_pane(w)
    w.main_splitter.addWidget(w.inspector_pane)

    w.main_splitter.setStretchFactor(0, 2)
    w.main_splitter.setStretchFactor(1, 5)
    w.main_splitter.setStretchFactor(2, 3)
    w.main_splitter.setSizes([210, 610, 266])
    root_layout.addWidget(w.main_splitter, stretch=1)

    w.setCentralWidget(root)
    w.status_bar = QStatusBar(w)
    w.setStatusBar(w.status_bar)
    w.status_bar.showMessage("IDLE · Local-only mode (offline ready)")

    w._ptt_shortcut = QShortcut(QKeySequence("Ctrl+Space"), w)
    w._ptt_shortcut.activated.connect(w.toggle_push_to_talk)
