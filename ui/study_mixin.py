"""Topics, sessions, web research, misconceptions, and notes mixin for MainWindow."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QInputDialog, QListWidgetItem, QMessageBox

from core.schemas import EvidencePassage, MessageStatus
from services.notes import NoteExistsError
from ui.formatters import format_sources_html, suggest_topic_slug


class StudyActionsMixin:
    """Handlers for sidebar topics/sessions, web research, misconceptions, and notes."""

    def sync_topics(self: Any) -> None:
        self.status_bar.showMessage("Scanning study_materials/ folders...")
        self.worker.run_sync_topics()

    def prepare_selected_topic(self: Any) -> None:
        if self._current_topic_id is None or self._preparing_active:
            return
        self._preparing_active = True
        self.prepare_session_btn.setEnabled(False)
        self.status_bar.showMessage("Preparing topic (indexing changed files)...")
        self.worker.run_prepare_topic(self._current_topic_id, generate_overview=True)

    def create_new_session(self: Any) -> None:
        if self._streaming_active or self._recording_active:
            self.stop_generation()
        session_id = self.controller.create_session("New Study Session")
        self._current_session_id = session_id
        self._refresh_sessions_list(select_session_id=session_id)
        self.transcript_view.clear()
        self.reasoning_view.clear()
        self.sources_view.clear()

    def delete_selected_session(self: Any) -> None:
        item = self.session_list.currentItem()
        if item is None:
            return
        session_id = item.data(Qt.ItemDataRole.UserRole)
        if session_id is None:
            return
        if self._streaming_active or self._recording_active:
            self.stop_generation()
        self.controller.delete_session(int(session_id))
        self._current_session_id = None
        self.transcript_view.clear()
        self._refresh_sessions_list(select_first=True)

    def _populate_topics_list(self: Any, topics: list[dict[str, Any]]) -> None:
        self.topic_list.blockSignals(True)
        self.topic_list.clear()

        none_item = QListWidgetItem("All / No Active Topic")
        none_item.setData(Qt.ItemDataRole.UserRole, None)
        self.topic_list.addItem(none_item)

        target_row = 0
        for idx, topic in enumerate(topics, start=1):
            badge = " [local-only]" if topic.get("local_only") else ""
            docs_n = int(topic.get("document_count", 0))
            chunks_n = int(topic.get("chunk_count", 0))
            item = QListWidgetItem(f"{topic['name']}{badge} ({docs_n}d / {chunks_n}c)")
            item.setData(Qt.ItemDataRole.UserRole, int(topic["id"]))
            item.setData(Qt.ItemDataRole.UserRole + 1, bool(topic.get("local_only", 0)))
            self.topic_list.addItem(item)
            if self._current_topic_id is not None and int(topic["id"]) == self._current_topic_id:
                target_row = idx

        self.topic_list.setCurrentRow(target_row)
        self.topic_list.blockSignals(False)

    def _render_sources_panel(
        self: Any,
        passages: list[EvidencePassage],
        *,
        coverage: str | None = None,
        retrieval_ms: float | None = None,
    ) -> None:
        if not passages:
            msg = "No local evidence passages retrieved for this turn."
            if coverage in {"empty", "weak"}:
                msg += f" (Coverage: {coverage})"
            self.sources_view.setPlainText(msg)
            return
        self.sources_view.setHtml(
            format_sources_html(passages, coverage=coverage, retrieval_ms=retrieval_ms)
        )

    def _render_topic_overview(self: Any, topic_id: int | None) -> None:
        if topic_id is None:
            self.overview_view.setPlainText("Select a topic and click 'Prepare' to view its cached overview.")
            return
        cached = self.controller.get_prepared_topic(topic_id)
        if cached is None:
            self.overview_view.setPlainText("Topic not prepared yet. Click 'Prepare' to index and summarize.")
            return
        fp = str(cached["source_fingerprint"])[:12]
        model = str(cached["model_id"])
        body = str(cached["overview_markdown"])
        self.overview_view.setPlainText(
            f"[Cached overview | model={model} | fingerprint={fp}...]\n\n{body}"
        )

    def _refresh_sessions_list(
        self: Any,
        *,
        select_first: bool = False,
        select_session_id: int | None = None,
    ) -> None:
        sessions = self.controller.list_sessions()
        self.session_list.blockSignals(True)
        self.session_list.clear()
        target_row = -1
        for idx, sess in enumerate(sessions):
            item = QListWidgetItem(f"{sess['title']} ({sess['message_count']})")
            item.setData(Qt.ItemDataRole.UserRole, int(sess["id"]))
            self.session_list.addItem(item)
            if select_session_id is not None and int(sess["id"]) == select_session_id:
                target_row = idx
        if target_row == -1 and select_first and sessions:
            target_row = 0
        if target_row >= 0:
            self.session_list.setCurrentRow(target_row)
            chosen = self.session_list.item(target_row)
            if chosen is not None:
                self._current_session_id = int(chosen.data(Qt.ItemDataRole.UserRole))
        self.session_list.blockSignals(False)
        if self._current_session_id is not None and not self._streaming_active:
            self._render_session_transcript(self._current_session_id)

    def _render_session_transcript(self: Any, session_id: int, *, preserve_scroll: bool = False) -> None:
        scrollbar = self.transcript_view.verticalScrollBar()
        saved_scroll = scrollbar.value() if preserve_scroll else None
        messages = self.controller.select_session(session_id)
        self._message_text_by_id.clear()
        self.transcript_view.clear()
        last_assistant_id: int | None = None
        for msg in messages:
            msg_id = int(msg["id"])
            role = str(msg["role"])
            status = str(msg["status"])
            content = str(msg["content"])
            self._message_text_by_id[msg_id] = content
            speaker = "You" if role == "user" else "Tutor"
            if role == "assistant":
                last_assistant_id = msg_id
            if status == MessageStatus.CANCELLED.value:
                speaker = "Tutor [Cancelled]"
            elif status == MessageStatus.ERROR.value:
                speaker = "Tutor [Error]"
            self._append_transcript_block(
                speaker,
                content,
                role=role,
                status=status,
                message_id=msg_id,
            )

        if saved_scroll is not None:
            scrollbar.setValue(min(saved_scroll, scrollbar.maximum()))

        if last_assistant_id is not None:
            saved_sources = self.controller.list_message_sources(last_assistant_id)
            if saved_sources:
                passages = [
                    EvidencePassage(
                        source_id=str(s["citation_label"]),
                        title=str(s["title"]),
                        path_or_url=str(s["path_or_url"]),
                        excerpt=str(s["excerpt"]),
                        section_or_page=s.get("section_or_page"),
                        version_or_date=s.get("version_or_date"),
                        topic_id=s.get("topic_id"),
                        local_only=bool(s.get("local_only", 0)),
                    )
                    for s in saved_sources
                ]
                self._render_sources_panel(passages)

    def _on_topic_item_changed(
        self: Any,
        current: QListWidgetItem | None,
        _previous: QListWidgetItem | None,
    ) -> None:
        if current is None:
            return
        topic_id = current.data(Qt.ItemDataRole.UserRole)
        if topic_id is None:
            self._current_topic_id = None
            self.controller.select_topic(None)
            self.prepare_session_btn.setEnabled(False)
            self._sync_local_only_controls(enabled=False, checked=False)
            self._render_topic_overview(None)
        else:
            tid = int(topic_id)
            self._current_topic_id = tid
            topic = self.controller.select_topic(tid)
            self.prepare_session_btn.setEnabled(True)
            is_local = bool(topic and topic.get("local_only", 0))
            self._sync_local_only_controls(enabled=True, checked=is_local)
            self._render_topic_overview(tid)
            self._refresh_misconceptions_list()
        self._save_ui_setting("ui.active_topic_id", self._current_topic_id)
        self._refresh_web_save_buttons()

    def _sync_local_only_controls(self: Any, *, enabled: bool, checked: bool) -> None:
        for widget in (self.local_only_checkbox, self.local_only_action):
            widget.setEnabled(enabled)
            widget.blockSignals(True)
            widget.setChecked(checked)
            widget.blockSignals(False)

    def _refresh_web_save_buttons(self: Any) -> None:
        has_web = bool(self.controller.last_web_sources) and self.controller.web_service is not None
        self.save_learn_sources_btn.setEnabled(has_web)
        self.save_web_source_btn.setEnabled(has_web and self._current_topic_id is not None)

    def _on_local_only_toggled(self: Any, checked: bool) -> None:
        self.local_only_action.blockSignals(True)
        self.local_only_action.setChecked(checked)
        self.local_only_action.blockSignals(False)
        if self._current_topic_id is not None:
            self.controller.set_topic_local_only(self._current_topic_id, checked)
            self._populate_topics_list(self.controller.list_topics())

    def _on_broaden_scope_toggled(self: Any, checked: bool) -> None:
        self.broaden_scope_action.blockSignals(True)
        self.broaden_scope_action.setChecked(checked)
        self.broaden_scope_action.blockSignals(False)
        self.controller.broaden_topic_scope = checked
        self._save_ui_setting("ui.broaden_topic_scope", bool(checked))

    def _on_topics_updated(self: Any, topics: list[dict[str, Any]]) -> None:
        self._populate_topics_list(topics)
        self.status_bar.showMessage(f"Found {len(topics)} study topic folder(s).")

    def _on_prepare_progress(self: Any, current: int, total: int, filename: str) -> None:
        self.status_bar.showMessage(f"Indexing ({current}/{total}): {filename}")

    def _on_prepare_finished(self: Any, result: Any) -> None:
        self._preparing_active = False
        self.prepare_session_btn.setEnabled(self._current_topic_id is not None)
        cache_note = "cached" if result.from_cache else "updated"
        report = result.ingestion_report
        detail = ""
        if report is not None:
            detail = (
                f" | indexed={report.indexed_files}, unchanged={report.skipped_unchanged}, "
                f"deleted={report.deleted_files}, scanned={report.scanned_files}, "
                f"unreadable={report.unreadable_files}"
            )
        self.status_bar.showMessage(f"Prepared '{result.topic_name}' ({cache_note}){detail}")
        self._render_topic_overview(result.topic_id)
        self._set_inspector_visible(True)
        self.right_tabs.setCurrentIndex(1)

    def _on_session_item_changed(
        self: Any,
        current: QListWidgetItem | None,
        _previous: QListWidgetItem | None,
    ) -> None:
        if current is None or self._streaming_active:
            return
        session_id = current.data(Qt.ItemDataRole.UserRole)
        if session_id is not None:
            self._current_session_id = int(session_id)
            self._render_session_transcript(self._current_session_id)

    def prompt_web_search(self: Any) -> None:
        query, ok = QInputDialog.getText(self, "Web Research", "Search query (official docs preferred):")
        if ok and query.strip():
            self._last_web_query = query.strip()
            self.status_bar.showMessage(f"Searching web for: {query.strip()}")
            self.worker.run_web_search(query.strip())

    def prompt_fetch_url(self: Any) -> None:
        url, ok = QInputDialog.getText(self, "Fetch Public URL", "HTTP(S) URL to fetch:")
        if ok and url.strip():
            self.status_bar.showMessage(f"Fetching URL: {url.strip()}")
            self.worker.run_fetch_url(url.strip())

    def _on_web_results_ready(self: Any, sources: list[Any], errors: list[str]) -> None:
        if sources and self.controller.web_service is not None:
            passages = self.controller.web_service.to_evidence_passages(
                sources, start_index=1, topic_id=self._current_topic_id
            )
            self._render_sources_panel(passages, coverage="sufficient")
            self._set_inspector_visible(True)
            self.right_tabs.setCurrentIndex(0)
            self.status_bar.showMessage(
                f"Fetched {len(sources)} web source(s) (click 'Save & Learn Sources' to remember)."
            )
        else:
            msg = "; ".join(errors[:2]) if errors else "No readable web sources returned."
            self.status_bar.showMessage(f"Web research: {msg}")
        self._refresh_web_save_buttons()

    def _refresh_misconceptions_list(self: Any) -> None:
        items = self.controller.list_misconceptions(topic_id=self._current_topic_id)
        self.misconceptions_list.clear()
        for mc in items:
            ver = "Verified" if mc.get("verified") else "Unverified"
            status = str(mc.get("status", "open"))
            item = QListWidgetItem(f"[{ver} | {status}] {mc['claim']} -> {mc['correction']}")
            item.setData(Qt.ItemDataRole.UserRole, int(mc["id"]))
            self.misconceptions_list.addItem(item)

    def prompt_add_misconception(self: Any) -> None:
        claim, ok1 = QInputDialog.getText(self, "Log Misconception", "Learner claim:")
        if not ok1 or not claim.strip():
            return
        correction, ok2 = QInputDialog.getText(self, "Log Misconception", "Correction:")
        if not ok2 or not correction.strip():
            return
        self.controller.record_misconception(claim=claim.strip(), correction=correction.strip())
        self._refresh_misconceptions_list()

    def resolve_selected_misconception(self: Any) -> None:
        item = self.misconceptions_list.currentItem()
        if item is None:
            return
        mc_id = item.data(Qt.ItemDataRole.UserRole)
        if mc_id is not None:
            self.controller.resolve_misconception(int(mc_id))
            self._refresh_misconceptions_list()

    def delete_selected_misconception(self: Any) -> None:
        item = self.misconceptions_list.currentItem()
        if item is None:
            return
        mc_id = item.data(Qt.ItemDataRole.UserRole)
        if mc_id is not None:
            self.controller.delete_misconception(int(mc_id))
            self._refresh_misconceptions_list()

    def export_current_session_note(self: Any) -> None:
        if self._current_session_id is None:
            self.status_bar.showMessage("No active session to export.")
            return
        try:
            _note_id, dest = self.controller.export_session_markdown(
                self._current_session_id, overwrite=False
            )
            self.status_bar.showMessage(f"Exported Markdown note: {dest}")
        except NoteExistsError:
            choice = QMessageBox.question(
                self,
                "Overwrite Existing Note?",
                "A Markdown note for this session already exists. Overwrite it?",
            )
            if choice == QMessageBox.StandardButton.Yes:
                _note_id, dest = self.controller.export_session_markdown(
                    self._current_session_id, overwrite=True
                )
                self.status_bar.showMessage(f"Overwrote Markdown note: {dest}")

    def save_latest_web_source(self: Any) -> None:
        if not self.controller.last_web_sources or self._current_topic_id is None:
            return
        try:
            dest = self.controller.save_web_source_to_topic(
                self.controller.last_web_sources[0], self._current_topic_id
            )
            self.status_bar.showMessage(f"Saved web source to topic folder: {dest.name}")
        except Exception as exc:
            self.status_bar.showMessage(f"Could not save web source: {exc}")

    def _prompt_create_topic_dialog(self: Any, suggested: str) -> dict[str, Any] | None:
        entered, ok = QInputDialog.getText(
            self,
            "Create Study Topic",
            "New topic folder name (saved inside study_materials/):",
            text=suggested,
        )
        if not ok or not entered.strip():
            return None
        try:
            return self.controller.create_study_topic(entered.strip())
        except Exception as exc:
            QMessageBox.warning(self, "Invalid Topic Name", str(exc))
            return None

    def save_and_learn_web_sources(self: Any, *, topic_name: str | None = None) -> bool:
        if not self.controller.last_web_sources or self.controller.web_service is None:
            self.status_bar.showMessage("No fetched web sources to save yet.")
            return False
        if self._preparing_active:
            self.status_bar.showMessage("Topic preparation already running — please wait.")
            return False

        target_topic: dict[str, Any] | None = None
        if topic_name is not None:
            try:
                target_topic = self.controller.create_study_topic(topic_name)
            except Exception as exc:
                self.status_bar.showMessage(f"Could not create topic: {exc}")
                return False
        else:
            suggested = suggest_topic_slug(self._last_web_query, self.controller.last_web_sources)
            topics = self.controller.list_topics()
            create_label = "+ Create New Topic..."
            if not topics:
                target_topic = self._prompt_create_topic_dialog(suggested)
            else:
                ordered_topics = sorted(
                    topics,
                    key=lambda t: (0 if self._current_topic_id == int(t["id"]) else 1, str(t["name"]).lower()),
                )
                choices = [str(t["name"]) for t in ordered_topics] + [create_label]
                chosen, ok = QInputDialog.getItem(
                    self,
                    "Save & Learn Sources",
                    "Choose a topic to save and index these web sources into:",
                    choices,
                    0,
                    False,
                )
                if not ok or not chosen:
                    return False
                if chosen == create_label:
                    target_topic = self._prompt_create_topic_dialog(suggested)
                else:
                    target_topic = next((t for t in ordered_topics if str(t["name"]) == chosen), None)

        if target_topic is None:
            return False

        topic_id = int(target_topic["id"])
        try:
            saved_paths = self.controller.save_all_latest_web_sources_to_topic(topic_id, overwrite=True)
        except Exception as exc:
            self.status_bar.showMessage(f"Could not save web sources: {exc}")
            return False

        self._current_topic_id = topic_id
        self.controller.select_topic(topic_id)
        self._populate_topics_list(self.controller.list_topics())
        self.prepare_session_btn.setEnabled(True)
        self.local_only_checkbox.setEnabled(True)
        self.local_only_action.setEnabled(True)
        self._refresh_web_save_buttons()
        self.status_bar.showMessage(
            f"Saved {len(saved_paths)} source(s) to '{target_topic['name']}' — indexing & learning..."
        )
        self.prepare_selected_topic()
        return True
