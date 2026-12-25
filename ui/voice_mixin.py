"""Voice recording, live mic meter, and STT status mixin for MainWindow."""

from __future__ import annotations

import math
from typing import Any

from services.stt import STTResult
from ui.icons import svg_icon
from ui.theme import ERROR, ON_PRIMARY, pill_style


class VoiceWindowMixin:
    """Push-to-talk, active listening strip, and voice status badge handlers."""

    def _set_voice_badge(self: Any, text: str, *, tone: str = "neutral") -> None:
        self.voice_badge.setText(text)
        self.voice_badge.setStyleSheet(pill_style(tone, compact=True))

    def _set_speak_recording_style(self: Any, recording: bool) -> None:
        self.ptt_btn.setProperty("recording", recording)
        self.ptt_btn.setIcon(
            svg_icon("square", color="#FFFFFF", size=12)
            if recording
            else svg_icon("mic", color=ON_PRIMARY, size=15)
        )
        self.ptt_btn.style().unpolish(self.ptt_btn)
        self.ptt_btn.style().polish(self.ptt_btn)
        self.listening_strip.setVisible(recording)

    def _update_mic_meter(self: Any) -> None:
        if self.voice_pipeline is None or not self._recording_active:
            self._mic_meter_timer.stop()
            self.mic_level_bar.setValue(0)
            return
        rms = max(0.0, self.voice_pipeline.live_input_rms)
        level = min(100, int(round(math.sqrt(min(1.0, rms * 12.0)) * 100)))
        self.mic_level_bar.setValue(level)
        elapsed = self.voice_pipeline.recording_elapsed_seconds
        self._set_voice_badge(f"REC {elapsed:.1f}s", tone="recording")

    def toggle_push_to_talk(self: Any) -> None:
        if self.voice_pipeline is None:
            return
        if not self._recording_active:
            if self._streaming_active:
                self._streaming_active = False
            self._recording_active = True
            self.ptt_btn.setText("Stop Talking")
            self._set_speak_recording_style(True)
            self.sidebar_status_label.setText("LISTENING · Mic active")
            self._sidebar_dot.setStyleSheet("color: #E5484D; font-size: 10px;")
            self.stop_btn.setEnabled(True)
            self.stop_btn.setVisible(True)
            self.send_btn.setEnabled(False)
            self._set_voice_badge("REC 0.0s", tone="recording")
            self.mic_level_bar.setValue(0)
            self.worker.start_recording()
            if not self.voice_pipeline.is_listening:
                self._mic_meter_timer.stop()
                self.mic_level_bar.setValue(0)
                self._recording_active = False
                self.ptt_btn.setText("Speak (Ctrl+Space)")
                self._set_speak_recording_style(False)
                self.sidebar_status_label.setText("IDLE · Mic error")
                self._sidebar_dot.setStyleSheet(f"color: {ERROR}; font-size: 10px;")
                self.stop_btn.setEnabled(False)
                self.stop_btn.setVisible(False)
                self.send_btn.setEnabled(True)
                self._set_voice_badge("Mic error", tone="error")
            else:
                self._mic_meter_timer.start()
        else:
            self._recording_active = False
            self._mic_meter_timer.stop()
            self.mic_level_bar.setValue(0)
            self.ptt_btn.setText("Speak (Ctrl+Space)")
            self._set_speak_recording_style(False)
            self.sidebar_status_label.setText("TRANSCRIBING · Whisper")
            self._set_voice_badge("Transcribing...", tone="busy")
            auto_send = not self.edit_transcript_checkbox.isChecked()
            if auto_send:
                self._prepare_for_turn_ui()
            self.worker.stop_recording(
                auto_send=auto_send,
                session_id=self._current_session_id,
                speak_output=self.voice_output_checkbox.isChecked(),
            )

    def _on_stt_finished(self: Any, result: Any) -> None:
        if not isinstance(result, STTResult):
            return
        self._last_stt_result = result
        diag_text = result.format_diagnostic_log()
        if result.is_empty:
            reason = result.rejection_reason or "empty_transcript"
            if reason == "silent_audio":
                badge_text = f"Mic silent (RMS {result.rms:.3f})"
            elif reason == "too_short":
                badge_text = f"Too short ({result.duration_seconds:.1f}s)"
            elif reason == "vad_no_speech":
                vad_s = f" {result.vad_peak_prob:.2f}" if result.vad_peak_prob is not None else ""
                badge_text = f"No speech (VAD{vad_s})"
            elif reason == "cancelled":
                badge_text = "Cancelled"
            else:
                badge_text = "No words"
            self._set_voice_badge(badge_text, tone="warn")
            self.diagnostics_view.setPlainText(diag_text)
        else:
            self._set_voice_badge(f"Voice OK · {result.stt_ms:.0f} ms", tone="ok")
            existing = self.diagnostics_view.toPlainText().strip()
            self.diagnostics_view.setPlainText(f"{existing}\n\n{diag_text}" if existing else diag_text)

    def _on_transcript_ready(self: Any, text: str, stt_ms: float) -> None:
        if not text:
            self._reset_turn_ui()
            return
        if self.edit_transcript_checkbox.isChecked():
            self._reset_turn_ui()
            self.input_edit.setText(text)
            self.input_edit.setFocus()
            self.status_bar.showMessage(f"Transcribed ({stt_ms:.0f} ms) — review and press Enter to send.")
        else:
            if self._current_session_id is None:
                self._current_session_id = self.controller.create_session("New Study Session")
                self._refresh_sessions_list(select_session_id=self._current_session_id)
            self._append_transcript_block("You", text, role="user")
            self._begin_assistant_stream_block()
            self.status_bar.showMessage(f"Transcribed ({stt_ms:.0f} ms) — generating response...")

    def _on_voice_status(self: Any, message: str) -> None:
        self.status_bar.showMessage(message)
