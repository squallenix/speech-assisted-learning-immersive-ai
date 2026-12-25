"""Background asyncio event-loop worker bridged cleanly to Qt signals."""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import Future
from typing import Any

from PySide6.QtCore import QThread, Signal

from core.controller import StudyController, TurnMetrics
from core.events import LLMEvent, LLMEventType
from core.schemas import ProviderHealth, TurnState
from services.stt import STTResult
from services.voice_pipeline import VoicePipeline


class AsyncControllerWorker(QThread):
    """Runs a dedicated asyncio loop off the Qt GUI thread.

    All network, STT, TTS, and streaming calls execute off the GUI thread while
    Qt signals marshal incremental chunks, transcripts, state transitions, and
    diagnostics back to the window.
    """

    health_checked = Signal(object)  # ProviderHealth
    text_delta = Signal(str, str)  # turn_id, text chunk
    reasoning_delta = Signal(str, str)  # turn_id, reasoning chunk
    state_changed = Signal(str)  # TurnState value
    turn_finished = Signal(object)  # TurnMetrics
    error_occurred = Signal(str, str)  # turn_id, error message
    transcript_ready = Signal(str, float)  # text, stt_ms
    stt_finished = Signal(object)  # STTResult
    voice_status = Signal(str)  # human-readable voice status update
    topics_updated = Signal(object)  # list[dict]
    prepare_progress = Signal(int, int, str)  # current, total, filename
    prepare_finished = Signal(object)  # PreparedTopicResult
    web_results_ready = Signal(object, object)  # sources, errors
    cloud_health_checked = Signal(object)  # ProviderHealth
    replay_started = Signal(int)  # message_id
    replay_finished = Signal(int)  # message_id

    def __init__(
        self,
        controller: StudyController,
        *,
        voice_pipeline: VoicePipeline | None = None,
        parent: Any | None = None,
    ) -> None:
        super().__init__(parent)
        self.controller = controller
        self.voice_pipeline = voice_pipeline
        self._loop: asyncio.AbstractEventLoop | None = None
        self._ready = threading.Event()
        self._active_future: Future[Any] | None = None

    def start_loop(self, timeout: float = 5.0) -> None:
        if not self.isRunning():
            self._ready.clear()
            self.start()
        if not self._ready.wait(timeout=timeout):
            raise RuntimeError("Background async loop failed to start in time.")

    def run(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        self._ready.set()
        try:
            loop.run_forever()
        finally:
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.close()
            self._loop = None

    def stop_loop(self, timeout_ms: int = 3000) -> None:
        if self.voice_pipeline is not None:
            self.voice_pipeline.close()
        else:
            self.controller.cancel_active_turn("window_closing")
        loop = self._loop
        if loop is not None and loop.is_running():
            loop.call_soon_threadsafe(loop.stop)
        if self.isRunning():
            self.wait(timeout_ms)

    def _submit(self, coro: Any) -> Future[Any]:
        if self._loop is None or not self._loop.is_running():
            self.start_loop()
        assert self._loop is not None
        return asyncio.run_coroutine_threadsafe(coro, self._loop)

    def request_health_check(self) -> Future[Any]:
        async def _run() -> ProviderHealth:
            health = await self.controller.check_local_health()
            self.health_checked.emit(health)
            return health

        return self._submit(_run())

    def request_cloud_health_check(self) -> Future[Any]:
        async def _run() -> ProviderHealth:
            health = await self.controller.check_cloud_health()
            self.cloud_health_checked.emit(health)
            return health

        return self._submit(_run())

    def skip_cloud(self) -> bool:
        return self.controller.skip_active_cloud_advisory()

    @staticmethod
    def _format_rejection_message(result: STTResult) -> str:
        dur = f"{result.duration_seconds:.2f}s"
        rms = f"{result.rms:.4f}"
        vad_part = f", VAD {result.vad_peak_prob:.2f}" if result.vad_peak_prob is not None else ""
        wav_part = " (debug WAV saved)" if result.debug_wav_path else ""
        reason = result.rejection_reason or "empty_transcript"
        if reason == "too_short":
            return f"Clip too short ({dur}) — hold Talk slightly longer.{wav_part}"
        if reason == "silent_audio":
            return f"No speech ({dur}, RMS {rms}{vad_part}) — check Input Microphone in Settings.{wav_part}"
        if reason == "vad_no_speech":
            return f"No speech detected ({dur}, RMS {rms}{vad_part}) — speak louder or lower VAD threshold.{wav_part}"
        if reason == "cancelled":
            return "Voice capture cancelled."
        return f"Whisper heard no words ({dur}, RMS {rms}{vad_part}).{wav_part}"

    def start_recording(self) -> None:
        if self.voice_pipeline is None:
            self.error_occurred.emit("", "Voice pipeline is not configured.")
            return
        try:
            self.voice_pipeline.start_listening(on_state=lambda s: self.state_changed.emit(s.value))
            self.voice_status.emit("Listening... click Stop Talking or press Ctrl+Space when done.")
        except Exception as exc:
            # Emit IDLE before error so the status bar retains the actionable mic error message.
            self.state_changed.emit(TurnState.IDLE.value)
            self.error_occurred.emit("", str(exc))

    def stop_recording(
        self,
        *,
        auto_send: bool = True,
        session_id: int | None = None,
        speak_output: bool = True,
    ) -> Future[Any]:
        async def _run() -> None:
            if self.voice_pipeline is None:
                return
            try:
                result = await asyncio.to_thread(
                    self.voice_pipeline.stop_listening_and_transcribe,
                    on_state=lambda s: self.state_changed.emit(s.value),
                )
            except Exception as exc:
                self.error_occurred.emit("", f"STT error: {exc}")
                self.voice_status.emit(f"STT error: {exc}")
                self.transcript_ready.emit("", 0.0)
                return

            self.stt_finished.emit(result)
            if result.is_empty:
                self.voice_status.emit(self._format_rejection_message(result))
                self.transcript_ready.emit("", result.stt_ms)
                return

            self.transcript_ready.emit(result.text, result.stt_ms)
            if auto_send:
                await self._run_turn_async(
                    result.text,
                    session_id=session_id,
                    speak_output=speak_output,
                    stt_ms=result.stt_ms,
                )

        self._active_future = self._submit(_run())
        return self._active_future

    async def _run_turn_async(
        self,
        user_text: str,
        *,
        session_id: int | None = None,
        speak_output: bool = False,
        stt_ms: float | None = None,
        verify_with_cloud: bool = False,
        cloud_approved: bool | None = None,
    ) -> TurnMetrics | None:
        def _on_event(event: LLMEvent) -> None:
            tid = event.turn_id or ""
            if event.type == LLMEventType.TEXT_DELTA and event.text:
                self.text_delta.emit(tid, event.text)
            elif event.type == LLMEventType.REASONING_DELTA and event.text:
                self.reasoning_delta.emit(tid, event.text)
            elif event.type == LLMEventType.ERROR and event.error:
                self.error_occurred.emit(tid, event.error)

        def _on_state(state: TurnState) -> None:
            self.state_changed.emit(state.value)

        try:
            if self.voice_pipeline is not None and speak_output and not verify_with_cloud:
                metrics = await self.voice_pipeline.run_spoken_turn(
                    user_text,
                    session_id=session_id,
                    speak_output=True,
                    stt_ms=stt_ms,
                    on_event=_on_event,
                    on_state=_on_state,
                )
            else:
                metrics = await self.controller.stream_user_turn(
                    user_text,
                    session_id=session_id,
                    verify_with_cloud=verify_with_cloud,
                    cloud_approved=cloud_approved,
                    on_event=_on_event,
                    on_state=_on_state,
                )
                metrics.stt_ms = stt_ms
            self.turn_finished.emit(metrics)
            return metrics
        except Exception as exc:
            self.error_occurred.emit("", str(exc))
            return None

    def submit_turn(
        self,
        user_text: str,
        session_id: int | None = None,
        *,
        speak_output: bool = False,
        stt_ms: float | None = None,
        verify_with_cloud: bool = False,
        cloud_approved: bool | None = None,
    ) -> Future[Any]:
        self._active_future = self._submit(
            self._run_turn_async(
                user_text,
                session_id=session_id,
                speak_output=speak_output,
                stt_ms=stt_ms,
                verify_with_cloud=verify_with_cloud,
                cloud_approved=cloud_approved,
            )
        )
        return self._active_future

    def cancel_turn(self) -> bool:
        if self.voice_pipeline is not None:
            return self.voice_pipeline.interrupt("user_clicked_stop")
        return self.controller.cancel_active_turn("user_clicked_stop")

    def replay_message_audio(self, message_id: int, text: str) -> Future[Any]:
        async def _run() -> None:
            if self.voice_pipeline is None:
                self.error_occurred.emit("", "Voice pipeline is not configured.")
                return
            self.replay_started.emit(message_id)
            try:
                await self.voice_pipeline.speak_text(
                    text,
                    on_state=lambda s: self.state_changed.emit(s.value),
                )
            except Exception as exc:
                self.error_occurred.emit("", f"Voice replay error: {exc}")
            finally:
                self.replay_finished.emit(message_id)

        return self._submit(_run())

    def run_sync_topics(self) -> Future[Any]:
        async def _run() -> None:
            try:
                topics = await asyncio.to_thread(self.controller.sync_topics)
                self.topics_updated.emit(topics)
            except Exception as exc:
                self.error_occurred.emit("", f"Topic sync failed: {exc}")

        return self._submit(_run())

    def run_prepare_topic(
        self,
        topic_id: int,
        *,
        generate_overview: bool = True,
        force_refresh: bool = False,
    ) -> Future[Any]:
        async def _run() -> None:
            try:
                res = await self.controller.prepare_active_topic(
                    topic_id=topic_id,
                    generate_overview=generate_overview,
                    force_refresh=force_refresh,
                    on_progress=lambda cur, tot, name: self.prepare_progress.emit(cur, tot, name),
                )
                self.prepare_finished.emit(res)
                topics = await asyncio.to_thread(self.controller.list_topics)
                self.topics_updated.emit(topics)
            except Exception as exc:
                self.error_occurred.emit("", f"Prepare Session failed: {exc}")

        return self._submit(_run())

    def run_web_search(self, query: str) -> Future[Any]:
        async def _run() -> None:
            try:
                sources, errors = await self.controller.research_web(query)
                self.web_results_ready.emit(sources, errors)
            except Exception as exc:
                self.error_occurred.emit("", f"Web search error: {exc}")

        return self._submit(_run())

    def run_fetch_url(self, url: str) -> Future[Any]:
        async def _run() -> None:
            try:
                src = await self.controller.fetch_manual_url(url)
                self.web_results_ready.emit([src], [])
            except Exception as exc:
                self.error_occurred.emit("", f"URL fetch error: {exc}")

        return self._submit(_run())
