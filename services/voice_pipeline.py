"""Half-duplex push-to-talk voice pipeline with overlapping sentence-streamed TTS.

Explicit flow (Section 9):
IDLE -> LISTENING -> TRANSCRIBING -> GENERATING / SPEAKING -> IDLE (ERROR/CANCELLED from any active state).

Safety invariants:
- Only `event.is_speakable` TEXT_DELTA tokens enter the clause buffer / TTS (never reasoning or tool JSON).
- Empty or silent recordings never trigger an LLM request.
- One turn-scoped CancellationToken is shared across STT, LLM streaming, TTS synthesis, and playback.
- Interrupt immediately cancels recording/generation, clears pending TTS clauses, and stops audio playback.
"""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
import time
from collections.abc import Callable
from typing import Any, Literal

from config import AppConfig
from core.controller import StudyController, TurnMetrics
from core.events import CancellationToken, LLMEvent, LLMEventType
from core.schemas import MessageStatus, TurnState
from services.audio import AudioPlayerProtocol, RecorderProtocol, save_debug_wav
from services.entity_resolution import resolve_transcript_entities
from services.pronunciation import apply_pronunciation_overrides
from services.prosody import plan_clause_prosody, polish_tts_audio
from services.speech_buffer import SpeakableClauseBuffer
from services.stt import STTError, STTResult, STTService
from services.tts import TTSError, TTSService
from services.vad import VADEndpointTracker, VADFrameDecision, VADState
from services.vocabulary import VocabularyService

logger = logging.getLogger(__name__)


class VoicePipeline:
    """Coordinates push-to-talk capture, CPU STT, streaming LLM, and overlapping CPU TTS."""

    def __init__(
        self,
        *,
        controller: StudyController,
        recorder: RecorderProtocol,
        stt: STTService,
        tts: TTSService,
        player: AudioPlayerProtocol,
        config: AppConfig,
        vad_tracker: VADEndpointTracker | None = None,
        vocabulary_service: VocabularyService | None = None,
    ) -> None:
        self.controller = controller
        self.recorder = recorder
        self.stt = stt
        self.tts = tts
        self.player = player
        self.config = config
        self.vad_tracker = vad_tracker
        self.vocabulary_service = vocabulary_service

        self._lock = threading.Lock()
        self._active_token: CancellationToken | None = None
        self._active_tts_queue: queue.Queue[str | None] | None = None
        self.last_stt_result: STTResult | None = None

    def process_vad_frame(self, frame_16k: Any) -> VADFrameDecision:
        """Process an optional 16 kHz audio frame for hands-free VAD / barge-in."""
        if self.vad_tracker is None or not self.config.vad_enabled:
            return VADFrameDecision(
                state=VADState.SILENCE,
                speech_prob=0.0,
                speech_started=False,
                endpoint_reached=False,
            )
        decision = self.vad_tracker.process_frame(frame_16k)
        if decision.speech_started and self.config.vad_barge_in_enabled:
            self.interrupt("vad_barge_in")
        return decision

    @property
    def is_listening(self) -> bool:
        return self.recorder.is_recording

    @property
    def live_input_rms(self) -> float:
        return float(getattr(self.recorder, "live_rms", 0.0))

    @property
    def recording_elapsed_seconds(self) -> float:
        return float(getattr(self.recorder, "recording_elapsed_seconds", 0.0))

    def update_voice_settings(
        self,
        *,
        input_device: int | None = None,
        output_device: int | None = None,
        stt_model_size: str | None = None,
        stt_language: str | None = None,
        stt_hotwords: str | None = None,
        tts_backend: Literal["auto", "kokoro", "os", "off"] | None = None,
        tts_voice: str | None = None,
        tts_speed: float | None = None,
        tts_prosody_enabled: bool | None = None,
        save_raw_audio: bool | None = None,
        vad_speech_threshold: float | None = None,
        language_specified: bool = False,
    ) -> None:
        self.config.audio_input_device = input_device
        self.config.audio_output_device = output_device
        if stt_model_size is not None:
            self.config.stt_model_size = stt_model_size
        if language_specified or stt_language is not None:
            cleaned_lang = (stt_language or "").strip().lower()
            self.config.stt_language = None if (not cleaned_lang or cleaned_lang == "auto") else cleaned_lang
        if stt_hotwords is not None:
            self.config.stt_hotwords = stt_hotwords
        if tts_backend is not None:
            self.config.tts_backend = tts_backend
        if tts_voice is not None:
            self.config.tts_voice = tts_voice
        if tts_speed is not None:
            self.config.tts_speed = tts_speed
        if tts_prosody_enabled is not None:
            self.config.tts_prosody_enabled = bool(tts_prosody_enabled)
        if save_raw_audio is not None:
            self.config.save_raw_audio = bool(save_raw_audio)
        if vad_speech_threshold is not None:
            self.config.vad_speech_threshold = float(vad_speech_threshold)
            if self.vad_tracker is not None:
                self.vad_tracker.speech_threshold = float(vad_speech_threshold)

        if hasattr(self.player, "set_output_device"):
            self.player.set_output_device(output_device)
        if hasattr(self.stt, "reconfigure"):
            reconf_kwargs: dict[str, Any] = {
                "model_size": stt_model_size,
                "hotwords": stt_hotwords,
                "vad_threshold": vad_speech_threshold,
            }
            if language_specified or stt_language is not None:
                reconf_kwargs["language"] = self.config.stt_language
            self.stt.reconfigure(**reconf_kwargs)
        if hasattr(self.tts, "reconfigure"):
            self.tts.reconfigure(mode=tts_backend, voice=tts_voice, speed=tts_speed)

    def start_listening(self, *, on_state: Callable[[TurnState], None] | None = None) -> None:
        """Interrupt any active speech/turn and begin push-to-talk capture (half-duplex)."""
        self.interrupt("push_to_talk_barge_in")
        self.controller.state_machine.reset()
        self.recorder.start(device=self.config.audio_input_device)
        self.controller.state_machine.transition(TurnState.LISTENING)
        if on_state is not None:
            on_state(self.controller.state_machine.state)

    def stop_listening_and_transcribe(
        self,
        *,
        on_state: Callable[[TurnState], None] | None = None,
    ) -> STTResult:
        """Stop capture, run CPU STT, and return transcript (empty clips reset cleanly to IDLE)."""
        if not self.recorder.is_recording:
            return STTResult(text="", duration_seconds=0.0, stt_ms=0.0, is_empty=True)

        audio = self.recorder.stop()
        token = CancellationToken()
        with self._lock:
            self._active_token = token

        if self.controller.state_machine.state == TurnState.LISTENING:
            self.controller.state_machine.transition(TurnState.TRANSCRIBING, turn_id=token.turn_id)
            if on_state is not None:
                on_state(self.controller.state_machine.state)

        dynamic_hotwords: str | None = self.config.stt_hotwords or None
        if self.vocabulary_service is not None:
            active_topic_name: str | None = None
            topic_id = getattr(self.controller, "active_topic_id", None)
            if topic_id is not None:
                topic = self.controller.storage.get_topic(topic_id)
                if topic:
                    active_topic_name = str(topic.get("name") or "") or None
            built_hotwords = self.vocabulary_service.build_dynamic_hotwords(
                manual_hotwords=self.config.stt_hotwords,
                active_topic_name=active_topic_name,
            )
            dynamic_hotwords = built_hotwords or None

        try:
            result = self.stt.transcribe(
                audio,
                hotwords=dynamic_hotwords,
                cancel_token=token,
            )
        except STTError:
            self.controller.state_machine.reset()
            if on_state is not None:
                on_state(TurnState.IDLE)
            raise
        except Exception as exc:
            self.controller.state_machine.reset()
            if on_state is not None:
                on_state(TurnState.IDLE)
            raise STTError(str(exc)) from exc
        finally:
            with self._lock:
                if self._active_token is token:
                    self._active_token = None

        if not result.is_empty and self.vocabulary_service is not None:
            entities = self.vocabulary_service.list_entities()
            if entities:
                resolution = resolve_transcript_entities(result.text, entities)
                if resolution.matches:
                    result.raw_text = resolution.raw_text
                    result.text = resolution.resolved_text
                    result.entity_resolutions = [
                        f"{m.matched_text}->{m.canonical_name} ({m.method}:{m.score:.2f})"
                        for m in resolution.matches
                    ]

        if self.config.save_raw_audio and audio.samples.size > 0:
            try:
                wav_path = save_debug_wav(
                    audio,
                    self.config.audio_debug_dir,
                    tag="rejected" if result.is_empty else "ok",
                )
                result.debug_wav_path = str(wav_path)
            except Exception as exc:
                logger.warning("Could not save debug WAV: %s", exc)

        self.last_stt_result = result
        logger.info("\n%s", result.format_diagnostic_log())

        if token.is_cancelled or result.is_empty:
            self.controller.state_machine.reset()
            if on_state is not None:
                on_state(TurnState.IDLE)

        return result

    async def run_spoken_turn(
        self,
        user_text: str,
        *,
        session_id: int | None = None,
        speak_output: bool = True,
        stt_ms: float | None = None,
        on_event: Callable[[LLMEvent], None] | None = None,
        on_state: Callable[[TurnState], None] | None = None,
        on_clause_spoken: Callable[[str], None] | None = None,
    ) -> TurnMetrics:
        """Stream a local tutor turn while overlapping sentence-buffered CPU TTS playback."""
        self.interrupt("superseded_by_new_turn")

        token = CancellationToken()
        tts_enabled = bool(speak_output and self.config.voice_output_enabled and self.tts.is_available())
        clause_buffer = SpeakableClauseBuffer()
        clause_queue: queue.Queue[str | None] = queue.Queue(maxsize=64)

        turn_started = time.perf_counter()
        first_audio_lock = threading.Lock()
        first_audio_ms_box: list[float | None] = [None]
        tts_backend_box: list[str | None] = [self.tts.backend_name if tts_enabled else None]
        speaking_emitted = False

        with self._lock:
            self._active_token = token
            self._active_tts_queue = clause_queue if tts_enabled else None

        if tts_enabled:
            self.player.set_active_turn(token.turn_id)

        def _mark_first_audio() -> None:
            nonlocal speaking_emitted
            if token.is_cancelled:
                return
            with first_audio_lock:
                if first_audio_ms_box[0] is None:
                    first_audio_ms_box[0] = round((time.perf_counter() - turn_started) * 1000.0, 2)
                should_emit = not speaking_emitted
                speaking_emitted = True
            if should_emit and on_state is not None:
                on_state(TurnState.SPEAKING)

        def _tts_worker() -> None:
            pronunciation_overrides: dict[str, str] = {}
            if self.vocabulary_service is not None:
                try:
                    name_low = self.tts.backend_name.lower()
                    backend_key = "kokoro" if "kokoro" in name_low else ("os" if "sapi" in name_low else "all")
                    pronunciation_overrides = self.vocabulary_service.get_active_pronunciation_map(backend_key)
                except Exception:
                    pronunciation_overrides = {}
            prosody_on = bool(getattr(self.config, "tts_prosody_enabled", True))

            while True:
                item = clause_queue.get()
                try:
                    if item is None:
                        return
                    if token.is_cancelled:
                        continue
                    spoken_item = apply_pronunciation_overrides(item, pronunciation_overrides)
                    plan = plan_clause_prosody(
                        spoken_item,
                        base_speed=self.config.tts_speed,
                        enabled=prosody_on,
                    )
                    try:
                        synth = self.tts.synthesize(
                            spoken_item,
                            voice=self.config.tts_voice,
                            speed=plan.speed,
                            cancel_token=token,
                        )
                    except TTSError:
                        continue
                    if synth is None or token.is_cancelled:
                        continue
                    polished_samples = polish_tts_audio(
                        synth.samples,
                        synth.sample_rate,
                        pause_after_ms=plan.pause_after_ms if prosody_on else 0,
                    )
                    tts_backend_box[0] = synth.backend
                    enqueued = self.player.enqueue(
                        token.turn_id,
                        polished_samples,
                        synth.sample_rate,
                        on_started=_mark_first_audio,
                    )
                    if enqueued and on_clause_spoken is not None:
                        try:
                            on_clause_spoken(item)
                        except Exception:
                            pass
                finally:
                    clause_queue.task_done()

        tts_thread: threading.Thread | None = None
        if tts_enabled:
            tts_thread = threading.Thread(target=_tts_worker, name=f"TTS-{token.turn_id[:6]}", daemon=True)
            tts_thread.start()

        def _push_clause(clause: str) -> None:
            if not tts_enabled or token.is_cancelled or not clause:
                return
            try:
                clause_queue.put_nowait(clause)
            except queue.Full:
                pass

        def _on_event_with_tts(event: LLMEvent) -> None:
            if event.turn_id is not None and event.turn_id != token.turn_id:
                return
            if on_event is not None:
                on_event(event)
            # Strict TTS guard: ONLY speakable TEXT_DELTA events enter clause buffer.
            if tts_enabled and event.type == LLMEventType.TEXT_DELTA and event.is_speakable and event.text:
                if not token.is_cancelled:
                    for clause in clause_buffer.push(event.text):
                        _push_clause(clause)
            elif event.type in {LLMEventType.CANCELLED, LLMEventType.ERROR}:
                self._drain_tts_queue(clause_queue)
                self.player.interrupt(token.turn_id)

        try:
            metrics = await self.controller.stream_user_turn(
                user_text,
                session_id=session_id,
                cancel_token=token,
                on_event=_on_event_with_tts,
                on_state=on_state,
            )

            if tts_enabled:
                if metrics.status == MessageStatus.COMPLETED and not token.is_cancelled:
                    for tail_clause in clause_buffer.flush():
                        _push_clause(tail_clause)
                else:
                    self._drain_tts_queue(clause_queue)
                    self.player.interrupt(token.turn_id)

                try:
                    clause_queue.put_nowait(None)
                except queue.Full:
                    pass
                if tts_thread is not None:
                    await asyncio.to_thread(tts_thread.join, 15.0)

                if metrics.status == MessageStatus.COMPLETED and not token.is_cancelled:
                    await asyncio.to_thread(self.player.wait_until_idle, 30.0)
                    if on_state is not None:
                        self.controller.state_machine.reset()
                        on_state(TurnState.IDLE)
        finally:
            if tts_thread is not None and tts_thread.is_alive():
                try:
                    clause_queue.put_nowait(None)
                except queue.Full:
                    pass
            with self._lock:
                if self._active_token is token:
                    self._active_token = None
                if self._active_tts_queue is clause_queue:
                    self._active_tts_queue = None

        metrics.stt_ms = stt_ms
        with first_audio_lock:
            metrics.first_audio_ms = first_audio_ms_box[0]
        metrics.tts_backend = tts_backend_box[0]
        return metrics

    async def speak_text(
        self,
        text: str,
        *,
        on_state: Callable[[TurnState], None] | None = None,
        on_clause_spoken: Callable[[str], None] | None = None,
    ) -> bool:
        """Synthesize and play an existing message on demand (ignores auto-TTS toggle)."""
        self.interrupt("replay_message")
        cleaned = (text or "").strip()
        if not cleaned or not self.tts.is_available():
            return False

        buffer = SpeakableClauseBuffer()
        clauses = buffer.push(cleaned)
        clauses.extend(buffer.flush())
        if not clauses:
            return False

        token = CancellationToken()
        with self._lock:
            self._active_token = token
        self.player.set_active_turn(token.turn_id)

        pronunciation_overrides: dict[str, str] = {}
        if self.vocabulary_service is not None:
            try:
                name_low = self.tts.backend_name.lower()
                backend_key = "kokoro" if "kokoro" in name_low else ("os" if "sapi" in name_low else "all")
                pronunciation_overrides = self.vocabulary_service.get_active_pronunciation_map(backend_key)
            except Exception:
                pronunciation_overrides = {}
        prosody_on = bool(getattr(self.config, "tts_prosody_enabled", True))
        speaking_emitted = False

        def _mark_started() -> None:
            nonlocal speaking_emitted
            if token.is_cancelled or speaking_emitted:
                return
            speaking_emitted = True
            if on_state is not None:
                on_state(TurnState.SPEAKING)

        try:
            for clause in clauses:
                if token.is_cancelled:
                    break
                spoken_item = apply_pronunciation_overrides(clause, pronunciation_overrides)
                plan = plan_clause_prosody(
                    spoken_item,
                    base_speed=self.config.tts_speed,
                    enabled=prosody_on,
                )
                try:
                    synth = await asyncio.to_thread(
                        self.tts.synthesize,
                        spoken_item,
                        voice=self.config.tts_voice,
                        speed=plan.speed,
                        cancel_token=token,
                    )
                except TTSError:
                    continue
                if synth is None or token.is_cancelled:
                    continue
                polished = polish_tts_audio(
                    synth.samples,
                    synth.sample_rate,
                    pause_after_ms=plan.pause_after_ms if prosody_on else 0,
                )
                enqueued = self.player.enqueue(
                    token.turn_id,
                    polished,
                    synth.sample_rate,
                    on_started=_mark_started,
                )
                if enqueued and on_clause_spoken is not None:
                    try:
                        on_clause_spoken(clause)
                    except Exception:
                        pass

            if not token.is_cancelled:
                await asyncio.to_thread(self.player.wait_until_idle, 30.0)
        finally:
            with self._lock:
                if self._active_token is token:
                    self._active_token = None
            if on_state is not None:
                self.controller.state_machine.reset()
                on_state(TurnState.IDLE)

        return not token.is_cancelled

    def _drain_tts_queue(self, q: queue.Queue[str | None]) -> None:
        while True:
            try:
                item = q.get_nowait()
                q.task_done()
                if item is None:
                    break
            except queue.Empty:
                break

    def interrupt(self, reason: str = "user_interrupt") -> bool:
        """Immediately stop recording, cancel active turn, drop queued TTS, and halt playback."""
        interrupted = False
        if self.recorder.is_recording:
            self.recorder.cancel()
            interrupted = True

        with self._lock:
            token = self._active_token
            tts_q = self._active_tts_queue

        if token is not None and not token.is_cancelled:
            token.cancel(reason)
            interrupted = True

        if self.controller.cancel_active_turn(reason):
            interrupted = True

        if tts_q is not None:
            self._drain_tts_queue(tts_q)

        self.player.interrupt(token.turn_id if token is not None else None)
        if self.controller.state_machine.state != TurnState.IDLE:
            self.controller.state_machine.reset()
        return interrupted

    def close(self) -> None:
        self.interrupt("shutdown")
        self.player.close()
