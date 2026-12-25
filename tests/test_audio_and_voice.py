"""Tests for M2 audio helpers, playback queue, CPU STT/TTS guards, and VoicePipeline."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pytest

from config import AppConfig
from core.controller import StudyController
from core.events import LLMEventType
from core.schemas import MessageStatus, TurnState
from providers.fake import FakeLLMProvider, FakeScriptedResponse
from services.audio import (
    STT_TARGET_SAMPLE_RATE,
    AudioPlaybackQueue,
    CapturedAudio,
    FakeAudioRecorder,
    compute_peak_frame_rms,
    compute_rms,
    has_speech_energy,
    normalize_speech_audio,
    resample_mono_float32,
)
from services.stt import FakeSTTService, FasterWhisperSTT, STTError, STTResult
from services.tts import FakeTTSService
from services.voice_pipeline import VoicePipeline
from storage.sqlite import SQLiteStorage


def _make_voice_setup(
    tmp_path: Path,
    provider: FakeLLMProvider,
    *,
    recorder_audio: CapturedAudio | None = None,
    stt_transcript: str = "Checkpointing needs a vector DB, right?",
    play_log: list[tuple[int, int]] | None = None,
    play_delay: float = 0.0,
) -> tuple[VoicePipeline, FakeAudioRecorder, FakeSTTService, FakeTTSService, AudioPlaybackQueue]:
    cfg = AppConfig(
        _env_file=None,
        study_materials_dir=tmp_path / "materials",
        study_data_dir=tmp_path / "data",
        cache_dir=tmp_path / ".cache",
        models_dir=tmp_path / "models",
    )
    storage = SQLiteStorage(cfg.db_path)
    controller = StudyController(config=cfg, storage=storage, local_provider=provider)
    recorder = FakeAudioRecorder(audio=recorder_audio)
    stt = FakeSTTService(transcript=stt_transcript)
    tts = FakeTTSService()
    recorded_plays = play_log if play_log is not None else []

    def _play_fn(samples: np.ndarray, sample_rate: int, _dev: int | None) -> None:
        recorded_plays.append((samples.size, sample_rate))
        if play_delay > 0:
            time.sleep(play_delay)

    player = AudioPlaybackQueue(play_fn=_play_fn, stop_fn=lambda: None)
    pipeline = VoicePipeline(
        controller=controller,
        recorder=recorder,
        stt=stt,
        tts=tts,
        player=player,
        config=cfg,
    )
    return pipeline, recorder, stt, tts, player


def test_resample_and_energy_gate() -> None:
    t = np.linspace(0.0, 0.5, num=24_000, endpoint=False, dtype=np.float32)
    tone_48k = 0.1 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    resampled_16k = resample_mono_float32(tone_48k, 48_000, STT_TARGET_SAMPLE_RATE)
    assert resampled_16k.shape == (8_000,)
    assert resampled_16k.dtype == np.float32
    assert compute_rms(resampled_16k) > 0.05
    assert has_speech_energy(resampled_16k, STT_TARGET_SAMPLE_RATE) is True

    silence = np.zeros(STT_TARGET_SAMPLE_RATE, dtype=np.float32)
    assert has_speech_energy(silence, STT_TARGET_SAMPLE_RATE) is False
    short_loud = np.full(1000, 0.2, dtype=np.float32)
    assert has_speech_energy(short_loud, STT_TARGET_SAMPLE_RATE) is False


def test_playback_queue_orders_segments_and_interrupt_drops_stale() -> None:
    played: list[int] = []
    started_first = threading.Event()
    stopped = threading.Event()

    def _play_fn(samples: np.ndarray, _sr: int, _dev: int | None) -> None:
        tag = int(round(float(samples[0])))
        played.append(tag)
        if tag == 1:
            started_first.set()
            time.sleep(0.15)

    player = AudioPlaybackQueue(play_fn=_play_fn, stop_fn=stopped.set)
    try:
        player.set_active_turn("t1")
        assert player.enqueue("t1", np.array([1.0], dtype=np.float32), 16_000)
        assert player.enqueue("t1", np.array([2.0], dtype=np.float32), 16_000)
        assert player.enqueue("t1", np.array([3.0], dtype=np.float32), 16_000)

        assert started_first.wait(timeout=1.0)
        player.interrupt("t1")
        assert stopped.is_set()
        assert player.enqueue("t1", np.array([4.0], dtype=np.float32), 16_000) is False
        assert player.wait_until_idle(timeout=2.0)
        assert played == [1]

        # Subsequent turn plays cleanly in order.
        player.set_active_turn("t2")
        assert player.enqueue("t2", np.array([10.0], dtype=np.float32), 16_000)
        assert player.enqueue("t2", np.array([11.0], dtype=np.float32), 16_000)
        assert player.wait_until_idle(timeout=2.0)
        assert played == [1, 10, 11]
    finally:
        player.close()


async def test_voice_pipeline_end_to_end_and_blocks_reasoning_from_tts(tmp_path: Path) -> None:
    provider = FakeLLMProvider(
        scripted_responses=[
            FakeScriptedResponse(
                chunks=[
                    "Partially correct: checkpointing saves graph state. ",
                    "A vector DB is not required [S1].",
                ],
                reasoning_chunks=["SECRET_REASONING_NEVER_SPEAK"],
            )
        ]
    )
    play_log: list[tuple[int, int]] = []
    pipeline, recorder, stt, tts, player = _make_voice_setup(tmp_path, provider, play_log=play_log)
    try:
        states: list[TurnState] = []
        pipeline.start_listening(on_state=states.append)
        assert recorder.is_recording is True

        stt_res = pipeline.stop_listening_and_transcribe(on_state=states.append)
        assert stt_res.is_empty is False
        assert stt.call_count == 1

        spoken_clauses: list[str] = []
        metrics = await pipeline.run_spoken_turn(
            stt_res.text,
            stt_ms=stt_res.stt_ms,
            on_state=states.append,
            on_clause_spoken=spoken_clauses.append,
        )

        assert metrics.status == MessageStatus.COMPLETED
        assert metrics.stt_ms == stt_res.stt_ms
        assert metrics.first_audio_ms is not None
        assert metrics.tts_backend == "fake-tts"
        assert len(play_log) == 2
        assert len(tts.spoken_clauses) == 2
        assert all("SECRET_REASONING" not in c for c in tts.spoken_clauses)
        assert all("[S1]" not in c for c in tts.spoken_clauses)
        assert TurnState.LISTENING in states
        assert TurnState.TRANSCRIBING in states
        assert TurnState.SPEAKING in states
        assert states[-1] == TurnState.IDLE
    finally:
        pipeline.close()
        player.close()


async def test_voice_pipeline_silence_skips_llm_call(tmp_path: Path) -> None:
    provider = FakeLLMProvider()
    silent_audio = CapturedAudio(
        samples=np.zeros(STT_TARGET_SAMPLE_RATE, dtype=np.float32),
        sample_rate=STT_TARGET_SAMPLE_RATE,
        duration_seconds=1.0,
        rms=0.0,
    )
    pipeline, _rec, stt, _tts, player = _make_voice_setup(
        tmp_path, provider, recorder_audio=silent_audio
    )
    try:
        pipeline.start_listening()
        result = pipeline.stop_listening_and_transcribe()
        assert result.is_empty is True
        assert stt.call_count == 0
        assert len(provider.recorded_requests) == 0
        assert pipeline.controller.state_machine.state == TurnState.IDLE
    finally:
        pipeline.close()
        player.close()


async def test_voice_pipeline_interrupt_stops_turn_and_allows_next_turn(tmp_path: Path) -> None:
    provider = FakeLLMProvider(
        scripted_responses=[
            FakeScriptedResponse(
                chunks=[
                    "First long sentence to interrupt. ",
                    "Second sentence should not speak. ",
                    "Third sentence should not speak.",
                ],
                delay_per_chunk_seconds=0.03,
            ),
            FakeScriptedResponse(chunks=["Clean follow-up response."]),
        ]
    )
    pipeline, _rec, _stt, tts, player = _make_voice_setup(tmp_path, provider, play_delay=0.04)
    try:
        def _interrupt_on_second(evt) -> None:
            if evt.type == LLMEventType.TEXT_DELTA and "First long" in (evt.text or ""):
                pipeline.interrupt("user_stop")

        first = await pipeline.run_spoken_turn("Start", on_event=_interrupt_on_second)
        assert first.status == MessageStatus.CANCELLED
        assert all("Third sentence" not in c for c in tts.spoken_clauses)
        assert pipeline.controller.state_machine.state == TurnState.IDLE

        second = await pipeline.run_spoken_turn("Next", session_id=first.session_id)
        assert second.status == MessageStatus.COMPLETED
        assert "Clean follow-up response." in tts.spoken_clauses
    finally:
        pipeline.close()
        player.close()


def test_faster_whisper_missing_local_weights_raises_actionable_error(tmp_path: Path) -> None:
    stt = FasterWhisperSTT(
        model_size="base.en",
        download_root=tmp_path / "models" / "faster-whisper",
        local_files_only=True,
    )
    assert stt.has_local_weights() is False
    audio = CapturedAudio(
        samples=np.full(STT_TARGET_SAMPLE_RATE, 0.1, dtype=np.float32),
        sample_rate=STT_TARGET_SAMPLE_RATE,
        duration_seconds=1.0,
        rms=0.1,
    )
    with pytest.raises(STTError, match="download_voice_models.py"):
        stt.transcribe(audio)


def test_peak_frame_rms_accepts_short_word_in_quiet_clip_and_normalization() -> None:
    sr = STT_TARGET_SAMPLE_RATE
    # 2.5 s clip containing only a 0.25 s quiet-moderate word (RMS ~0.008 in clip? Actually much lower clip-wide!)
    samples = np.zeros(int(2.5 * sr), dtype=np.float32)
    t = np.linspace(0.0, 0.25, num=int(0.25 * sr), endpoint=False, dtype=np.float32)
    word = 0.012 * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)
    samples[int(1.0 * sr) : int(1.0 * sr) + word.size] = word

    assert compute_rms(samples) < 0.003
    assert compute_peak_frame_rms(samples, sr) > 0.006
    assert has_speech_energy(samples, sr) is True
    # Pure silence and ultra-short (<0.15 s) clicks stay rejected.
    assert has_speech_energy(np.zeros(sr, dtype=np.float32), sr) is False
    assert has_speech_energy(np.full(int(0.10 * sr), 0.2, dtype=np.float32), sr) is False

    # Normalization boosts quiet speech safely without touching dead silence.
    quiet = np.full(1600, 0.02, dtype=np.float32)
    boosted = normalize_speech_audio(quiet)
    assert float(np.max(np.abs(boosted))) > float(np.max(np.abs(quiet))) * 5.0
    assert float(np.max(np.abs(boosted))) <= 1.0

    dead_silence = np.full(1600, 0.0005, dtype=np.float32)
    unchanged = normalize_speech_audio(dead_silence)
    assert np.allclose(unchanged, dead_silence)


def test_stt_result_diagnostic_log_format() -> None:
    res = STTResult(
        text="Yes",
        duration_seconds=2.45,
        stt_ms=420.5,
        backend="faster-whisper:base.en (int8, cpu)",
        is_empty=False,
        rms=0.032,
        peak_rms=0.085,
        vad_peak_prob=0.82,
        vad_speech_ms=1650.0,
        vad_backend="silero-vad-onnx-v6 (cpu)",
    )
    log = res.format_diagnostic_log()
    assert "[Audio]" in log
    assert "[VAD]" in log
    assert "[STT]" in log
    assert "Accepted: True" in log
    assert "Duration: 2.45s" in log


async def test_voice_pipeline_debug_wav_opt_in_only(tmp_path: Path) -> None:
    import wave

    provider = FakeLLMProvider()
    pipeline, _rec, _stt, _tts, player = _make_voice_setup(tmp_path, provider)
    try:
        # Default save_raw_audio=False writes no WAV files.
        assert pipeline.config.save_raw_audio is False
        pipeline.start_listening()
        res_off = pipeline.stop_listening_and_transcribe()
        assert res_off.debug_wav_path is None
        assert not pipeline.config.audio_debug_dir.exists()

        # Opt-in save_raw_audio=True writes a valid mono 16-bit PCM WAV inside audio_debug/.
        pipeline.update_voice_settings(save_raw_audio=True)
        pipeline.start_listening()
        res_on = pipeline.stop_listening_and_transcribe()
        assert res_on.debug_wav_path is not None
        wav_path = Path(res_on.debug_wav_path)
        assert wav_path.is_file()
        assert pipeline.config.audio_debug_dir.resolve() in wav_path.resolve().parents
        with wave.open(str(wav_path), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == STT_TARGET_SAMPLE_RATE
            assert wf.getnframes() > 0
    finally:
        pipeline.close()
        player.close()
