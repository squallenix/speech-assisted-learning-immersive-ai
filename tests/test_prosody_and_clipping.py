"""Offline tests for prosody planning, audio polish, clipping telemetry, adaptive VAD, and pipeline wiring."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np

from config import AppConfig
from core.controller import StudyController
from providers.fake import FakeLLMProvider, FakeScriptedResponse
from services.audio import AudioPlaybackQueue, CapturedAudio, FakeAudioRecorder, compute_clipping_ratio
from services.prosody import plan_clause_prosody, polish_tts_audio
from services.stt import FakeSTTService, STTResult
from services.tts import FakeTTSService
from services.vad import VADEndpointTracker, VADState
from services.vocabulary import VocabularyService
from services.voice_pipeline import VoicePipeline
from storage.sqlite import SQLiteStorage


class _SequenceVAD:
    def __init__(self, probs: list[float]) -> None:
        self._probs = list(probs)
        self._idx = 0

    @property
    def backend_name(self) -> str:
        return "seq-vad"

    def speech_probability(self, _frame_16k: np.ndarray) -> float:
        if self._idx >= len(self._probs):
            return 0.0
        val = self._probs[self._idx]
        self._idx += 1
        return val

    def reset(self) -> None:
        pass


def test_plan_clause_prosody_bounded() -> None:
    off = plan_clause_prosody("What is RAG?", base_speed=1.0, enabled=False)
    assert off.speed == 1.0 and off.pause_after_ms == 0 and off.style_tag == "neutral"

    q = plan_clause_prosody("How does checkpointing work?", base_speed=1.0, enabled=True)
    assert q.style_tag == "question"
    assert 0.92 <= q.speed < 1.0
    assert q.pause_after_ms == 140

    emph = plan_clause_prosody("Actually, that is incorrect.", base_speed=1.0, enabled=True)
    assert emph.style_tag == "emphatic"
    assert 0.92 <= emph.speed < 1.0

    long_clause = "This is a much longer explanatory clause " * 4
    lc = plan_clause_prosody(long_clause, base_speed=1.0, enabled=True)
    assert lc.style_tag == "long"
    assert 1.0 < lc.speed <= 1.08


def test_polish_tts_audio_fades_trims_and_pads() -> None:
    sr = 16_000
    tone = np.full(int(0.2 * sr), 0.5, dtype=np.float32)
    trailing_silence = np.zeros(int(0.3 * sr), dtype=np.float32)
    raw = np.concatenate([tone, trailing_silence])

    polished = polish_tts_audio(raw, sr, fade_ms=10.0, pause_after_ms=80, trim_trailing_silence=True)
    # Edges smoothly start/end at 0.0 (click-free) and excess trailing silence was trimmed.
    assert abs(float(polished[0])) < 1e-4
    assert abs(float(polished[-1])) < 1e-4
    assert polished.size < raw.size
    assert polished.size > tone.size


def test_clipping_ratio_and_diagnostic_warning() -> None:
    clean = np.full(1000, 0.2, dtype=np.float32)
    assert compute_clipping_ratio(clean) == 0.0

    clipped = np.concatenate([np.full(50, 0.99, dtype=np.float32), np.full(950, 0.2, dtype=np.float32)])
    ratio = compute_clipping_ratio(clipped)
    assert abs(ratio - 0.05) < 1e-6

    res = STTResult(
        text="hello",
        duration_seconds=1.0,
        stt_ms=10.0,
        backend="fake",
        is_empty=False,
        rms=0.2,
        peak_rms=0.4,
        clipping_ratio=ratio,
        entity_resolutions=["ttl->Test-Time Training (alias:1.00)"],
    )
    log = res.format_diagnostic_log()
    assert "Clip: 5.00%" in log
    assert "clipping detected" in log.lower()
    assert "[Vocab] Resolved:" in log


def test_vad_adaptive_silence_and_max_utterance() -> None:
    frame = np.zeros(1600, dtype=np.float32)  # 100 ms per frame at 16 kHz

    # Short utterance (<1200ms) with adaptive_silence=True needs 1.25x silence (500ms -> 625ms).
    short_vad = _SequenceVAD([0.9, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    tracker = VADEndpointTracker(
        short_vad,
        sample_rate=16_000,
        speech_threshold=0.5,
        min_speech_ms=200,
        silence_endpoint_ms=500,
        adaptive_silence=True,
    )
    assert tracker.process_frame(frame).speech_started is False
    assert tracker.process_frame(frame).speech_started is True
    # 500 ms silence should NOT endpoint yet because adaptive window is 625 ms.
    for _ in range(5):
        assert tracker.process_frame(frame).endpoint_reached is False
    # 700 ms silence DOES endpoint.
    assert tracker.process_frame(frame).endpoint_reached is False  # 600 ms
    assert tracker.process_frame(frame).endpoint_reached is True   # 700 ms

    # Max utterance cap forces endpoint even during continuous speech.
    cap_vad = _SequenceVAD([0.9] * 20)
    cap_tracker = VADEndpointTracker(
        cap_vad,
        sample_rate=16_000,
        speech_threshold=0.5,
        min_speech_ms=100,
        silence_endpoint_ms=500,
        max_utterance_ms=1000,
    )
    endpointed = any(cap_tracker.process_frame(frame).endpoint_reached for _ in range(15))
    assert endpointed is True


def test_voice_pipeline_hotwords_entity_resolution_and_spoken_override(tmp_path: Path) -> None:
    cfg = AppConfig(
        study_data_dir=tmp_path / "data",
        study_materials_dir=tmp_path / "mats",
        cache_dir=tmp_path / "cache",
        models_dir=tmp_path / "models",
        tts_prosody_enabled=True,
    )
    cfg.ensure_data_dirs()
    storage = SQLiteStorage(cfg.db_path)
    storage.initialize()
    vocab = VocabularyService(storage)
    vocab.add_or_update_entry("SQLite", alias="sequel lite", spoken_override="Ess-Que-Lite")

    llm = FakeLLMProvider(
        model_id="fake-local",
        default_response=FakeScriptedResponse(
            text="SQLite stores local data reliably. Ready for more?"
        ),
    )
    controller = StudyController(
        config=cfg,
        storage=storage,
        local_provider=llm,
        vocabulary_service=vocab,
    )
    recorder = FakeAudioRecorder(
        CapturedAudio(
            samples=np.full(16_000, 0.1, dtype=np.float32),
            sample_rate=16_000,
            duration_seconds=1.0,
            rms=0.1,
            peak_rms=0.1,
        )
    )
    stt = FakeSTTService(transcript="How does sequel lite store data?")
    tts = FakeTTSService()
    player = AudioPlaybackQueue(
        output_device=None,
        play_fn=lambda _s, _sr, _d: None,
        stop_fn=lambda: None,
    )
    pipeline = VoicePipeline(
        controller=controller,
        recorder=recorder,
        stt=stt,
        tts=tts,
        player=player,
        config=cfg,
        vocabulary_service=vocab,
    )

    try:
        pipeline.start_listening()
        result = pipeline.stop_listening_and_transcribe()
        assert stt.last_hotwords is not None and "SQLite" in stt.last_hotwords
        assert result.raw_text == "How does sequel lite store data?"
        assert result.text == "How does SQLite store data?"
        assert len(result.entity_resolutions) == 1

        metrics = asyncio.run(pipeline.run_spoken_turn(result.text, speak_output=True))
        # Displayed transcript preserves canonical "SQLite".
        assert "SQLite" in metrics.assistant_text
        # Spoken TTS path received ONLY the pronunciation override "Ess-Que-Lite".
        assert any("Ess-Que-Lite" in clause for clause in tts.spoken_clauses)
        assert all("SQLite" not in clause for clause in tts.spoken_clauses)

        # On-demand speak_text replays even when auto voice output is disabled.
        tts.spoken_clauses.clear()
        cfg.voice_output_enabled = False
        replayed = asyncio.run(pipeline.speak_text("SQLite uses WAL mode."))
        assert replayed is True
        assert any("Ess-Que-Lite" in clause for clause in tts.spoken_clauses)
    finally:
        pipeline.close()
