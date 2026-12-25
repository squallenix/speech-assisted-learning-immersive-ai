"""Tests for M5 cloud advisor, privacy guard, hybrid router, fallbacks, and local-only speech."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import openai
import pytest

from config import AppConfig
from core.controller import StudyController
from core.events import CancellationToken
from core.routing import HybridRouter
from core.schemas import EvidencePassage, InferenceMode, MessageStatus, StudyMode, TurnState
from providers.cloud import CloudAdvisorProvider, CloudCircuitBreaker
from providers.fake import FakeLLMProvider, FakeScriptedResponse
from services.audio import AudioPlaybackQueue, FakeAudioRecorder
from services.privacy import PrivacyGuard
from services.stt import FakeSTTService
from services.tts import FakeTTSService
from services.voice_pipeline import VoicePipeline
from storage.sqlite import SQLiteStorage


class _MockCloudClient:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls = 0
        self.payloads: list[dict[str, Any]] = []
        self.models = SimpleNamespace(list=self._list_models)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _list_models(self) -> Any:
        return SimpleNamespace(data=[SimpleNamespace(id="nvidia/nemotron-3-ultra")])

    async def _create(self, **kwargs: Any) -> Any:
        self.calls += 1
        self.payloads.append(kwargs)
        outcome = self._outcomes.pop(0) if self._outcomes else ""
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(
            model=kwargs.get("model", "nvidia/nemotron-3-ultra"),
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content=str(outcome)),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=40, total_tokens=140),
        )


def _valid_advisory_json(*, evidence_ids: list[str] | None = None, correction: str = "Vector DB not required.") -> str:
    return json.dumps(
        {
            "status": "ok",
            "claims": [
                {
                    "claim_id": "C1",
                    "claim": "Checkpointing requires a vector DB",
                    "verdict": "incorrect",
                    "correction": correction,
                    "evidence_ids": evidence_ids if evidence_ids is not None else ["S1"],
                    "uncertainty": "none noted",
                }
            ],
            "missing_evidence": [],
            "recommended_follow_up": "How does a thread ID relate to persisted state?",
        }
    )


def _make_cfg(tmp_path: Path, *, cloud_enabled: bool = True, mode: str = "hybrid_manual") -> AppConfig:
    cfg = AppConfig(
        _env_file=None,
        study_materials_dir=tmp_path / "materials",
        study_data_dir=tmp_path / "data",
        cache_dir=tmp_path / ".cache",
        models_dir=tmp_path / "models",
        cloud_enabled=cloud_enabled,
        cloud_model_id="nvidia/test-advisor",
        cloud_api_key="nvapi-test-secret-key-123",
        default_mode=mode,  # type: ignore[arg-type]
    )
    cfg.ensure_data_dirs()
    return cfg


def test_privacy_guard_blocks_local_only_and_redacts_secrets(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    storage = SQLiteStorage(cfg.db_path)
    storage.initialize()
    guard = PrivacyGuard(config=cfg, storage=storage)

    private_topic = storage.create_topic(
        name="private_notes", folder_path=str(tmp_path / "priv"), local_only=True
    )
    public_topic = storage.create_topic(
        name="public_rag", folder_path=str(tmp_path / "pub"), local_only=False
    )

    p_priv = EvidencePassage(
        source_id="S1",
        title="Secret Doc",
        path_or_url="priv/doc.md",
        excerpt="Private content.",
        topic_id=private_topic,
        local_only=True,
    )
    p_pub = EvidencePassage(
        source_id="S2",
        title="Public Doc",
        path_or_url="pub/doc.md",
        excerpt="Public content with nvapi-test-secret-key-123.",
        topic_id=public_topic,
        local_only=False,
    )

    # Entire private topic blocked.
    blocked = guard.build_outbound_context(
        user_text="Check private notes",
        evidence_passages=[p_priv],
        topic_id=private_topic,
    )
    assert blocked.blocked_reason is not None
    assert blocked.permitted_passages == []

    # Mixed passages on public topic: private passage strictly stripped, secret redacted.
    mixed = guard.build_outbound_context(
        user_text="Compare with nvapi-test-secret-key-123",
        evidence_passages=[p_priv, p_pub],
        topic_id=public_topic,
    )
    assert mixed.blocked_reason is None
    assert mixed.blocked_passage_count == 1
    assert mixed.allowed_source_ids == {"S2"}
    assert "nvapi-test-secret-key-123" not in mixed.preview_text
    assert "[REDACTED]" in mixed.preview_text


def test_hybrid_router_rules() -> None:
    router = HybridRouter()
    assert not router.decide(
        mode=InferenceMode.LOCAL,
        cloud_enabled=True,
        cloud_available=True,
        topic_local_only=False,
        verify_with_cloud=True,
        user_text="Compare BM25 vs dense retrieval",
        study_mode=StudyMode.RESEARCH,
    ).use_cloud

    assert router.decide(
        mode=InferenceMode.HYBRID_MANUAL,
        cloud_enabled=True,
        cloud_available=True,
        topic_local_only=False,
        verify_with_cloud=True,
        user_text="Hi",
        study_mode=StudyMode.DISCUSSION,
    ).use_cloud

    assert not router.decide(
        mode=InferenceMode.HYBRID_MANUAL,
        cloud_enabled=True,
        cloud_available=True,
        topic_local_only=True,
        verify_with_cloud=True,
        user_text="Hi",
        study_mode=StudyMode.DISCUSSION,
    ).use_cloud

    assert router.decide(
        mode=InferenceMode.HYBRID_AUTO,
        cloud_enabled=True,
        cloud_available=True,
        topic_local_only=False,
        verify_with_cloud=False,
        user_text="Compare HNSW vs IVF trade-offs in RAG architecture.",
        study_mode=StudyMode.DISCUSSION,
    ).use_cloud


async def test_cloud_advisor_retries_429_rejects_invented_ids_and_no_auth_retry(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    storage = SQLiteStorage(cfg.db_path)
    storage.initialize()
    guard = PrivacyGuard(config=cfg, storage=storage)
    outbound = guard.build_outbound_context(
        user_text="Checkpointing uses a vector DB?",
        evidence_passages=[
            EvidencePassage(
                source_id="S1",
                title="Checkpointing",
                path_or_url="checkpointing.md",
                excerpt="Persists graph execution state.",
            )
        ],
    )

    # 1. Transient 429 retries once and succeeds with fenced JSON.
    req = httpx.Request("POST", "https://integrate.api.nvidia.com/v1/chat/completions")
    resp_429 = httpx.Response(429, request=req, headers={"Retry-After": "0.01"})
    client_ok = _MockCloudClient(
        [
            openai.RateLimitError("Too many requests", response=resp_429, body=None),
            "```json\n" + _valid_advisory_json(evidence_ids=["S1"]) + "\n```",
        ]
    )
    provider = CloudAdvisorProvider(
        model_id="nvidia/test",
        api_key="test-key",
        timeout_seconds=10.0,
        max_retries=2,
        client=client_ok,
    )
    res = await provider.advise(outbound)
    assert res.outcome == "ok"
    assert res.packet is not None
    assert client_ok.calls == 2

    # 2. Invented source ID (S99) rejected immediately with ZERO retries.
    client_bad_id = _MockCloudClient([_valid_advisory_json(evidence_ids=["S99"])])
    provider_bad = CloudAdvisorProvider(
        model_id="nvidia/test", api_key="test-key", max_retries=2, client=client_bad_id
    )
    res_bad = await provider_bad.advise(outbound)
    assert res_bad.packet is None
    assert res_bad.outcome == "fallback"
    assert "S99" in (res_bad.error or "")
    assert client_bad_id.calls == 1

    # 3. 401 auth error is NEVER retried, and repeated failures open the circuit breaker.
    resp_401 = httpx.Response(401, request=req)
    client_401 = _MockCloudClient(
        [openai.AuthenticationError("Bad key", response=resp_401, body=None)]
    )
    cb = CloudCircuitBreaker(failure_threshold=1, cooldown_seconds=30.0)
    provider_401 = CloudAdvisorProvider(
        model_id="nvidia/test",
        api_key="bad-key",
        max_retries=2,
        client=client_401,
        circuit_breaker=cb,
    )
    res_401 = await provider_401.advise(outbound)
    assert res_401.outcome == "auth_error"
    assert client_401.calls == 1
    assert cb.is_open() is True

    # Subsequent call blocked immediately by circuit breaker.
    res_open = await provider_401.advise(outbound)
    assert res_open.outcome == "fallback"
    assert "circuit breaker" in (res_open.error or "").lower()
    assert client_401.calls == 1


async def test_hybrid_turn_speaks_only_local_output_and_keeps_sources(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, cloud_enabled=True, mode="hybrid_manual")
    storage = SQLiteStorage(cfg.db_path)
    storage.initialize()
    guard = PrivacyGuard(config=cfg, storage=storage)
    guard.acknowledge_consent()

    mock_cloud = _MockCloudClient(
        [_valid_advisory_json(evidence_ids=[], correction="CLOUD_INTERNAL_ADVISORY_ONLY")]
    )
    cloud = CloudAdvisorProvider(
        model_id="nvidia/test", api_key="test-key", client=mock_cloud
    )
    local = FakeLLMProvider(
        scripted_responses=[
            FakeScriptedResponse(chunks=["LOCAL_FINAL_ANSWER: checkpointing saves graph state."])
        ]
    )
    controller = StudyController(
        config=cfg,
        storage=storage,
        local_provider=local,
        cloud_provider=cloud,
        privacy_guard=guard,
    )
    tts = FakeTTSService()
    player = AudioPlaybackQueue(play_fn=lambda _s, _sr, _d: None, stop_fn=lambda: None)
    voice = VoicePipeline(
        controller=controller,
        recorder=FakeAudioRecorder(),
        stt=FakeSTTService(),
        tts=tts,
        player=player,
        config=cfg,
    )

    try:
        states: list[TurnState] = []
        metrics = await controller.stream_user_turn(
            "Checkpointing requires a vector DB, right?",
            verify_with_cloud=True,
            cloud_approved=True,
            on_state=states.append,
        )
        assert TurnState.ADVISING in states
        assert metrics.cloud_used is True
        assert metrics.cloud_status == "ok"
        assert metrics.advisory_packet is not None
        assert metrics.assistant_text == "LOCAL_FINAL_ANSWER: checkpointing saves graph state."
        assert "CLOUD_INTERNAL_ADVISORY_ONLY" not in metrics.assistant_text

        # Verify local model unavailable NEVER silently substitutes cloud advisory output.
        local_down = FakeLLMProvider(
            scripted_responses=[FakeScriptedResponse(error=RuntimeError("LM Studio down"))]
        )
        mock_cloud2 = _MockCloudClient(
            [_valid_advisory_json(evidence_ids=[], correction="MUST_NOT_BE_SPOKEN")]
        )
        cloud2 = CloudAdvisorProvider(model_id="nvidia/test", api_key="k", client=mock_cloud2)
        controller2 = StudyController(
            config=cfg,
            storage=storage,
            local_provider=local_down,
            cloud_provider=cloud2,
            privacy_guard=guard,
        )
        m_down = await controller2.stream_user_turn(
            "Test local down", verify_with_cloud=True, cloud_approved=True
        )
        assert m_down.status == MessageStatus.ERROR
        assert "MUST_NOT_BE_SPOKEN" not in m_down.assistant_text
        assert all("MUST_NOT_BE_SPOKEN" not in c for c in tts.spoken_clauses)
    finally:
        voice.close()
        player.close()


async def test_local_mode_never_calls_cloud_and_skip_token_works(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, cloud_enabled=True, mode="local")
    storage = SQLiteStorage(cfg.db_path)
    storage.initialize()
    guard = PrivacyGuard(config=cfg, storage=storage)
    mock_cloud = _MockCloudClient([_valid_advisory_json(evidence_ids=[])])
    cloud = CloudAdvisorProvider(model_id="nvidia/test", api_key="k", client=mock_cloud)
    local = FakeLLMProvider()
    controller = StudyController(
        config=cfg,
        storage=storage,
        local_provider=local,
        cloud_provider=cloud,
        privacy_guard=guard,
    )

    m = await controller.stream_user_turn("Explain BM25", verify_with_cloud=True, cloud_approved=True)
    assert m.status == MessageStatus.COMPLETED
    assert m.cloud_used is False
    assert mock_cloud.calls == 0

    # Direct skip token prevents cloud request cleanly.
    skip = CancellationToken()
    skip.cancel("user_skipped_cloud")
    outbound = guard.build_outbound_context(user_text="Skip me")
    res_skip = await cloud.advise(outbound, skip_token=skip)
    assert res_skip.outcome == "cancelled"
    assert mock_cloud.calls == 0
