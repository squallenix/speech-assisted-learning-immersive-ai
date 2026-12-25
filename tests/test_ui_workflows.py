"""End-to-end UI workflow tests: Prepare Session, misconceptions, notes, hybrid cloud, Save & Learn."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import httpx

from core.controller import StudyController
from providers.cloud import CloudAdvisorProvider
from providers.fake import FakeLLMProvider, FakeScriptedResponse
from services.ingestion import IngestionService
from services.memory import StudyMemoryService
from services.notes import NoteExportService
from services.prepare import PrepareSessionService
from services.privacy import PrivacyGuard
from services.retrieval import FakeHashEmbedder, HybridRetriever, InMemoryVectorStore
from services.web import WebResearchService, WebSearchResult
from storage.sqlite import SQLiteStorage
from tests.ui_test_helpers import ensure_qt_app, make_ui_config, pump_events_until
from ui.main_window import MainWindow


def test_main_window_prepare_session_and_sources_tab(tmp_path: Path) -> None:
    app = ensure_qt_app()
    cfg = make_ui_config(tmp_path)
    topic_dir = cfg.study_materials_dir / "langgraph"
    topic_dir.mkdir(parents=True)
    (topic_dir / "checkpointing.md").write_text(
        "# Checkpointing\n\nCheckpointing persists graph execution state using a thread_id.\n",
        encoding="utf-8",
    )

    storage = SQLiteStorage(cfg.db_path)
    storage.initialize()
    provider = FakeLLMProvider(
        scripted_responses=[
            FakeScriptedResponse(text="Overview citing [S1] on checkpointing."),
            FakeScriptedResponse(chunks=["Checkpointing saves state using thread_id [S1]."]),
        ]
    )
    embedder = FakeHashEmbedder()
    vector_store = InMemoryVectorStore()
    ingestion = IngestionService(config=cfg, storage=storage, embedder=embedder, vector_store=vector_store)
    ingestion.sync_topic_folders()
    retriever = HybridRetriever(storage=storage, embedder=embedder, vector_store=vector_store, config=cfg)
    prepare_service = PrepareSessionService(
        config=cfg, storage=storage, ingestion_service=ingestion, local_provider=provider
    )
    controller = StudyController(
        config=cfg,
        storage=storage,
        local_provider=provider,
        ingestion_service=ingestion,
        retriever=retriever,
        prepare_service=prepare_service,
    )
    window = MainWindow(controller, auto_check_health=False)

    try:
        assert window.topic_list.count() == 2
        window.topic_list.setCurrentRow(1)
        assert window.prepare_session_btn.isEnabled() is True

        window.prepare_selected_topic()
        assert pump_events_until(
            app,
            lambda: (not window._preparing_active)
            and ("Overview citing [S1]" in window.overview_view.toPlainText()),
        )

        window.input_edit.setText("What does checkpointing persist?")
        window.send_current_input()
        assert pump_events_until(
            app,
            lambda: (not window._streaming_active) and ("[S1]" in window.sources_view.toPlainText()),
        )
        assert "checkpointing.md" in window.sources_view.toPlainText()
    finally:
        window.close()
        app.processEvents()


def test_main_window_misconceptions_and_note_export(tmp_path: Path) -> None:
    app = ensure_qt_app()
    cfg = make_ui_config(tmp_path)
    storage = SQLiteStorage(cfg.db_path)
    storage.initialize()
    controller = StudyController(
        config=cfg,
        storage=storage,
        local_provider=FakeLLMProvider(),
        note_service=NoteExportService(config=cfg, storage=storage),
        memory_service=StudyMemoryService(storage=storage),
    )
    window = MainWindow(controller, auto_check_health=False)

    try:
        window._current_session_id = controller.create_session("Export Smoke Test")
        mc_id = controller.record_misconception(
            claim="Vector DB needed for checkpointing",
            correction="Checkpointing stores graph state without a vector DB.",
            evidence_ids=["S1"],
            allowed_evidence_ids={"S1"},
        )
        window._refresh_misconceptions_list()
        assert window.misconceptions_list.count() == 1
        assert "Verified" in window.misconceptions_list.item(0).text()

        window.misconceptions_list.setCurrentRow(0)
        window.resolve_selected_misconception()
        assert "resolved" in window.misconceptions_list.item(0).text()
        assert controller.list_misconceptions()[0]["id"] == mc_id

        window.export_current_session_note()
        exported_files = list(cfg.generated_notes_dir.glob("*.md"))
        assert len(exported_files) == 1
        assert "Vector DB needed for checkpointing" in exported_files[0].read_text(encoding="utf-8")
    finally:
        window.close()
        app.processEvents()


def test_main_window_hybrid_verify_shows_advisory_separately(tmp_path: Path) -> None:
    app = ensure_qt_app()
    cfg = make_ui_config(
        tmp_path,
        cloud_enabled=True,
        cloud_model_id="nvidia/test-advisor",
        default_mode="hybrid_manual",
    )
    storage = SQLiteStorage(cfg.db_path)
    storage.initialize()
    guard = PrivacyGuard(config=cfg, storage=storage)
    guard.acknowledge_consent()

    advisory_json = json.dumps(
        {
            "status": "ok",
            "claims": [
                {
                    "claim_id": "C1",
                    "claim": "Vector DB required",
                    "verdict": "incorrect",
                    "correction": "ADVISORY_ONLY_TEXT",
                    "evidence_ids": [],
                    "uncertainty": "none noted",
                }
            ],
            "missing_evidence": [],
            "recommended_follow_up": "Why thread_id?",
        }
    )

    class _MockClient:
        def __init__(self) -> None:
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        async def _create(self, **_kwargs):
            return SimpleNamespace(
                model="nvidia/test-advisor",
                choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=advisory_json))],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=10, total_tokens=20),
            )

    cloud = CloudAdvisorProvider(model_id="nvidia/test-advisor", api_key="k", client=_MockClient())
    local = FakeLLMProvider(scripted_responses=[FakeScriptedResponse(chunks=["LOCAL_SPOKEN_REPLY"])])
    controller = StudyController(
        config=cfg, storage=storage, local_provider=local, cloud_provider=cloud, privacy_guard=guard
    )
    window = MainWindow(controller, auto_check_health=False)

    try:
        window.input_edit.setText("Does checkpointing need a vector DB?")
        window.verify_with_cloud_input(cloud_approved=True)
        assert pump_events_until(
            app,
            lambda: (not window._streaming_active)
            and ("LOCAL_SPOKEN_REPLY" in window.transcript_view.toPlainText()),
        )
        assert "ADVISORY_ONLY_TEXT" not in window.transcript_view.toPlainText()
        assert "ADVISORY_ONLY_TEXT" in window.advisory_view.toPlainText()
        assert "Cloud: ok" in window.diagnostics_view.toPlainText()
    finally:
        window.close()
        app.processEvents()


def test_main_window_save_and_learn_web_sources_creates_topic_and_prepares(tmp_path: Path) -> None:
    app = ensure_qt_app()
    cfg = make_ui_config(tmp_path, allow_web_search=True)
    storage = SQLiteStorage(cfg.db_path)
    storage.initialize()

    def _search(_q: str, _n: int) -> list[WebSearchResult]:
        return [
            WebSearchResult(
                title="TTL AI Overview",
                url="https://arxiv.org/abs/2501.00001",
                snippet="Test-Time Learning overview.",
            )
        ]

    def _handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            text="<html><title>TTL AI Overview</title><body><p>TTL adapts parameters at test time.</p></body></html>",
        )

    client = httpx.Client(transport=httpx.MockTransport(_handler), follow_redirects=False)
    web = WebResearchService(
        config=cfg,
        storage=storage,
        http_client=client,
        search_fn=_search,
        dns_resolver=lambda _host: ["93.184.216.34"],
        max_pages=1,
    )
    embedder = FakeHashEmbedder()
    vector_store = InMemoryVectorStore()
    ingestion = IngestionService(config=cfg, storage=storage, embedder=embedder, vector_store=vector_store)
    retriever = HybridRetriever(storage=storage, embedder=embedder, vector_store=vector_store, config=cfg)
    provider = FakeLLMProvider(
        scripted_responses=[
            FakeScriptedResponse(chunks=["TTL adapts parameters at test time [S1]."]),
            FakeScriptedResponse(text="Prepared TTL overview citing [S1]."),
        ]
    )
    prepare_service = PrepareSessionService(
        config=cfg, storage=storage, ingestion_service=ingestion, local_provider=provider
    )
    controller = StudyController(
        config=cfg,
        storage=storage,
        local_provider=provider,
        ingestion_service=ingestion,
        retriever=retriever,
        prepare_service=prepare_service,
        web_service=web,
    )
    window = MainWindow(controller, auto_check_health=False)

    try:
        assert window.save_learn_sources_btn.isEnabled() is False
        window.input_edit.setText("Can you search online about TTL systems?")
        window.send_current_input()
        assert pump_events_until(
            app, lambda: (not window._streaming_active) and window.save_learn_sources_btn.isEnabled()
        )

        assert window.save_and_learn_web_sources(topic_name="ttl_systems") is True
        assert pump_events_until(
            app,
            lambda: (not window._preparing_active)
            and ("Prepared TTL overview" in window.overview_view.toPlainText())
            and any(
                "ttl_systems" in window.topic_list.item(i).text()
                and "(1d /" in window.topic_list.item(i).text()
                for i in range(window.topic_list.count())
            ),
        )
        assert len(list((cfg.study_materials_dir / "ttl_systems").glob("web_*.md"))) == 1
    finally:
        window.close()
        client.close()
        app.processEvents()
