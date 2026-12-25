"""Tests for M3 document parsing (MD/code/PDF/scanned/corrupt), ChromaDB, Hybrid RRF, and Prepare Session."""

from __future__ import annotations

from pathlib import Path

import pymupdf

from config import AppConfig
from core.controller import StudyController
from core.schemas import MessageStatus, TurnState
from providers.fake import FakeLLMProvider, FakeScriptedResponse
from services.ingestion import IngestionService, chunk_sections, parse_file, ParsedSection
from services.prepare import PrepareSessionService
from services.retrieval import (
    ChromaVectorStore,
    FakeHashEmbedder,
    HybridRetriever,
    InMemoryVectorStore,
    merge_contiguous_chunks,
)
from storage.sqlite import SQLiteStorage


def _make_config(tmp_path: Path) -> AppConfig:
    cfg = AppConfig(
        _env_file=None,
        study_materials_dir=tmp_path / "study_materials",
        study_data_dir=tmp_path / "study_data",
        cache_dir=tmp_path / ".cache",
        models_dir=tmp_path / "models",
        direct_context_max_tokens=256,  # Keep low in tests so hybrid path is exercised.
    )
    cfg.ensure_data_dirs()
    return cfg


def _create_text_pdf(path: Path, pages: list[str]) -> None:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()


def _create_blank_scanned_pdf(path: Path) -> None:
    doc = pymupdf.open()
    doc.new_page()  # No extractable text -> simulates scanned image-only PDF.
    doc.save(str(path))
    doc.close()


def test_parse_markdown_pdf_scanned_and_corrupt(tmp_path: Path) -> None:
    md_path = tmp_path / "state.md"
    md_path.write_text("# State\nIntro.\n\n## Checkpointing\nUses thread_id snapshots.", encoding="utf-8")
    parsed_md = parse_file(md_path)
    assert parsed_md.status == "indexed"
    assert len(parsed_md.sections) == 2
    assert parsed_md.sections[1].heading == "State > Checkpointing"

    pdf_path = tmp_path / "normal.pdf"
    _create_text_pdf(
        pdf_path,
        [
            "Page one introduces hybrid retrieval combining BM25 keyword search and dense embeddings.",
            "Page two explains reciprocal rank fusion with constant k equals sixty.",
        ],
    )
    parsed_pdf = parse_file(pdf_path)
    assert parsed_pdf.status == "indexed"
    assert parsed_pdf.page_count == 2
    assert parsed_pdf.sections[0].page_number == 1
    assert parsed_pdf.sections[1].page_number == 2

    scanned_path = tmp_path / "scanned.pdf"
    _create_blank_scanned_pdf(scanned_path)
    parsed_scanned = parse_file(scanned_path)
    assert parsed_scanned.status == "scanned"
    assert parsed_scanned.sections == []

    broken_path = tmp_path / "broken.pdf"
    broken_path.write_bytes(b"%PDF-1.4\nnot really a valid pdf body")
    parsed_broken = parse_file(broken_path)
    assert parsed_broken.status == "unreadable"
    assert parsed_broken.sections == []


def test_chunk_sections_and_merge_contiguous_overlap() -> None:
    long_para = " ".join(f"word{i}" for i in range(600))
    sections = [ParsedSection(heading="Long Section", text=long_para, page_number=1)]
    chunks = chunk_sections(sections, target_tokens=200, overlap_tokens=40, max_tokens=260)
    assert len(chunks) >= 3
    merged = merge_contiguous_chunks(chunks)
    assert "word0" in merged
    assert "word599" in merged
    # Verify exact boundary word appears without duplication caused by overlap.
    assert merged.count("word200") == 1


def test_incremental_ingestion_edit_delete_and_chroma_restart(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    langgraph_dir = cfg.study_materials_dir / "langgraph"
    langgraph_dir.mkdir(parents=True)
    doc_path = langgraph_dir / "checkpointing.md"
    doc_path.write_text(
        "# Checkpointing\n\n" + ("Checkpointing persists graph execution state using a thread_id. " * 30),
        encoding="utf-8",
    )
    scanned_path = langgraph_dir / "scanned.pdf"
    _create_blank_scanned_pdf(scanned_path)

    storage = SQLiteStorage(cfg.db_path)
    storage.initialize()
    embedder = FakeHashEmbedder()
    vector_store = ChromaVectorStore(persist_dir=cfg.vector_index_dir)

    try:
        ingestion = IngestionService(
            config=cfg, storage=storage, embedder=embedder, vector_store=vector_store
        )
        topics = ingestion.sync_topic_folders()
        assert len(topics) == 1
        topic_id = int(topics[0]["id"])

        # Seed a cached prepared_topics entry to verify invalidation on change.
        storage.upsert_prepared_topic(
            topic_id=topic_id,
            source_fingerprint="old",
            overview_markdown="Old cached overview",
            model_id="test",
            prompt_version="v1",
        )

        r1 = ingestion.ingest_topic(topic_id)
        assert r1.indexed_files == 1
        assert r1.scanned_files == 1
        assert r1.total_chunks >= 1
        assert storage.get_prepared_topic(topic_id) is None  # Invalidated!
        initial_vec_count = vector_store.count()
        assert initial_vec_count == r1.total_chunks

        # Unchanged re-ingest skips existing document.
        r2 = ingestion.ingest_topic(topic_id)
        assert r2.indexed_files == 0
        assert r2.skipped_unchanged == 1

        # Edit document -> reindexes cleanly and updates Chroma/FTS5.
        doc_path.write_text(
            "# Checkpointing Revised\n\n"
            + ("SQLite checkpointers store snapshots without requiring Redis or a vector DB. " * 25),
            encoding="utf-8",
        )
        r3 = ingestion.ingest_topic(topic_id)
        assert r3.indexed_files == 1
        assert storage.search_chunks_fts("Redis", topic_id=topic_id)
        assert storage.search_chunks_fts("thread_id", topic_id=topic_id) == []

        # Restart simulation: fresh SQLiteStorage + fresh ChromaVectorStore on same paths.
        vector_store.close()
        storage2 = SQLiteStorage(cfg.db_path)
        vector_store2 = ChromaVectorStore(persist_dir=cfg.vector_index_dir)
        retriever2 = HybridRetriever(
            storage=storage2, embedder=embedder, vector_store=vector_store2, config=cfg
        )
        res = retriever2.retrieve("Does checkpointing require a vector DB?", topic_id=topic_id)
        assert res.trace.coverage_status == "sufficient"
        assert res.passages[0].source_id == "S1"
        assert "SQLite checkpointers" in res.passages[0].excerpt

        # Delete document -> removed from SQLite, FTS5, and ChromaDB.
        doc_path.unlink()
        ingestion2 = IngestionService(
            config=cfg, storage=storage2, embedder=embedder, vector_store=vector_store2
        )
        r4 = ingestion2.ingest_topic(topic_id)
        assert r4.deleted_files == 1
        assert storage2.search_chunks_fts("SQLite", topic_id=topic_id) == []
        assert vector_store2.count() == 0
        vector_store2.close()
    finally:
        vector_store.close()


def test_hybrid_retriever_isolates_topics_unless_broadened(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    rag_dir = cfg.study_materials_dir / "rag"
    lg_dir = cfg.study_materials_dir / "langgraph"
    rag_dir.mkdir(parents=True)
    lg_dir.mkdir(parents=True)

    (rag_dir / "bm25.md").write_text(
        "# BM25\n\n" + ("BM25 lexical ranking uses term frequency and inverse document frequency. " * 30),
        encoding="utf-8",
    )
    (lg_dir / "threads.md").write_text(
        "# Thread IDs\n\n" + ("A thread_id isolates persisted LangGraph checkpoint streams. " * 30),
        encoding="utf-8",
    )

    storage = SQLiteStorage(cfg.db_path)
    storage.initialize()
    embedder = FakeHashEmbedder()
    vector_store = InMemoryVectorStore()
    ingestion = IngestionService(config=cfg, storage=storage, embedder=embedder, vector_store=vector_store)
    ingestion.sync_topic_folders()
    topics = {t["name"]: int(t["id"]) for t in storage.list_topics()}
    ingestion.ingest_topic(topics["rag"])
    ingestion.ingest_topic(topics["langgraph"])

    retriever = HybridRetriever(storage=storage, embedder=embedder, vector_store=vector_store, config=cfg)

    # Scoped to 'rag' topic: must NOT return langgraph's thread_id doc.
    scoped = retriever.retrieve("thread_id LangGraph checkpoint", topic_id=topics["rag"])
    assert all("threads.md" not in p.path_or_url for p in scoped.passages)
    assert scoped.trace.coverage_status in {"weak", "empty"}

    # Broadened across topics: now finds langgraph's thread_id doc!
    broadened = retriever.retrieve(
        "thread_id LangGraph checkpoint",
        topic_id=topics["rag"],
        broaden_scope=True,
    )
    assert any("threads.md" in p.path_or_url for p in broadened.passages)
    assert broadened.trace.coverage_status == "sufficient"


async def test_prepare_session_caches_and_controller_persists_sources(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    topic_dir = cfg.study_materials_dir / "langgraph"
    topic_dir.mkdir(parents=True)
    doc = topic_dir / "checkpointing.md"
    doc.write_text(
        "# Checkpointing\n\n"
        "Checkpointing persists graph execution state keyed by thread_id. No vector DB required.\n",
        encoding="utf-8",
    )

    storage = SQLiteStorage(cfg.db_path)
    storage.initialize()
    embedder = FakeHashEmbedder()
    vector_store = InMemoryVectorStore()
    provider = FakeLLMProvider(
        scripted_responses=[
            FakeScriptedResponse(text="- Summary with [S1]\n- Practice: Why does thread_id matter?"),
            FakeScriptedResponse(chunks=["Partially correct [S1]: ", "no vector DB is required."]),
        ]
    )
    ingestion = IngestionService(config=cfg, storage=storage, embedder=embedder, vector_store=vector_store)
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

    topics = controller.sync_topics()
    topic_id = int(topics[0]["id"])
    controller.select_topic(topic_id)

    # First prepare builds overview via LLM; second prepare hits cache (0 extra LLM calls).
    prep1 = await controller.prepare_active_topic()
    assert prep1.from_cache is False
    assert "[S1]" in prep1.overview_markdown

    prep2 = await controller.prepare_active_topic()
    assert prep2.from_cache is True
    assert len(provider.recorded_requests) == 1

    # Grounded tutor turn retrieves [S1], transitions through RETRIEVING, and persists message_sources.
    states: list[TurnState] = []
    metrics = await controller.stream_user_turn(
        "Checkpointing stores everything in a vector DB, right?",
        on_state=states.append,
    )
    assert metrics.status == MessageStatus.COMPLETED
    assert TurnState.RETRIEVING in states
    assert metrics.retrieval_ms is not None
    assert len(metrics.evidence_passages) >= 1
    assert metrics.evidence_passages[0].source_id == "S1"

    msgs = controller.get_session_messages(metrics.session_id)
    assistant_id = int(msgs[-1]["id"])
    persisted_sources = controller.list_message_sources(assistant_id)
    assert len(persisted_sources) >= 1
    assert persisted_sources[0]["citation_label"] == "S1"
