"""CPU embedding wrappers, ChromaDB persistent vector store, and Hybrid RRF Retriever.

Safety invariants:
- ChromaDB collections ALWAYS use `embedding_function=None` and receive explicit
  embeddings so Chroma never downloads its default model to `C:\\Users\\.cache`.
- FastEmbedCPU checks workspace `models/fastembed/` before loading so offline launches
  never silently hit the network.
- Topic scoping strictly filters BOTH dense and FTS5 retrieval unless `broaden_scope=True`.
"""

from __future__ import annotations

import hashlib
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from config import AppConfig
from core.schemas import EvidencePassage
from storage.sqlite import SQLiteStorage

_TOKEN_RE = re.compile(r"[A-Za-z0-9_+#]+")
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "do",
    "does",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "right",
    "so",
    "that",
    "the",
    "this",
    "to",
    "was",
    "what",
    "when",
    "where",
    "which",
    "why",
    "with",
}


def _estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4) if text else 0


def _meaningful_terms(text: str) -> set[str]:
    return {
        tok.lower()
        for tok in _TOKEN_RE.findall(text)
        if len(tok) >= 2 and tok.lower() not in _STOPWORDS
    }


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


@runtime_checkable
class EmbedderProtocol(Protocol):
    @property
    def model_name(self) -> str: ...

    def is_available(self) -> bool: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


class FastEmbedCPU:
    """Lazy CPU ONNX FastEmbed wrapper reading weights strictly from workspace `models/fastembed/`."""

    def __init__(
        self,
        *,
        model_name: str = "BAAI/bge-small-en-v1.5",
        cache_dir: Path | str,
        threads: int = 4,
        local_files_only: bool = True,
    ) -> None:
        self._model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.threads = threads
        self.local_files_only = local_files_only
        self._engine: Any | None = None

    @property
    def model_name(self) -> str:
        return self._model_name

    def has_local_weights(self) -> bool:
        if not self.cache_dir.exists():
            return False
        leaf = self._model_name.rsplit("/", 1)[-1].lower()
        for onnx_file in self.cache_dir.rglob("*.onnx"):
            if leaf in str(onnx_file).lower():
                return True
        return False

    def is_available(self) -> bool:
        try:
            import fastembed  # noqa: F401
        except ImportError:
            return False
        return self.has_local_weights() or not self.local_files_only

    def _ensure_engine(self) -> Any:
        if self._engine is not None:
            return self._engine
        if self.local_files_only and not self.has_local_weights():
            raise RuntimeError(
                f"FastEmbed model '{self._model_name}' not found in {self.cache_dir}. "
                "Download explicitly with: python scripts/download_voice_models.py --embed"
            )
        from fastembed import TextEmbedding

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._engine = TextEmbedding(
            model_name=self._model_name,
            cache_dir=str(self.cache_dir),
            threads=self.threads,
            providers=["CPUExecutionProvider"],
            local_files_only=self.local_files_only,
        )
        return self._engine

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        engine = self._ensure_engine()
        return [vec.tolist() if hasattr(vec, "tolist") else list(vec) for vec in engine.embed(texts)]

    def embed_query(self, query: str) -> list[float]:
        engine = self._ensure_engine()
        if hasattr(engine, "query_embed"):
            vec = next(iter(engine.query_embed([query])))
        else:
            vec = next(iter(engine.embed([query])))
        return vec.tolist() if hasattr(vec, "tolist") else list(vec)


class FakeHashEmbedder:
    """Deterministic unit-normalized hash embedder for zero-download offline tests & `--fake`."""

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim

    @property
    def model_name(self) -> str:
        return "fake-hash-embed-v1"

    def is_available(self) -> bool:
        return True

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = [t.lower() for t in _TOKEN_RE.findall(text)]
        features: list[str] = list(tokens)
        for tok in tokens:
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    features.append(f"3g:{tok[i:i+3]}")
        if not features:
            return vec
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            slot = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[slot] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._embed_one(query)


@runtime_checkable
class VectorStoreProtocol(Protocol):
    def upsert(
        self,
        *,
        ids: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, Any]],
        documents: list[str],
    ) -> None: ...

    def delete(self, ids: list[str]) -> None: ...

    def query(
        self,
        embedding: list[float],
        *,
        topic_id: int | None = None,
        top_k: int = 10,
    ) -> list[tuple[str, float]]: ...


class ChromaVectorStore:
    """Persistent ChromaDB vector store on local SSD (NEVER uses default C: embedder)."""

    def __init__(
        self,
        *,
        persist_dir: Path | str,
        collection_name: str = "study_chunks",
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self._client: Any | None = None
        self._collection: Any | None = None

    def _ensure_collection(self) -> Any:
        if self._collection is not None:
            return self._collection
        import chromadb

        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        # Crucial: embedding_function=None ensures Chroma never downloads a default ONNX model.
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=None,
            metadata={"hnsw:space": "cosine"},
        )
        return self._collection

    def upsert(
        self,
        *,
        ids: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, Any]],
        documents: list[str],
    ) -> None:
        if not ids:
            return
        col = self._ensure_collection()
        col.upsert(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=documents,
        )

    def delete(self, ids: list[str]) -> None:
        if not ids:
            return
        col = self._ensure_collection()
        col.delete(ids=ids)

    def delete_by_topic(self, topic_id: int) -> None:
        col = self._ensure_collection()
        col.delete(where={"topic_id": int(topic_id)})

    def count(self) -> int:
        col = self._ensure_collection()
        return int(col.count())

    def query(
        self,
        embedding: list[float],
        *,
        topic_id: int | None = None,
        top_k: int = 10,
    ) -> list[tuple[str, float]]:
        col = self._ensure_collection()
        total = int(col.count())
        if total == 0 or not embedding:
            return []
        kwargs: dict[str, Any] = {
            "query_embeddings": [embedding],
            "n_results": min(top_k, total),
            "include": ["distances"],
        }
        if topic_id is not None:
            kwargs["where"] = {"topic_id": int(topic_id)}
        result = col.query(**kwargs)
        ids = (result.get("ids") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        hits: list[tuple[str, float]] = []
        for chunk_uid, dist in zip(ids, distances):
            # Convert cosine distance (0 = identical) into similarity score (1 = identical).
            sim = 1.0 - float(dist)
            hits.append((str(chunk_uid), round(sim, 6)))
        return hits

    def close(self) -> None:
        # Release Python references cleanly (helpful on Windows for temp dir cleanup).
        self._collection = None
        self._client = None


class InMemoryVectorStore:
    """Lightweight cosine-similarity store for deterministic unit tests & `--fake` mode."""

    def __init__(self) -> None:
        self._rows: dict[str, tuple[list[float], dict[str, Any], str]] = {}

    def upsert(
        self,
        *,
        ids: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, Any]],
        documents: list[str],
    ) -> None:
        for uid, emb, meta, doc in zip(ids, embeddings, metadatas, documents):
            self._rows[uid] = (list(emb), dict(meta), doc)

    def delete(self, ids: list[str]) -> None:
        for uid in ids:
            self._rows.pop(uid, None)

    def delete_by_topic(self, topic_id: int) -> None:
        to_remove = [
            uid for uid, (_e, meta, _d) in self._rows.items() if int(meta.get("topic_id", -1)) == int(topic_id)
        ]
        for uid in to_remove:
            self._rows.pop(uid, None)

    def count(self) -> int:
        return len(self._rows)

    def query(
        self,
        embedding: list[float],
        *,
        topic_id: int | None = None,
        top_k: int = 10,
    ) -> list[tuple[str, float]]:
        scored: list[tuple[str, float]] = []
        for uid, (vec, meta, _doc) in self._rows.items():
            if topic_id is not None and int(meta.get("topic_id", -1)) != int(topic_id):
                continue
            scored.append((uid, _cosine_similarity(embedding, vec)))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]


def merge_contiguous_chunks(chunks: list[dict[str, Any]], *, max_overlap_words: int = 80) -> str:
    """Merge ordered contiguous chunks from the same document without duplicating overlap."""
    if not chunks:
        return ""
    ordered = sorted(chunks, key=lambda c: int(c["chunk_index"]))
    merged_words = str(ordered[0]["text"]).split()
    for next_chunk in ordered[1:]:
        next_words = str(next_chunk["text"]).split()
        if not next_words:
            continue
        limit = min(len(merged_words), len(next_words), max_overlap_words)
        overlap = 0
        for k in range(limit, 0, -1):
            if merged_words[-k:] == next_words[:k]:
                overlap = k
                break
        if overlap > 0:
            merged_words.extend(next_words[overlap:])
        else:
            merged_words.extend(next_words)
    return " ".join(merged_words).strip()


@dataclass(slots=True)
class RetrievalHit:
    chunk_uid: str
    document_id: int
    topic_id: int
    chunk_index: int
    rrf_score: float
    dense_rank: int | None = None
    fts_rank: int | None = None
    dense_score: float | None = None


@dataclass(slots=True)
class RetrievalTrace:
    query: str
    topic_id: int | None
    broadened: bool
    direct_inclusion: bool
    dense_candidates: int
    fts_candidates: int
    fused_candidates: int
    coverage_status: str  # "sufficient", "weak", "empty"
    suggested_action: str | None = None
    retrieval_ms: float = 0.0
    hits: list[RetrievalHit] = field(default_factory=list)


@dataclass(slots=True)
class RetrievalResult:
    passages: list[EvidencePassage]
    trace: RetrievalTrace


class HybridRetriever:
    """Topic-scoped dense (ChromaDB) + FTS5 BM25 retriever fused via RRF (k=60)."""

    def __init__(
        self,
        *,
        storage: SQLiteStorage,
        embedder: EmbedderProtocol | None,
        vector_store: VectorStoreProtocol | None,
        config: AppConfig,
        rrf_k: int = 60,
    ) -> None:
        self.storage = storage
        self.embedder = embedder
        self.vector_store = vector_store
        self.config = config
        self.rrf_k = rrf_k

    def retrieve(
        self,
        query: str,
        *,
        topic_id: int | None,
        broaden_scope: bool = False,
        top_k: int | None = None,
        evidence_token_budget: int = 2400,
        allow_direct_inclusion: bool = True,
        include_adjacent: bool = True,
    ) -> RetrievalResult:
        started = time.perf_counter()
        cleaned_query = query.strip()
        effective_topic = None if broaden_scope else topic_id
        limit_k = top_k or self.config.retrieval_top_k
        query_terms = _meaningful_terms(cleaned_query)

        if not cleaned_query:
            trace = RetrievalTrace(
                query=cleaned_query,
                topic_id=effective_topic,
                broadened=broaden_scope,
                direct_inclusion=False,
                dense_candidates=0,
                fts_candidates=0,
                fused_candidates=0,
                coverage_status="empty",
                suggested_action="Provide a specific technical question or claim.",
            )
            return RetrievalResult(passages=[], trace=trace)

        # 1. Small-topic direct inclusion when the entire topic fits within budget.
        if (
            allow_direct_inclusion
            and effective_topic is not None
        ):
            total_tokens = self.storage.get_topic_token_total(effective_topic)
            if 0 < total_tokens <= min(self.config.direct_context_max_tokens, evidence_token_budget):
                all_chunks = self.storage.list_topic_chunks(effective_topic, limit=100)
                if all_chunks:
                    passages = self._group_chunks_into_passages(all_chunks, token_budget=evidence_token_budget)
                    combined_text = " ".join(p.excerpt for p in passages).lower()
                    term_hits = sum(1 for t in query_terms if t in combined_text)
                    if not query_terms or term_hits > 0:
                        coverage = "sufficient"
                        suggestion = None
                    else:
                        coverage = "weak"
                        suggestion = (
                            "No direct term overlap with this topic's materials; "
                            "consider broadening topic scope or enabling web research."
                        )
                    ms = round((time.perf_counter() - started) * 1000.0, 2)
                    trace = RetrievalTrace(
                        query=cleaned_query,
                        topic_id=effective_topic,
                        broadened=broaden_scope,
                        direct_inclusion=True,
                        dense_candidates=0,
                        fts_candidates=0,
                        fused_candidates=len(all_chunks),
                        coverage_status=coverage,
                        suggested_action=suggestion,
                        retrieval_ms=ms,
                    )
                    return RetrievalResult(passages=passages, trace=trace)

        # 2. Dense top-10 (when embedder & vector store are available)
        dense_hits: list[tuple[str, float]] = []
        if (
            self.embedder is not None
            and self.vector_store is not None
            and self.embedder.is_available()
        ):
            try:
                q_vec = self.embedder.embed_query(cleaned_query)
                dense_hits = self.vector_store.query(q_vec, topic_id=effective_topic, top_k=10)
            except Exception:
                dense_hits = []

        # 3. SQLite FTS5 BM25 top-10
        fts_rows = self.storage.search_chunks_fts(cleaned_query, topic_id=effective_topic, limit=10)

        # 4. RRF fusion (k=60, 1-based ranks)
        scores: dict[str, float] = {}
        dense_rank_map: dict[str, int] = {}
        dense_score_map: dict[str, float] = {}
        fts_rank_map: dict[str, int] = {}

        for rank, (uid, sim) in enumerate(dense_hits, start=1):
            scores[uid] = scores.get(uid, 0.0) + 1.0 / (self.rrf_k + rank)
            dense_rank_map[uid] = rank
            dense_score_map[uid] = sim

        for rank, row in enumerate(fts_rows, start=1):
            uid = str(row["chunk_uid"])
            scores[uid] = scores.get(uid, 0.0) + 1.0 / (self.rrf_k + rank)
            fts_rank_map[uid] = rank

        if not scores:
            ms = round((time.perf_counter() - started) * 1000.0, 2)
            trace = RetrievalTrace(
                query=cleaned_query,
                topic_id=effective_topic,
                broadened=broaden_scope,
                direct_inclusion=False,
                dense_candidates=len(dense_hits),
                fts_candidates=len(fts_rows),
                fused_candidates=0,
                coverage_status="empty",
                suggested_action="No matching local passages found. Broaden topic scope or enable web research.",
                retrieval_ms=ms,
            )
            return RetrievalResult(passages=[], trace=trace)

        ranked_uids = sorted(scores.keys(), key=lambda u: scores[u], reverse=True)
        chunk_rows = {
            str(r["chunk_uid"]): r for r in self.storage.get_chunks_by_uids(ranked_uids)
        }

        hit_objects: list[RetrievalHit] = []
        selected_chunks: dict[str, dict[str, Any]] = {}
        used_tokens = 0
        for uid in ranked_uids:
            row = chunk_rows.get(uid)
            if row is None:
                continue
            hit_objects.append(
                RetrievalHit(
                    chunk_uid=uid,
                    document_id=int(row["document_id"]),
                    topic_id=int(row["topic_id"]),
                    chunk_index=int(row["chunk_index"]),
                    rrf_score=round(scores[uid], 6),
                    dense_rank=dense_rank_map.get(uid),
                    fts_rank=fts_rank_map.get(uid),
                    dense_score=dense_score_map.get(uid),
                )
            )
            if len(selected_chunks) >= limit_k:
                continue
            est = int(row.get("token_count") or _estimate_tokens(str(row["text"])))
            if selected_chunks and used_tokens + est > evidence_token_budget:
                continue
            selected_chunks[uid] = row
            used_tokens += est

        # 5. Optional contiguous adjacent-chunk expansion within budget
        if include_adjacent and selected_chunks and used_tokens < evidence_token_budget:
            for row in list(selected_chunks.values()):
                if used_tokens >= evidence_token_budget:
                    break
                adj_rows = self.storage.get_adjacent_chunks(
                    int(row["document_id"]), int(row["chunk_index"]), window=1
                )
                for adj in adj_rows:
                    adj_uid = str(adj["chunk_uid"])
                    if adj_uid in selected_chunks:
                        continue
                    adj_est = int(adj.get("token_count") or _estimate_tokens(str(adj["text"])))
                    if used_tokens + adj_est <= evidence_token_budget:
                        selected_chunks[adj_uid] = adj
                        used_tokens += adj_est

        passages = self._group_chunks_into_passages(
            list(selected_chunks.values()), token_budget=evidence_token_budget
        )

        # 6. Calibrated coverage check (do not trust raw cosine similarity alone).
        combined_text = " ".join(p.excerpt for p in passages).lower()
        term_hits = sum(1 for t in query_terms if t in combined_text)
        overlap_ratio = (term_hits / len(query_terms)) if query_terms else 1.0
        has_fts_match = len(fts_rows) > 0
        if not passages:
            coverage = "empty"
            suggestion = "No matching local passages found. Broaden topic scope or enable web research."
        elif has_fts_match or overlap_ratio >= 0.4:
            coverage = "sufficient"
            suggestion = None
        else:
            coverage = "weak"
            suggestion = (
                "Weak lexical/evidence coverage in active topic. "
                "Consider broadening topic scope or enabling web research."
            )

        ms = round((time.perf_counter() - started) * 1000.0, 2)
        trace = RetrievalTrace(
            query=cleaned_query,
            topic_id=effective_topic,
            broadened=broaden_scope,
            direct_inclusion=False,
            dense_candidates=len(dense_hits),
            fts_candidates=len(fts_rows),
            fused_candidates=len(ranked_uids),
            coverage_status=coverage,
            suggested_action=suggestion,
            retrieval_ms=ms,
            hits=hit_objects,
        )
        return RetrievalResult(passages=passages, trace=trace)

    def _group_chunks_into_passages(
        self,
        chunks: list[dict[str, Any]],
        *,
        token_budget: int,
    ) -> list[EvidencePassage]:
        if not chunks:
            return []
        # Group contiguous chunk runs per document so overlap merges cleanly.
        by_doc: dict[int, list[dict[str, Any]]] = {}
        for ch in chunks:
            by_doc.setdefault(int(ch["document_id"]), []).append(ch)

        runs: list[list[dict[str, Any]]] = []
        for doc_chunks in by_doc.values():
            ordered = sorted(doc_chunks, key=lambda c: int(c["chunk_index"]))
            current_run = [ordered[0]]
            for ch in ordered[1:]:
                if int(ch["chunk_index"]) == int(current_run[-1]["chunk_index"]) + 1:
                    current_run.append(ch)
                else:
                    runs.append(current_run)
                    current_run = [ch]
            runs.append(current_run)

        passages: list[EvidencePassage] = []
        used_tokens = 0
        for run in runs:
            merged_text = merge_contiguous_chunks(run)
            if not merged_text:
                continue
            est = _estimate_tokens(merged_text)
            if passages and used_tokens + est > token_budget:
                break
            first = run[0]
            pages = sorted({int(r["page_number"]) for r in run if r.get("page_number") is not None})
            heading = str(first.get("heading") or "").strip()
            section_parts: list[str] = []
            if heading:
                section_parts.append(heading)
            if pages:
                page_label = f"p. {pages[0]}" if len(pages) == 1 else f"pp. {pages[0]}-{pages[-1]}"
                if page_label not in heading:
                    section_parts.append(page_label)

            source_id = f"S{len(passages) + 1}"
            passages.append(
                EvidencePassage(
                    source_id=source_id,
                    title=str(first.get("document_title") or Path(str(first["file_path"])).stem),
                    path_or_url=str(first["file_path"]),
                    excerpt=merged_text,
                    section_or_page=" | ".join(section_parts) if section_parts else None,
                    version_or_date=str(first.get("document_updated_at") or "")[:10] or None,
                    topic_id=int(first["topic_id"]),
                    local_only=bool(first.get("topic_local_only", 0)),
                )
            )
            used_tokens += est
        return passages
