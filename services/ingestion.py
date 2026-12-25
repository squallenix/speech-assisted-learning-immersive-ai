"""Document parsing, heading/paragraph chunking, and incremental topic ingestion.

Supported formats:
- Markdown (.md, .markdown)
- Plain text (.txt) and common source-code files
- PDF (.pdf via PyMuPDF) with encrypted and scanned/image-only detection

Generated AI notes under `study_data/generated_notes/` are never auto-indexed.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config import AppConfig
from core.events import CancellationToken
from storage.sqlite import SQLiteStorage

PARSER_VERSION = "m3-v1"

MARKDOWN_EXTENSIONS = {".md", ".markdown"}
TEXT_EXTENSIONS = {".txt", ".rst"}
CODE_EXTENSIONS = {
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".sql",
    ".rs",
    ".go",
    ".cpp",
    ".c",
    ".h",
    ".java",
}
PDF_EXTENSIONS = {".pdf"}
SUPPORTED_EXTENSIONS = MARKDOWN_EXTENSIONS | TEXT_EXTENSIONS | CODE_EXTENSIONS | PDF_EXTENSIONS

_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n+")


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    # Conservative max of char/4 and word*1.3 so embedding chunks stay safely under 512 tokens.
    char_est = (len(text) + 3) // 4
    word_est = int(round(len(text.split()) * 1.3))
    return max(1, char_est, word_est)


def compute_sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(slots=True)
class ParsedSection:
    heading: str
    text: str
    page_number: int | None = None


@dataclass(slots=True)
class ParsedDocument:
    title: str
    file_path: str
    content_hash: str
    page_count: int | None
    status: str  # "indexed", "unreadable", "scanned"
    error_message: str | None = None
    sections: list[ParsedSection] = field(default_factory=list)


def _parse_markdown(text: str, default_title: str) -> list[ParsedSection]:
    sections: list[ParsedSection] = []
    heading_stack: list[tuple[int, str]] = []
    buf: list[str] = []

    def _current_heading() -> str:
        if not heading_stack:
            return default_title
        return " > ".join(title for _, title in heading_stack)

    def _flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            sections.append(ParsedSection(heading=_current_heading(), text=body, page_number=None))
        buf.clear()

    in_code_fence = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code_fence = not in_code_fence
            buf.append(line)
            continue
        if not in_code_fence:
            match = _MD_HEADING_RE.match(line)
            if match:
                _flush()
                level = len(match.group(1))
                title = match.group(2).strip()
                heading_stack = [(lvl, h) for lvl, h in heading_stack if lvl < level]
                heading_stack.append((level, title))
                continue
        buf.append(line)
    _flush()
    return sections


def _parse_pdf(file_path: Path, raw_bytes: bytes, content_hash: str) -> ParsedDocument:
    title = file_path.stem.replace("_", " ").replace("-", " ").strip() or file_path.name
    try:
        import pymupdf
    except ImportError:
        return ParsedDocument(
            title=title,
            file_path=str(file_path),
            content_hash=content_hash,
            page_count=None,
            status="unreadable",
            error_message="PyMuPDF is not installed.",
        )

    doc = None
    try:
        doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
        if getattr(doc, "is_encrypted", False) or getattr(doc, "needs_pass", False):
            return ParsedDocument(
                title=title,
                file_path=str(file_path),
                content_hash=content_hash,
                page_count=len(doc),
                status="unreadable",
                error_message="PDF is encrypted or password-protected.",
            )

        page_count = len(doc)
        sections: list[ParsedSection] = []
        total_chars = 0
        for idx in range(page_count):
            page = doc.load_page(idx)
            page_text = (page.get_text("text") or "").strip()
            non_ws = len("".join(page_text.split()))
            total_chars += non_ws
            if page_text:
                sections.append(
                    ParsedSection(
                        heading=f"{title} (p. {idx + 1})",
                        text=page_text,
                        page_number=idx + 1,
                    )
                )

        if page_count > 0 and total_chars < 25:
            return ParsedDocument(
                title=title,
                file_path=str(file_path),
                content_hash=content_hash,
                page_count=page_count,
                status="scanned",
                error_message=(
                    "PDF appears to be scanned or image-only (no extractable text); "
                    "OCR is optional later."
                ),
                sections=[],
            )

        return ParsedDocument(
            title=title,
            file_path=str(file_path),
            content_hash=content_hash,
            page_count=page_count,
            status="indexed",
            sections=sections,
        )
    except Exception as exc:
        return ParsedDocument(
            title=title,
            file_path=str(file_path),
            content_hash=content_hash,
            page_count=None,
            status="unreadable",
            error_message=f"Failed to parse PDF: {exc}",
        )
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass


def parse_file(file_path: Path) -> ParsedDocument:
    """Parse a single supported study document without raising on corrupt/scanned files."""
    resolved = file_path.resolve()
    title = resolved.stem.replace("_", " ").replace("-", " ").strip() or resolved.name
    try:
        raw_bytes = resolved.read_bytes()
    except OSError as exc:
        return ParsedDocument(
            title=title,
            file_path=str(resolved),
            content_hash="",
            page_count=None,
            status="unreadable",
            error_message=f"Could not read file: {exc}",
        )

    content_hash = compute_sha256_bytes(raw_bytes)
    suffix = resolved.suffix.lower()

    if suffix in PDF_EXTENSIONS:
        return _parse_pdf(resolved, raw_bytes, content_hash)

    try:
        text = raw_bytes.decode("utf-8", errors="replace")
    except Exception as exc:
        return ParsedDocument(
            title=title,
            file_path=str(resolved),
            content_hash=content_hash,
            page_count=None,
            status="unreadable",
            error_message=f"Failed to decode text: {exc}",
        )

    if not text.strip():
        return ParsedDocument(
            title=title,
            file_path=str(resolved),
            content_hash=content_hash,
            page_count=None,
            status="unreadable",
            error_message="File is empty.",
        )

    if suffix in MARKDOWN_EXTENSIONS:
        sections = _parse_markdown(text, title)
    else:
        sections = [ParsedSection(heading=title, text=text.strip(), page_number=None)]

    return ParsedDocument(
        title=title,
        file_path=str(resolved),
        content_hash=content_hash,
        page_count=None,
        status="indexed",
        sections=sections,
    )


def _split_long_text_by_words(text: str, max_tokens: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    # Conservative word chunk cap (~0.7 words per token).
    max_words = max(20, int(max_tokens * 0.72))
    out: list[str] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + max_words)
        out.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start = end
    return out


def chunk_sections(
    sections: list[ParsedSection],
    *,
    target_tokens: int = 380,
    overlap_tokens: int = 50,
    max_tokens: int = 480,
) -> list[dict[str, Any]]:
    """Split parsed sections into bounded heading-aware chunks with word overlap."""
    chunks: list[dict[str, Any]] = []
    overlap_words_cap = max(0, int(overlap_tokens * 0.75))
    next_index = 0

    for section in sections:
        paragraphs = [p.strip() for p in _PARAGRAPH_SPLIT_RE.split(section.text.strip()) if p.strip()]
        units: list[str] = []
        for para in paragraphs:
            if _estimate_tokens(para) > max_tokens:
                units.extend(_split_long_text_by_words(para, max_tokens))
            else:
                units.append(para)

        if not units:
            continue

        current_parts: list[str] = []
        current_tokens = 0
        previous_chunk_text = ""

        def _emit(parts: list[str]) -> str:
            nonlocal next_index
            body = "\n\n".join(parts).strip()
            if not body:
                return ""
            chunks.append(
                {
                    "chunk_index": next_index,
                    "heading": section.heading,
                    "page_number": section.page_number,
                    "text": body,
                    "token_count": _estimate_tokens(body),
                }
            )
            next_index += 1
            return body

        for unit in units:
            unit_tokens = _estimate_tokens(unit)
            if current_parts and current_tokens + unit_tokens > target_tokens:
                previous_chunk_text = _emit(current_parts)
                current_parts = []
                current_tokens = 0
                if overlap_words_cap > 0 and previous_chunk_text:
                    prev_words = previous_chunk_text.split()
                    tail_words = prev_words[-overlap_words_cap:]
                    overlap_text = " ".join(tail_words)
                    if overlap_text and _estimate_tokens(overlap_text) + unit_tokens <= max_tokens:
                        current_parts.append(overlap_text)
                        current_tokens += _estimate_tokens(overlap_text)

            current_parts.append(unit)
            current_tokens += unit_tokens

        if current_parts:
            _emit(current_parts)

    return chunks


@dataclass(slots=True)
class IngestionReport:
    topic_id: int
    topic_name: str
    indexed_files: int = 0
    skipped_unchanged: int = 0
    deleted_files: int = 0
    unreadable_files: int = 0
    scanned_files: int = 0
    total_chunks: int = 0
    cancelled: bool = False
    errors: list[str] = field(default_factory=list)


class IngestionService:
    """Scans topic folders and incrementally syncs SQLite FTS5 + dense vector index."""

    def __init__(
        self,
        *,
        config: AppConfig,
        storage: SQLiteStorage,
        embedder: Any | None = None,
        vector_store: Any | None = None,
    ) -> None:
        self.config = config
        self.storage = storage
        self.embedder = embedder
        self.vector_store = vector_store

    def sync_topic_folders(self) -> list[dict[str, Any]]:
        """Ensure every immediate subdirectory of `study_materials_dir` has a topic row."""
        root = self.config.study_materials_dir.resolve()
        root.mkdir(parents=True, exist_ok=True)
        for child in sorted(root.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            self.storage.upsert_topic(name=child.name, folder_path=str(child.resolve()))
        return self.storage.list_topics()

    def _discover_files(self, topic_root: Path) -> list[Path]:
        if not topic_root.is_dir():
            return []
        resolved_root = topic_root.resolve()
        found: list[Path] = []
        for path in sorted(resolved_root.rglob("*")):
            if not path.is_file():
                continue
            # Skip hidden files/folders and reject symlinks escaping the topic root.
            if any(part.startswith(".") for part in path.relative_to(resolved_root).parts):
                continue
            try:
                resolved_file = path.resolve()
                resolved_file.relative_to(resolved_root)
            except (OSError, ValueError):
                continue
            if resolved_file.suffix.lower() in SUPPORTED_EXTENSIONS:
                found.append(resolved_file)
        return found

    def ingest_topic(
        self,
        topic_id: int,
        *,
        cancel_token: CancellationToken | None = None,
        on_progress: Callable[[int, int, str], None] | None = None,
    ) -> IngestionReport:
        topic = self.storage.get_topic(topic_id)
        if topic is None:
            raise ValueError(f"Topic {topic_id} does not exist.")

        topic_name = str(topic["name"])
        topic_root = Path(str(topic["folder_path"]))
        report = IngestionReport(topic_id=topic_id, topic_name=topic_name)

        embed_available = bool(self.embedder is not None and self.embedder.is_available())
        active_embed_model = str(self.embedder.model_name) if embed_available else ""

        disk_files = self._discover_files(topic_root)
        disk_paths = {str(p) for p in disk_files}
        existing_docs = {str(d["file_path"]): d for d in self.storage.list_documents(topic_id)}

        topic_changed = False

        # 1. Remove deleted files cleanly from SQLite (cascading FTS5) and vector store.
        for doc_path, doc_row in existing_docs.items():
            if doc_path not in disk_paths:
                old_uids = self.storage.delete_document(int(doc_row["id"]))
                if self.vector_store is not None and old_uids:
                    self.vector_store.delete(old_uids)
                report.deleted_files += 1
                topic_changed = True

        total = len(disk_files)
        for idx, file_path in enumerate(disk_files, start=1):
            if cancel_token is not None and cancel_token.is_cancelled:
                report.cancelled = True
                break

            if on_progress is not None:
                on_progress(idx, total, file_path.name)

            file_key = str(file_path)
            existing = existing_docs.get(file_key)

            try:
                quick_hash = compute_sha256_bytes(file_path.read_bytes())
            except OSError as exc:
                report.unreadable_files += 1
                report.errors.append(f"{file_path.name}: {exc}")
                continue

            if (
                existing is not None
                and existing["content_hash"] == quick_hash
                and existing["parser_version"] == PARSER_VERSION
                and existing["embedding_model"] == active_embed_model
                and existing["status"] == "indexed"
            ):
                report.skipped_unchanged += 1
                continue

            parsed = parse_file(file_path)
            next_gen = int(existing["generation_id"]) + 1 if existing is not None else 1

            doc_id = self.storage.upsert_document(
                topic_id=topic_id,
                title=parsed.title,
                file_path=file_key,
                content_hash=parsed.content_hash,
                parser_version=PARSER_VERSION,
                embedding_model=active_embed_model if parsed.status == "indexed" else "",
                page_count=parsed.page_count,
                status=parsed.status,
                error_message=parsed.error_message,
                generation_id=next_gen,
            )

            if parsed.status == "scanned":
                old_uids = self.storage.replace_document_chunks(
                    document_id=doc_id, topic_id=topic_id, generation_id=next_gen, chunks=[]
                )
                if self.vector_store is not None and old_uids:
                    self.vector_store.delete(old_uids)
                report.scanned_files += 1
                report.errors.append(f"{file_path.name}: {parsed.error_message}")
                topic_changed = True
                continue

            if parsed.status != "indexed":
                old_uids = self.storage.replace_document_chunks(
                    document_id=doc_id, topic_id=topic_id, generation_id=next_gen, chunks=[]
                )
                if self.vector_store is not None and old_uids:
                    self.vector_store.delete(old_uids)
                report.unreadable_files += 1
                report.errors.append(f"{file_path.name}: {parsed.error_message}")
                topic_changed = True
                continue

            raw_chunks = chunk_sections(
                parsed.sections,
                target_tokens=self.config.chunk_target_tokens,
                overlap_tokens=self.config.chunk_overlap_tokens,
            )
            doc_hash_prefix = hashlib.sha256(file_key.encode("utf-8")).hexdigest()[:12]
            for ch in raw_chunks:
                ch["chunk_uid"] = f"t{topic_id}_d{doc_id}_{doc_hash_prefix}_g{next_gen}_c{ch['chunk_index']}"

            old_uids = self.storage.replace_document_chunks(
                document_id=doc_id,
                topic_id=topic_id,
                generation_id=next_gen,
                chunks=raw_chunks,
            )
            if self.vector_store is not None and old_uids:
                self.vector_store.delete(old_uids)

            if embed_available and self.vector_store is not None and raw_chunks:
                texts_for_embed = [
                    f"{ch['heading']}\n{ch['text']}" if ch["heading"] else ch["text"]
                    for ch in raw_chunks
                ]
                try:
                    embeddings = self.embedder.embed_documents(texts_for_embed)
                    self.vector_store.upsert(
                        ids=[ch["chunk_uid"] for ch in raw_chunks],
                        embeddings=embeddings,
                        metadatas=[
                            {
                                "topic_id": topic_id,
                                "document_id": doc_id,
                                "chunk_index": int(ch["chunk_index"]),
                                "heading": str(ch["heading"]),
                                "page_number": int(ch["page_number"]) if ch["page_number"] is not None else -1,
                            }
                            for ch in raw_chunks
                        ],
                        documents=[ch["text"] for ch in raw_chunks],
                    )
                except Exception as exc:
                    report.errors.append(f"{file_path.name} (dense embed failed; FTS5 active): {exc}")

            report.indexed_files += 1
            report.total_chunks += len(raw_chunks)
            topic_changed = True

        if topic_changed:
            self.storage.invalidate_prepared_topic(topic_id)

        return report
