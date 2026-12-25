"""Markdown study-note export with safe filenames, atomic writes, and secret redaction.

Never writes outside the configured `generated_notes_dir`, rejects path traversal
and symlink escapes, refuses to overwrite without explicit confirmation, and keeps
generated notes separate from authoritative study materials unless explicitly promoted.
"""

from __future__ import annotations

import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import AppConfig
from storage.sqlite import SQLiteStorage

_INVALID_FILENAME_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_WHITESPACE_RE = re.compile(r"\s+")
_WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *{f"COM{i}" for i in range(1, 10)},
    *{f"LPT{i}" for i in range(1, 10)},
}


class NotePathError(ValueError):
    """Raised when a requested export or promotion path escapes its allowed root."""


class NoteExistsError(FileExistsError):
    """Raised when exporting a note whose destination already exists and overwrite=False."""


def sanitize_note_filename(name: str, *, default_stem: str = "study_note") -> str:
    """Return a safe Windows/POSIX `.md` filename with no directory components."""
    raw = (name or "").strip()
    if raw.lower().endswith(".md"):
        raw = raw[:-3]
    base = raw.replace("..", "_")
    base = _INVALID_FILENAME_CHARS_RE.sub("_", base)
    base = _WHITESPACE_RE.sub("_", base)
    base = re.sub(r"_+", "_", base)
    base = base.strip("._- ")
    if not base or base.upper() in _WINDOWS_RESERVED_NAMES:
        base = default_stem
    # Keep filenames bounded safely.
    base = base[:100].rstrip("._- ") or default_stem
    return f"{base}.md"


def _has_symlink_component(root: Path, candidate: Path) -> bool:
    """Return True if any path segment strictly inside *root* up to *candidate* is a symlink."""
    cur = root
    try:
        rel_parts = candidate.relative_to(root).parts
    except ValueError:
        return True
    for part in rel_parts:
        cur = cur / part
        if cur.is_symlink():
            return True
    return False


def resolve_safe_path(root_dir: Path, filename: str) -> Path:
    """Resolve *filename* strictly inside *root_dir*, rejecting traversal and symlinks."""
    raw = (filename or "").strip()
    if not raw:
        raise NotePathError("Filename must not be empty.")
    if ".." in Path(raw.replace("\\", "/")).parts:
        raise NotePathError(f"Path traversal is not allowed: {filename!r}")
    if Path(raw).is_absolute():
        raise NotePathError(f"Absolute paths are not allowed: {filename!r}")
    if "/" in raw or "\\" in raw:
        raise NotePathError(f"Subdirectory separators are not allowed in note filename: {filename!r}")

    safe_name = sanitize_note_filename(raw)
    root_resolved = root_dir.resolve()
    root_resolved.mkdir(parents=True, exist_ok=True)
    candidate = root_resolved / safe_name

    if candidate.is_symlink() or _has_symlink_component(root_resolved, candidate):
        raise NotePathError(f"Refusing to write through symlink: {candidate}")

    resolved = candidate.resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise NotePathError(f"Resolved path escapes allowed root {root_resolved}: {resolved}") from exc
    return resolved


def atomic_write_text(dest: Path, content: str) -> None:
    """Atomically write UTF-8 text to *dest* via a sibling temporary file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.parent / f".{dest.name}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def redact_secrets(text: str, secrets: list[str] | None) -> str:
    """Replace any known non-empty secret strings with `[REDACTED]`."""
    out = text
    for secret in secrets or []:
        cleaned = (secret or "").strip()
        if len(cleaned) >= 4 and cleaned in out:
            out = out.replace(cleaned, "[REDACTED]")
    return out


class NoteExportService:
    """Exports source-linked Markdown study notes and manages explicit promotion to topics."""

    def __init__(self, *, config: AppConfig, storage: SQLiteStorage) -> None:
        self.config = config
        self.storage = storage

    def render_session_markdown(
        self,
        session_id: int,
        *,
        title: str | None = None,
        topic_name: str | None = None,
        secrets_to_redact: list[str] | None = None,
    ) -> str:
        session = self.storage.get_session(session_id)
        if session is None:
            raise ValueError(f"Session {session_id} does not exist.")

        resolved_title = title or str(session["title"])
        resolved_topic = topic_name
        if resolved_topic is None and session.get("topic_id") is not None:
            topic = self.storage.get_topic(int(session["topic_id"]))
            if topic is not None:
                resolved_topic = str(topic["name"])

        date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        messages = self.storage.list_messages(session_id, include_incomplete=True)
        assessments = self.storage.list_assessments(session_id)
        misconceptions = self.storage.list_misconceptions(session_id=session_id)
        sources = self.storage.list_session_sources(session_id)

        lines: list[str] = [
            f"# {resolved_title}",
            "",
            f"- **Topic:** {resolved_topic or 'General'}",
            f"- **Date (UTC):** {date_str}",
            f"- **Mode:** {session.get('study_mode', 'discussion')}",
            f"- **Status:** Generated study note (not automatically indexed as authoritative evidence)",
            "",
            "## Concepts Discussed",
        ]

        user_msgs = [m for m in messages if m["role"] == "user" and m["status"] == "completed"]
        if user_msgs:
            for msg in user_msgs:
                snippet = " ".join(str(msg["content"]).strip().split())
                if len(snippet) > 180:
                    snippet = snippet[:177].rstrip() + "..."
                lines.append(f"- {snippet}")
        else:
            lines.append("- _(No completed user turns recorded.)_")

        lines.extend(["", "## Correct Understanding"])
        correct_items = [a for a in assessments if a["verdict"] == "correct"]
        if correct_items:
            for item in correct_items:
                tag = "[Verified]" if item.get("evidence_backed") else "[Unverified]"
                lines.append(f"- {tag} {item['claim']}")
        else:
            lines.append("- _(No explicitly verified correct claims logged yet.)_")

        lines.extend(["", "## Misconceptions & Corrections"])
        if misconceptions:
            for mc in misconceptions:
                ver_tag = "[Verified]" if mc.get("verified") else "[Unverified]"
                status_tag = str(mc.get("status", "open"))
                lines.append(
                    f"- {ver_tag} ({status_tag}) **Claim:** {mc['claim']} — **Correction:** {mc['correction']}"
                )
        else:
            lines.append("- _(No misconceptions logged in this session.)_")

        lines.extend(["", "## Concepts to Revise"])
        revise_items = [
            a
            for a in assessments
            if a["verdict"] in {"incorrect", "partially_correct", "incomplete", "insufficient_evidence"}
        ]
        if revise_items:
            for item in revise_items:
                corr = f" — {item['correction']}" if item.get("correction") else ""
                lines.append(f"- ({item['verdict']}) {item['claim']}{corr}")
        elif misconceptions:
            for mc in misconceptions:
                if mc.get("status") != "resolved":
                    lines.append(f"- {mc['claim']}")
        else:
            lines.append("- _(None flagged.)_")

        lines.extend(["", "## Follow-Up Questions"])
        follow_ups: list[str] = []
        for msg in messages:
            if msg["role"] == "assistant" and msg["status"] == "completed":
                content = str(msg["content"]).strip()
                if "?" in content:
                    for sent in re.split(r"(?<=[.!?])\s+", content):
                        if sent.strip().endswith("?"):
                            follow_ups.append(sent.strip())
        if follow_ups:
            for q in follow_ups[-5:]:
                lines.append(f"- {q}")
        else:
            lines.append("- _(No follow-up questions captured.)_")

        lines.extend(["", "## Sources"])
        if sources:
            for src in sources:
                loc = f" | {src['section_or_page']}" if src.get("section_or_page") else ""
                ver = f" | {src['version_or_date']}" if src.get("version_or_date") else ""
                lines.append(
                    f"- **[{src['citation_label']}]** {src['title']} — `{src['path_or_url']}`{loc}{ver}"
                )
        else:
            lines.append("- _(No retrieved local or web sources linked to this session.)_")

        lines.append("")
        markdown = "\n".join(lines)
        return redact_secrets(markdown, secrets_to_redact)

    def export_session_note(
        self,
        session_id: int,
        *,
        filename: str | None = None,
        overwrite: bool = False,
        secrets_to_redact: list[str] | None = None,
    ) -> tuple[int, Path]:
        session = self.storage.get_session(session_id)
        if session is None:
            raise ValueError(f"Session {session_id} does not exist.")

        date_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        default_name = f"{date_prefix}_{session['title']}"
        target_name = filename if filename is not None else default_name
        dest = resolve_safe_path(self.config.generated_notes_dir, target_name)

        if dest.exists() and not overwrite:
            raise NoteExistsError(
                f"Note file already exists: {dest}. Pass overwrite=True to replace it."
            )

        markdown = self.render_session_markdown(
            session_id,
            secrets_to_redact=secrets_to_redact,
        )
        atomic_write_text(dest, markdown)

        note_id = self.storage.add_note(
            topic_id=session.get("topic_id"),
            session_id=session_id,
            title=str(session["title"]),
            file_path=str(dest),
            content_markdown=markdown,
            promoted_to_sources=False,
        )
        return note_id, dest

    def promote_note_to_topic(
        self,
        note_id: int,
        topic_id: int,
        *,
        overwrite: bool = False,
    ) -> Path:
        """Explicitly promote a user-approved note into a topic folder with provenance."""
        note = self.storage.get_note(note_id)
        if note is None:
            raise ValueError(f"Note {note_id} does not exist.")
        topic = self.storage.get_topic(topic_id)
        if topic is None:
            raise ValueError(f"Topic {topic_id} does not exist.")

        topic_root = Path(str(topic["folder_path"]))
        dest_name = sanitize_note_filename(f"promoted_{note['title']}")
        dest = resolve_safe_path(topic_root, dest_name)

        if dest.exists() and not overwrite:
            raise NoteExistsError(f"Promoted note already exists in topic folder: {dest}")

        provenance_header = (
            "<!--\n"
            f"promoted_from_note_id: {note_id}\n"
            f"original_note_path: {note['file_path']}\n"
            f"promoted_at_utc: {datetime.now(timezone.utc).isoformat()}\n"
            "-->\n\n"
        )
        atomic_write_text(dest, provenance_header + str(note["content_markdown"]))
        self.storage.mark_note_promoted(note_id)
        return dest
