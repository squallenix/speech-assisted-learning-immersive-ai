"""Study memory service: evidence-backed assessments, misconceptions, and non-destructive compaction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core.context import estimate_tokens
from core.schemas import ClaimVerdict
from storage.sqlite import SQLiteStorage


@dataclass(slots=True)
class CompactionResult:
    """Outcome of a non-destructive session context compaction check."""

    compacted: bool
    raw_message_count: int
    summarized_count: int
    retained_verbatim_count: int
    summary_text: str


class StudyMemoryService:
    """Persists assessments, misconceptions, and non-destructive session history summaries.

    A misconception or claim is marked ``verified=True`` ONLY when at least one
    of its cited ``evidence_ids`` exists in the supplied authoritative source set.
    Raw messages in SQLite are NEVER deleted during compaction.
    """

    def __init__(self, storage: SQLiteStorage) -> None:
        self.storage = storage

    def record_misconception(
        self,
        *,
        topic_id: int | None,
        session_id: int | None,
        source_message_id: int | None,
        claim: str,
        correction: str,
        evidence_ids: list[str] | None = None,
        allowed_evidence_ids: set[str] | None = None,
    ) -> int:
        cleaned_claim = claim.strip()
        cleaned_correction = correction.strip()
        if not cleaned_claim or not cleaned_correction:
            raise ValueError("Both claim and correction are required for a misconception.")

        allowed = set(allowed_evidence_ids or set())
        valid_ids = [eid for eid in (evidence_ids or []) if eid in allowed]
        verified = len(valid_ids) > 0

        return self.storage.add_misconception(
            topic_id=topic_id,
            session_id=session_id,
            source_message_id=source_message_id,
            claim=cleaned_claim,
            correction=cleaned_correction,
            evidence_ids=valid_ids,
            verified=verified,
            status="open",
        )

    def record_assessment(
        self,
        *,
        session_id: int,
        message_id: int,
        claim: str,
        verdict: ClaimVerdict | str,
        correction: str = "",
        evidence_ids: list[str] | None = None,
        allowed_evidence_ids: set[str] | None = None,
    ) -> int:
        verdict_val = verdict.value if isinstance(verdict, ClaimVerdict) else str(verdict)
        allowed = set(allowed_evidence_ids or set())
        valid_ids = [eid for eid in (evidence_ids or []) if eid in allowed]
        return self.storage.add_assessment(
            session_id=session_id,
            message_id=message_id,
            claim=claim.strip(),
            verdict=verdict_val,
            correction=correction.strip(),
            evidence_backed=bool(valid_ids),
        )

    def list_misconceptions(
        self,
        *,
        topic_id: int | None = None,
        session_id: int | None = None,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        return self.storage.list_misconceptions(
            topic_id=topic_id,
            session_id=session_id,
            status=status,
        )

    def resolve_misconception(self, misconception_id: int) -> None:
        self.storage.update_misconception(misconception_id, status="resolved")

    def update_misconception(
        self,
        misconception_id: int,
        *,
        claim: str | None = None,
        correction: str | None = None,
        status: str | None = None,
    ) -> None:
        self.storage.update_misconception(
            misconception_id,
            claim=claim,
            correction=correction,
            status=status,
        )

    def delete_misconception(self, misconception_id: int) -> None:
        self.storage.delete_misconception(misconception_id)

    def compact_session_if_needed(
        self,
        session_id: int,
        *,
        max_recent_messages: int = 6,
        trigger_tokens: int = 1400,
        max_summary_tokens: int = 450,
    ) -> CompactionResult:
        """Compact older completed messages into `sessions.history_summary` without deleting rows."""
        messages = self.storage.list_messages(session_id, include_incomplete=False)
        raw_count = len(messages)
        total_tokens = sum(estimate_tokens(str(m["content"])) + 8 for m in messages)

        if raw_count <= max_recent_messages or total_tokens <= trigger_tokens:
            session = self.storage.get_session(session_id)
            existing = str(session.get("history_summary") or "") if session else ""
            return CompactionResult(
                compacted=False,
                raw_message_count=raw_count,
                summarized_count=0,
                retained_verbatim_count=raw_count,
                summary_text=existing,
            )

        older = messages[:-max_recent_messages]
        lines: list[str] = []
        used_tokens = 0
        # Walk oldest-to-newest, preserving source citations and concise snippets within bound.
        for msg in older:
            role_label = "Learner" if msg["role"] == "user" else "Tutor"
            snippet = " ".join(str(msg["content"]).strip().split())
            if len(snippet) > 140:
                snippet = snippet[:137].rstrip() + "..."
            cite_suffix = ""
            if msg["role"] == "assistant":
                saved = self.storage.list_message_sources(int(msg["id"]))
                if saved:
                    labels = ", ".join(sorted({str(s["citation_label"]) for s in saved})[:4])
                    cite_suffix = f" [sources: {labels}]"
            bullet = f"- {role_label}: {snippet}{cite_suffix}"
            cost = estimate_tokens(bullet) + 2
            if used_tokens + cost > max_summary_tokens:
                # Keep newest compacted turns if overflowing summary cap.
                if lines:
                    removed = lines.pop(0)
                    used_tokens = max(0, used_tokens - (estimate_tokens(removed) + 2))
                if used_tokens + cost > max_summary_tokens:
                    continue
            lines.append(bullet)
            used_tokens += cost

        summary_text = "\n".join(lines).strip()
        self.storage.update_session_history_summary(session_id, summary_text)
        return CompactionResult(
            compacted=True,
            raw_message_count=raw_count,
            summarized_count=len(older),
            retained_verbatim_count=max_recent_messages,
            summary_text=summary_text,
        )

    def recover_older_context(
        self,
        session_id: int,
        query: str,
        *,
        recent_message_ids: set[int],
        limit: int = 2,
    ) -> str:
        """Retrieve matching older messages excluded from the recent verbatim prompt window."""
        hits = self.storage.search_session_messages(
            session_id,
            query,
            exclude_ids=recent_message_ids,
            limit=limit,
        )
        if not hits:
            return ""
        lines = ["Recovered earlier turn(s):"]
        for row in hits:
            role_label = "Learner" if row["role"] == "user" else "Tutor"
            snippet = " ".join(str(row["content"]).strip().split())[:220]
            lines.append(f"- {role_label}: {snippet}")
        return "\n".join(lines)
