"""Privacy boundary and outbound cloud-context preview builder.

Enforces Section 4 rules:
- Cloud off by default; first-use disclosure explains external processing.
- Per-topic `local_only` flag blocks ALL outbound claims and excerpts.
- Never sends raw microphone audio, whole folders, full conversation histories, or secrets.
- Derived summaries or passages tagged `local_only` are strictly dropped.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from config import AppConfig
from core.schemas import EvidencePassage
from services.notes import redact_secrets
from storage.sqlite import SQLiteStorage

FIRST_USE_CLOUD_DISCLOSURE = (
    "Cloud advisory sends ONLY your selected claims/transcript text and the permitted "
    "numbered source excerpts shown in the preview to your configured external provider "
    "(e.g., NVIDIA Build/NIM). Data may be processed or logged under that provider's terms. "
    "Raw microphone audio, whole folders, full conversation histories, local-only topics, "
    "and API keys are NEVER sent automatically."
)

MAX_OUTBOUND_USER_CHARS = 2_000
MAX_OUTBOUND_PASSAGES = 6
MAX_OUTBOUND_EXCERPT_CHARS = 1_200


@dataclass(slots=True)
class OutboundCloudContext:
    """Exact sanitized payload approved for a single optional cloud advisory call."""

    user_claims: str
    permitted_passages: list[EvidencePassage] = field(default_factory=list)
    blocked_passage_count: int = 0
    topic_name: str | None = None
    topic_local_only: bool = False
    allowed_source_ids: set[str] = field(default_factory=set)
    preview_text: str = ""
    blocked_reason: str | None = None


class PrivacyGuard:
    """Owns cloud consent state, local-only filtering, redaction, and outbound previews."""

    def __init__(self, *, config: AppConfig, storage: SQLiteStorage) -> None:
        self.config = config
        self.storage = storage
        self._approved_session_topics: set[int | None] = set()

    @property
    def cloud_consent_acknowledged(self) -> bool:
        return bool(self.storage.get_setting("privacy.cloud_consent", False))

    def acknowledge_consent(self) -> None:
        self.storage.set_setting("privacy.cloud_consent", True)

    def revoke_consent(self) -> None:
        self.storage.set_setting("privacy.cloud_consent", False)
        self._approved_session_topics.clear()

    def approve_topic_for_session(self, topic_id: int | None) -> None:
        self._approved_session_topics.add(topic_id)

    def is_topic_approved_for_session(self, topic_id: int | None) -> bool:
        return self.cloud_consent_acknowledged and topic_id in self._approved_session_topics

    def _collect_secrets(self, extra_secrets: list[str] | None = None) -> list[str]:
        secrets: list[str] = list(extra_secrets or [])
        if self.config.local_api_key:
            secrets.append(self.config.local_api_key.get_secret_value())
        if self.config.cloud_api_key:
            secrets.append(self.config.cloud_api_key.get_secret_value())
        return secrets

    def build_outbound_context(
        self,
        *,
        user_text: str,
        evidence_passages: list[EvidencePassage] | None = None,
        topic_id: int | None = None,
        secrets_to_redact: list[str] | None = None,
    ) -> OutboundCloudContext:
        topic_name: str | None = None
        topic_local_only = False
        if topic_id is not None:
            topic = self.storage.get_topic(topic_id)
            if topic is not None:
                topic_name = str(topic["name"])
                topic_local_only = bool(topic.get("local_only", 0))

        if topic_local_only:
            reason = (
                f"Active topic '{topic_name or topic_id}' is marked local-only; "
                "no claims or excerpts may be sent to cloud providers."
            )
            return OutboundCloudContext(
                user_claims="",
                permitted_passages=[],
                blocked_passage_count=len(evidence_passages or []),
                topic_name=topic_name,
                topic_local_only=True,
                allowed_source_ids=set(),
                preview_text=f"BLOCKED: {reason}",
                blocked_reason=reason,
            )

        secrets = self._collect_secrets(secrets_to_redact)
        clean_user = redact_secrets(user_text.strip(), secrets)[:MAX_OUTBOUND_USER_CHARS]

        permitted: list[EvidencePassage] = []
        blocked_count = 0
        for passage in evidence_passages or []:
            if passage.local_only:
                blocked_count += 1
                continue
            if passage.topic_id is not None:
                p_topic = self.storage.get_topic(passage.topic_id)
                if p_topic is not None and bool(p_topic.get("local_only", 0)):
                    blocked_count += 1
                    continue
            if len(permitted) >= MAX_OUTBOUND_PASSAGES:
                break
            clean_excerpt = redact_secrets(passage.excerpt.strip(), secrets)[:MAX_OUTBOUND_EXCERPT_CHARS]
            permitted.append(
                EvidencePassage(
                    source_id=passage.source_id,
                    title=redact_secrets(passage.title, secrets),
                    path_or_url=passage.path_or_url,
                    excerpt=clean_excerpt,
                    section_or_page=passage.section_or_page,
                    version_or_date=passage.version_or_date,
                    topic_id=passage.topic_id,
                    local_only=False,
                )
            )

        allowed_ids = {p.source_id for p in permitted}
        preview_lines = [
            f"Topic: {topic_name or 'General'}",
            f"Provider endpoint: {self.config.cloud_base_url}",
            f"Model ID: {self.config.cloud_model_id or '(unconfigured)'}",
            "",
            "User claims to send:",
            clean_user or "(empty)",
            "",
            f"Permitted evidence passages ({len(permitted)}, blocked local-only: {blocked_count}):",
        ]
        if permitted:
            for p in permitted:
                snippet = p.excerpt[:220].replace("\n", " ")
                suffix = "..." if len(p.excerpt) > 220 else ""
                preview_lines.append(f"- [{p.source_id}] {p.title}: {snippet}{suffix}")
        else:
            preview_lines.append("- (none)")

        return OutboundCloudContext(
            user_claims=clean_user,
            permitted_passages=permitted,
            blocked_passage_count=blocked_count,
            topic_name=topic_name,
            topic_local_only=False,
            allowed_source_ids=allowed_ids,
            preview_text="\n".join(preview_lines),
            blocked_reason=None,
        )
