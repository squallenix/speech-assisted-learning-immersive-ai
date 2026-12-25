"""Deterministic study controller managing sessions, settings, topics, and turn delegation."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config import (
    BRAVE_API_KEY_ACCOUNT,
    CLOUD_API_KEY_ACCOUNT,
    TAVILY_API_KEY_ACCOUNT,
    AppConfig,
    SecretStore,
)
from core.context import ContextBuilder
from core.events import CancellationToken, LLMEvent, TurnStateMachine
from core.routing import HybridRouter
from core.schemas import (
    ChatMessage,
    CloudAdvisoryPacket,
    EvidencePassage,
    InferenceMode,
    LLMUsage,
    MessageRole,
    MessageStatus,
    ProviderHealth,
    ProviderKind,
    StudyMode,
    TurnState,
)
from core.turn_runner import execute_user_turn
from core.web_query import _build_web_search_query, _user_requested_web_search
from providers.base import LLMProvider
from storage.sqlite import SQLiteStorage

__all__ = [
    "StudyController",
    "TurnMetrics",
    "_build_web_search_query",
    "_user_requested_web_search",
]


@dataclass(slots=True)
class TurnMetrics:
    """Measured telemetry for a completed, cancelled, or failed study turn."""

    session_id: int
    turn_id: str
    provider_kind: ProviderKind
    model_id: str
    status: MessageStatus
    assistant_text: str = ""
    reasoning_chars: int = 0
    ttft_ms: float | None = None
    total_latency_ms: float = 0.0
    tokens_per_second: float | None = None
    usage: LLMUsage | None = None
    error: str | None = None
    stt_ms: float | None = None
    first_audio_ms: float | None = None
    tts_backend: str | None = None
    retrieval_ms: float | None = None
    retrieval_coverage: str | None = None
    evidence_passages: list[EvidencePassage] = field(default_factory=list)
    web_search_query: str | None = None
    web_search_count: int = 0
    web_search_error: str | None = None
    cloud_used: bool = False
    cloud_ms: float | None = None
    cloud_status: str | None = None
    cloud_fallback_reason: str | None = None
    advisory_packet: CloudAdvisoryPacket | None = None


class StudyController:
    """Coordinates local-first tutoring, retrieval, cloud advising, and persistence."""

    def __init__(
        self,
        *,
        config: AppConfig,
        storage: SQLiteStorage,
        local_provider: LLMProvider,
        study_mode: StudyMode = StudyMode.DISCUSSION,
        ingestion_service: Any | None = None,
        retriever: Any | None = None,
        prepare_service: Any | None = None,
        context_builder: ContextBuilder | None = None,
        web_service: Any | None = None,
        note_service: Any | None = None,
        memory_service: Any | None = None,
        cloud_provider: Any | None = None,
        privacy_guard: Any | None = None,
        router: HybridRouter | None = None,
        vocabulary_service: Any | None = None,
    ) -> None:
        self.config = config
        self.storage = storage
        self.local_provider = local_provider
        self.study_mode = study_mode
        self.inference_mode = InferenceMode(config.default_mode)
        self.ingestion_service = ingestion_service
        self.retriever = retriever
        self.prepare_service = prepare_service
        self.context_builder = context_builder or ContextBuilder(
            max_context_tokens=config.local_context_tokens,
            max_output_tokens=config.local_max_output_tokens or 512,
        )
        self.web_service = web_service
        self.note_service = note_service
        self.memory_service = memory_service
        self.cloud_provider = cloud_provider
        self.privacy_guard = privacy_guard
        self.router = router or HybridRouter()
        self.vocabulary_service = vocabulary_service
        self.broaden_topic_scope = False
        self.state_machine = TurnStateMachine()

        self._active_session_id: int | None = None
        self._active_topic_id: int | None = None
        self._active_cancel_token: CancellationToken | None = None
        self._active_skip_cloud_token: CancellationToken | None = None
        self._selected_model_id: str = config.local_model_id.strip()
        self.exam_awaiting_attempt: bool = False
        self.exam_last_question: str | None = None
        self.last_web_sources: list[Any] = []

        self.storage.initialize()

    # --- Settings & Cloud ---

    def set_inference_mode(self, mode: InferenceMode) -> None:
        if mode != InferenceMode.LOCAL and not self.config.cloud_enabled:
            raise ValueError("Enable cloud advisor in Settings before switching to a hybrid mode.")
        self.inference_mode = mode
        self.config.default_mode = mode.value  # type: ignore[assignment]
        self.storage.set_setting("inference.mode", mode.value)

    def update_cloud_settings(
        self,
        *,
        enabled: bool,
        base_url: str,
        model_id: str,
        timeout_seconds: float,
        api_key: str | None = None,
        secret_store: SecretStore | None = None,
    ) -> None:
        self.config.cloud_enabled = bool(enabled)
        self.config.cloud_base_url = base_url.strip().rstrip("/")
        self.config.cloud_model_id = model_id.strip()
        self.config.cloud_request_timeout_seconds = float(timeout_seconds)

        self.storage.set_setting("cloud.enabled", self.config.cloud_enabled)
        self.storage.set_setting("cloud.base_url", self.config.cloud_base_url)
        self.storage.set_setting("cloud.model_id", self.config.cloud_model_id)
        self.storage.set_setting("cloud.timeout_seconds", self.config.cloud_request_timeout_seconds)

        cleaned_key = (api_key or "").strip()
        if cleaned_key:
            store = secret_store or SecretStore()
            if not store.set_secret(CLOUD_API_KEY_ACCOUNT, cleaned_key):
                from pydantic import SecretStr

                self.config.cloud_api_key = SecretStr(cleaned_key)

        if self.cloud_provider is not None and hasattr(self.cloud_provider, "reconfigure"):
            resolved_key = cleaned_key or self.config.resolve_cloud_api_key(secret_store or SecretStore())
            self.cloud_provider.reconfigure(
                base_url=self.config.cloud_base_url,
                api_key=resolved_key,
                model_id=self.config.cloud_model_id,
                timeout_seconds=self.config.cloud_request_timeout_seconds,
            )

        if not self.config.cloud_enabled and self.inference_mode != InferenceMode.LOCAL:
            self.inference_mode = InferenceMode.LOCAL
            self.config.default_mode = "local"

    async def check_cloud_health(self) -> ProviderHealth:
        if self.cloud_provider is None:
            return ProviderHealth(
                ok=False,
                provider=ProviderKind.CLOUD,
                base_url=self.config.cloud_base_url,
                error="Cloud advisor is not configured.",
            )
        return await self.cloud_provider.health()

    def skip_active_cloud_advisory(self) -> bool:
        token = self._active_skip_cloud_token
        if token is not None and not token.is_cancelled:
            token.cancel("user_skipped_cloud")
            return True
        return False

    def preview_cloud_outbound(
        self,
        user_text: str,
        evidence_passages: list[EvidencePassage] | None = None,
    ) -> Any:
        if self.privacy_guard is None:
            raise RuntimeError("PrivacyGuard is not configured.")
        return self.privacy_guard.build_outbound_context(
            user_text=user_text,
            evidence_passages=evidence_passages,
            topic_id=self._active_topic_id,
        )

    def set_allow_web_search(self, enabled: bool) -> None:
        self.config.allow_web_search = bool(enabled)
        self.storage.set_setting("privacy.allow_web_search", bool(enabled))

    def update_search_settings(
        self,
        *,
        academic_enabled: bool,
        searxng_base_url: str = "",
        tavily_api_key: str | None = None,
        brave_api_key: str | None = None,
        secret_store: SecretStore | None = None,
    ) -> None:
        self.config.search_academic_enabled = bool(academic_enabled)
        self.config.searxng_base_url = searxng_base_url.strip().rstrip("/")
        self.storage.set_setting("search.academic_enabled", self.config.search_academic_enabled)
        self.storage.set_setting("search.searxng_base_url", self.config.searxng_base_url)

        store = secret_store or SecretStore()
        for account, raw_key, attr in (
            (TAVILY_API_KEY_ACCOUNT, tavily_api_key, "tavily_api_key"),
            (BRAVE_API_KEY_ACCOUNT, brave_api_key, "brave_api_key"),
        ):
            cleaned_key = (raw_key or "").strip()
            if cleaned_key:
                if not store.set_secret(account, cleaned_key):
                    from pydantic import SecretStr

                    setattr(self.config, attr, SecretStr(cleaned_key))

    def reset_exam_state(self) -> None:
        self.exam_awaiting_attempt = False
        self.exam_last_question = None

    def _is_active_topic_local_only(self) -> bool:
        if self._active_topic_id is None:
            return False
        topic = self.storage.get_topic(self._active_topic_id)
        return bool(topic and topic.get("local_only", 0))

    # --- Web Research, Topics & Notes ---

    async def research_web(self, query: str) -> tuple[list[Any], list[str]]:
        if self.web_service is None:
            raise RuntimeError("WebResearchService is not configured.")
        sources, errors = await asyncio.to_thread(
            self.web_service.search_and_fetch,
            query,
            topic_id=self._active_topic_id,
            allow_web_search=self.config.allow_web_search,
        )
        self.last_web_sources = list(sources)
        return sources, errors

    async def fetch_manual_url(self, url: str) -> Any:
        if self.web_service is None:
            raise RuntimeError("WebResearchService is not configured.")
        src = await asyncio.to_thread(
            self.web_service.fetch_url,
            url,
            topic_id=self._active_topic_id,
            allow_web_search=self.config.allow_web_search,
        )
        self.last_web_sources = [src, *self.last_web_sources[:3]]
        return src

    def save_web_source_to_topic(self, web_source: Any, topic_id: int, *, overwrite: bool = False) -> Any:
        if self.web_service is None:
            raise RuntimeError("WebResearchService is not configured.")
        return self.web_service.save_web_source_to_topic(web_source, topic_id, overwrite=overwrite)

    def create_study_topic(self, name: str) -> dict[str, Any]:
        """Safely create (or select) a topic folder under `study_materials/`."""
        raw = (name or "").strip()
        if not raw or "/" in raw or "\\" in raw or raw in {".", ".."} or ".." in raw:
            raise ValueError(f"Invalid topic name: {name!r}")
        safe_name = re.sub(r"[^A-Za-z0-9._ -]", "_", raw)
        safe_name = re.sub(r"\s+", "_", safe_name).strip("._ ")
        if not safe_name:
            raise ValueError(f"Topic name produced an empty folder name: {name!r}")

        materials_root = self.config.study_materials_dir.resolve()
        materials_root.mkdir(parents=True, exist_ok=True)
        folder = (materials_root / safe_name).resolve()
        if folder.parent != materials_root:
            raise ValueError(f"Topic path escapes study_materials/: {name!r}")
        folder.mkdir(parents=True, exist_ok=True)

        for existing in self.storage.list_topics():
            if str(existing["name"]).lower() == safe_name.lower() or Path(str(existing["folder_path"])).resolve() == folder:
                tid = int(existing["id"])
                self.select_topic(tid)
                return existing

        tid = self.storage.create_topic(name=safe_name, folder_path=str(folder))
        self.select_topic(tid)
        created = self.storage.get_topic(tid)
        assert created is not None
        return created

    def save_all_latest_web_sources_to_topic(self, topic_id: int, *, overwrite: bool = True) -> list[Path]:
        if self.web_service is None:
            raise RuntimeError("WebResearchService is not configured.")
        saved: list[Path] = []
        seen: set[Path] = set()
        for src in self.last_web_sources:
            dest = Path(self.web_service.save_web_source_to_topic(src, topic_id, overwrite=overwrite))
            resolved = dest.resolve()
            if resolved not in seen:
                seen.add(resolved)
                saved.append(dest)
        return saved

    def export_session_markdown(
        self,
        session_id: int,
        *,
        filename: str | None = None,
        overwrite: bool = False,
    ) -> tuple[int, Any]:
        if self.note_service is None:
            raise RuntimeError("NoteExportService is not configured.")
        secrets: list[str] = []
        if self.config.local_api_key:
            secrets.append(self.config.local_api_key.get_secret_value())
        if self.config.cloud_api_key:
            secrets.append(self.config.cloud_api_key.get_secret_value())
        return self.note_service.export_session_note(
            session_id, filename=filename, overwrite=overwrite, secrets_to_redact=secrets
        )

    def record_misconception(
        self,
        *,
        claim: str,
        correction: str,
        evidence_ids: list[str] | None = None,
        allowed_evidence_ids: set[str] | None = None,
        source_message_id: int | None = None,
    ) -> int:
        if self.memory_service is not None:
            return self.memory_service.record_misconception(
                topic_id=self._active_topic_id,
                session_id=self._active_session_id,
                source_message_id=source_message_id,
                claim=claim,
                correction=correction,
                evidence_ids=evidence_ids,
                allowed_evidence_ids=allowed_evidence_ids,
            )
        allowed = set(allowed_evidence_ids or set())
        valid_ids = [eid for eid in (evidence_ids or []) if eid in allowed]
        return self.storage.add_misconception(
            topic_id=self._active_topic_id,
            session_id=self._active_session_id,
            source_message_id=source_message_id,
            claim=claim.strip(),
            correction=correction.strip(),
            evidence_ids=valid_ids,
            verified=bool(valid_ids),
        )

    def list_misconceptions(self, *, topic_id: int | None = None, status: str | None = None) -> list[dict[str, Any]]:
        if self.memory_service is not None:
            return self.memory_service.list_misconceptions(topic_id=topic_id, status=status)
        return self.storage.list_misconceptions(topic_id=topic_id, status=status)

    def resolve_misconception(self, misconception_id: int) -> None:
        if self.memory_service is not None:
            self.memory_service.resolve_misconception(misconception_id)
        else:
            self.storage.update_misconception(misconception_id, status="resolved")

    def delete_misconception(self, misconception_id: int) -> None:
        if self.memory_service is not None:
            self.memory_service.delete_misconception(misconception_id)
        else:
            self.storage.delete_misconception(misconception_id)

    @property
    def active_topic_id(self) -> int | None:
        return self._active_topic_id

    def sync_topics(self) -> list[dict[str, Any]]:
        if self.ingestion_service is not None:
            return self.ingestion_service.sync_topic_folders()
        return self.storage.list_topics()

    def list_topics(self) -> list[dict[str, Any]]:
        return self.storage.list_topics()

    def select_topic(self, topic_id: int | None) -> dict[str, Any] | None:
        if topic_id is None:
            self._active_topic_id = None
            return None
        topic = self.storage.get_topic(topic_id)
        if topic is None:
            raise ValueError(f"Topic {topic_id} does not exist.")
        self._active_topic_id = topic_id
        return topic

    def set_topic_local_only(self, topic_id: int, local_only: bool) -> None:
        self.storage.set_topic_local_only(topic_id, local_only)

    def get_prepared_topic(self, topic_id: int) -> dict[str, Any] | None:
        return self.storage.get_prepared_topic(topic_id)

    def list_message_sources(self, message_id: int) -> list[dict[str, Any]]:
        return self.storage.list_message_sources(message_id)

    async def prepare_active_topic(
        self,
        *,
        topic_id: int | None = None,
        generate_overview: bool = True,
        force_refresh: bool = False,
        cancel_token: CancellationToken | None = None,
        on_progress: Callable[[int, int, str], None] | None = None,
    ) -> Any:
        target_id = topic_id if topic_id is not None else self._active_topic_id
        if target_id is None:
            raise ValueError("No active topic selected to prepare.")
        if self.prepare_service is None:
            raise RuntimeError("PrepareSessionService is not configured.")
        return await self.prepare_service.prepare_topic(
            target_id,
            generate_overview=generate_overview,
            force_refresh=force_refresh,
            cancel_token=cancel_token,
            on_progress=on_progress,
        )

    # --- Sessions & Local Provider ---

    @property
    def active_session_id(self) -> int | None:
        return self._active_session_id

    @property
    def active_turn_id(self) -> str | None:
        return self._active_cancel_token.turn_id if self._active_cancel_token else None

    @property
    def provider_kind(self) -> ProviderKind:
        return getattr(self.local_provider, "provider_kind", ProviderKind.LOCAL)

    @property
    def selected_model_id(self) -> str:
        return self._selected_model_id

    def set_study_mode(self, mode: StudyMode, *, persist: bool = True) -> None:
        self.study_mode = mode
        if mode != StudyMode.EXAM:
            self.reset_exam_state()
        if persist:
            self.storage.set_setting("ui.study_mode", mode.value)

    def set_local_model(self, model_id: str, *, persist: bool = True) -> None:
        cleaned = model_id.strip()
        self._selected_model_id = cleaned
        self.config.local_model_id = cleaned
        if hasattr(self.local_provider, "model_id"):
            self.local_provider.model_id = cleaned
        if persist and cleaned:
            self.storage.set_setting("local.model_id", cleaned)

    def update_local_settings(
        self,
        *,
        base_url: str,
        model_id: str,
        context_tokens: int,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        reasoning_effort: str | None = None,
        reasoning_effort_specified: bool = False,
    ) -> None:
        cleaned_url = base_url.strip().rstrip("/")
        self.config.local_base_url = cleaned_url
        self.config.local_context_tokens = context_tokens
        if temperature is not None:
            self.config.local_temperature = temperature
            self.storage.set_setting("local.temperature", float(temperature))
        if max_output_tokens is not None:
            self.config.local_max_output_tokens = max_output_tokens
            self.storage.set_setting("local.max_output_tokens", int(max_output_tokens))
        if reasoning_effort_specified:
            cleaned_effort = (reasoning_effort or "").strip() or None
            self.config.local_reasoning_effort = cleaned_effort
            self.storage.set_setting("local.reasoning_effort", cleaned_effort or "")
        if hasattr(self.local_provider, "reconfigure"):
            self.local_provider.reconfigure(base_url=cleaned_url, model_id=model_id.strip())
        self.set_local_model(model_id, persist=True)
        self.storage.set_setting("local.base_url", cleaned_url)
        self.storage.set_setting("local.context_tokens", context_tokens)

    async def check_local_health(self) -> ProviderHealth:
        return await self.local_provider.health()

    def list_sessions(self) -> list[dict[str, Any]]:
        return self.storage.list_sessions()

    def create_session(self, title: str = "New Study Session") -> int:
        session_id = self.storage.create_session(title=title)
        self._active_session_id = session_id
        return session_id

    def select_session(self, session_id: int) -> list[dict[str, Any]]:
        self._active_session_id = session_id
        return self.storage.list_messages(session_id, include_incomplete=True)

    def delete_session(self, session_id: int) -> None:
        self.storage.delete_session(session_id)
        if self._active_session_id == session_id:
            self._active_session_id = None

    def get_session_messages(self, session_id: int) -> list[dict[str, Any]]:
        return self.storage.list_messages(session_id, include_incomplete=True)

    def cancel_active_turn(self, reason: str = "user_cancelled") -> bool:
        token = self._active_cancel_token
        if token is not None and not token.is_cancelled:
            token.cancel(reason)
            return True
        return False

    def _build_bounded_messages(
        self,
        session_id: int,
        current_user_text: str,
        *,
        evidence_passages: list[EvidencePassage] | None = None,
        coverage_status: str | None = None,
        topic_overview: str = "",
        advisory_text: str = "",
    ) -> list[ChatMessage]:
        prior_rows = self.storage.list_messages(session_id, include_incomplete=False)
        recent_rows = prior_rows[-8:]
        recent_ids = {int(r["id"]) for r in recent_rows}
        history_msgs = [
            ChatMessage(role=MessageRole(row["role"]), content=str(row["content"]))
            for row in recent_rows
            if MessageRole(row["role"]) != MessageRole.SYSTEM
        ]
        session = self.storage.get_session(session_id)
        summary_parts: list[str] = []
        if self.memory_service is not None and hasattr(self.memory_service, "recover_older_context"):
            recovered = self.memory_service.recover_older_context(
                session_id, current_user_text, recent_message_ids=recent_ids, limit=2
            )
            if recovered:
                summary_parts.append(recovered)
        if session and str(session.get("history_summary") or "").strip():
            summary_parts.append(str(session["history_summary"]).strip())

        built = self.context_builder.build(
            study_mode=self.study_mode,
            user_input=current_user_text,
            history_messages=history_msgs,
            history_summary="\n\n".join(summary_parts),
            topic_overview=topic_overview,
            evidence_passages=evidence_passages,
            coverage_status=coverage_status,
            advisory_text=advisory_text,
            max_context_tokens=self.config.local_context_tokens,
            max_output_tokens=self.config.local_max_output_tokens or 512,
        )
        return built.messages

    async def stream_user_turn(
        self,
        user_text: str,
        *,
        session_id: int | None = None,
        cancel_token: CancellationToken | None = None,
        verify_with_cloud: bool = False,
        cloud_approved: bool | None = None,
        on_event: Callable[[LLMEvent], None] | None = None,
        on_state: Callable[[TurnState], None] | None = None,
    ) -> TurnMetrics:
        """Delegate execution of one local streaming study turn to `core.turn_runner`."""
        return await execute_user_turn(
            self,
            user_text,
            session_id=session_id,
            cancel_token=cancel_token,
            verify_with_cloud=verify_with_cloud,
            cloud_approved=cloud_approved,
            on_event=on_event,
            on_state=on_state,
        )
