"""Turn execution pipeline extracted from StudyController for readability."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from core.events import CancellationToken, LLMEvent, LLMEventType
from core.prompts import EXAM_ASK_DIRECTIVE, EXAM_EVALUATE_DIRECTIVE, TUTOR_PROMPT_VERSION
from core.schemas import (
    CloudAdvisoryPacket,
    EvidencePassage,
    LLMRequest,
    LLMUsage,
    MessageRole,
    MessageStatus,
    ProviderKind,
    StudyMode,
    TurnState,
)
from core.web_query import build_web_search_query, user_requested_web_search


@dataclass(slots=True)
class _EvidenceBundle:
    passages: list[EvidencePassage] = field(default_factory=list)
    retrieval_ms: float | None = None
    coverage: str | None = None
    topic_overview: str = ""
    web_search_ran: bool = False
    web_search_query: str | None = None
    web_search_count: int = 0
    web_search_error: str | None = None


@dataclass(slots=True)
class _CloudOutcome:
    used: bool = False
    latency_ms: float | None = None
    status: str | None = "not_used"
    fallback_reason: str | None = None
    packet: CloudAdvisoryPacket | None = None
    advisory_text: str = ""


def _estimate_tokens(text: str) -> int:
    return max(0, (len(text) + 3) // 4)


def _derive_session_title(user_text: str) -> str:
    cleaned = " ".join(user_text.strip().split())
    if not cleaned:
        return "New Study Session"
    if len(cleaned) <= 44:
        return cleaned
    return cleaned[:41].rstrip() + "..."


def _ensure_active_session(controller: Any, cleaned_input: str, session_id: int | None) -> int:
    if session_id is not None:
        controller._active_session_id = session_id
    if controller._active_session_id is None:
        controller._active_session_id = controller.create_session(title=_derive_session_title(cleaned_input))
    else:
        existing = controller.storage.get_session(controller._active_session_id)
        if existing is None:
            controller._active_session_id = controller.create_session(title=_derive_session_title(cleaned_input))
        elif existing["title"] == "New Study Session":
            controller.storage.update_session_title(
                controller._active_session_id, _derive_session_title(cleaned_input)
            )
    return int(controller._active_session_id)


async def _gather_evidence(
    controller: Any,
    cleaned_input: str,
    active_topic: int | None,
    set_state: Callable[[TurnState], None],
) -> _EvidenceBundle:
    bundle = _EvidenceBundle()
    if active_topic is not None:
        prepared = controller.storage.get_prepared_topic(active_topic)
        if prepared is not None:
            bundle.topic_overview = str(prepared.get("overview_markdown") or "")

    if controller.retriever is not None and (active_topic is not None or controller.broaden_topic_scope):
        set_state(TurnState.RETRIEVING)
        try:
            res = await asyncio.to_thread(
                controller.retriever.retrieve,
                cleaned_input,
                topic_id=active_topic,
                broaden_scope=controller.broaden_topic_scope,
                top_k=controller.config.retrieval_top_k,
            )
            bundle.passages = list(res.passages)
            bundle.retrieval_ms = res.trace.retrieval_ms
            bundle.coverage = res.trace.coverage_status
        except Exception:
            bundle.passages = []
            bundle.coverage = "empty"

    can_use_web = (
        controller.web_service is not None
        and controller.config.allow_web_search
        and not controller._is_active_topic_local_only()
    )
    if not can_use_web:
        return bundle

    explicit_web_req = user_requested_web_search(cleaned_input)
    weak_research = (
        controller.study_mode == StudyMode.RESEARCH and bundle.coverage in {None, "empty", "weak"}
    )
    if explicit_web_req or weak_research:
        bundle.web_search_ran = True
        if controller.state_machine.state != TurnState.RETRIEVING:
            set_state(TurnState.RETRIEVING)
        query = build_web_search_query(cleaned_input)
        bundle.web_search_query = query
        try:
            fetched_web, web_errs = await asyncio.to_thread(
                controller.web_service.search_and_fetch,
                query,
                topic_id=active_topic,
                allow_web_search=True,
            )
            if fetched_web:
                controller.last_web_sources = list(fetched_web)
                bundle.web_search_count = len(fetched_web)
                bundle.passages.extend(
                    controller.web_service.to_evidence_passages(
                        fetched_web, start_index=len(bundle.passages) + 1, topic_id=active_topic
                    )
                )
                bundle.coverage = "sufficient"
            else:
                if web_errs:
                    bundle.web_search_error = "; ".join(web_errs[:2])
                if not bundle.passages:
                    bundle.coverage = "empty"
        except Exception as exc:
            bundle.web_search_error = str(exc)
            if not bundle.passages:
                bundle.coverage = "empty"
    elif controller.last_web_sources and bundle.coverage in {None, "empty", "weak"}:
        bundle.passages.extend(
            controller.web_service.to_evidence_passages(
                controller.last_web_sources[:4],
                start_index=len(bundle.passages) + 1,
                topic_id=active_topic,
            )
        )
        bundle.coverage = "sufficient"

    return bundle


async def _consult_cloud_advisor(
    controller: Any,
    *,
    cleaned_input: str,
    active_session: int,
    active_topic: int | None,
    evidence: _EvidenceBundle,
    verify_with_cloud: bool,
    cloud_approved: bool | None,
    token: CancellationToken,
    set_state: Callable[[TurnState], None],
) -> _CloudOutcome:
    outcome = _CloudOutcome()
    decision = controller.router.decide(
        mode=controller.inference_mode,
        cloud_enabled=controller.config.cloud_enabled,
        cloud_available=controller.cloud_provider is not None,
        topic_local_only=controller._is_active_topic_local_only(),
        verify_with_cloud=verify_with_cloud,
        user_text=cleaned_input,
        study_mode=controller.study_mode,
        evidence_count=len(evidence.passages),
        coverage_status=evidence.coverage,
    )
    if decision.reason == "topic_local_only":
        outcome.status = "blocked_privacy"
        outcome.fallback_reason = "Active topic is marked local-only."
        return outcome
    if not (decision.use_cloud and controller.cloud_provider is not None and controller.privacy_guard is not None):
        return outcome

    approved = (
        cloud_approved
        if cloud_approved is not None
        else controller.privacy_guard.is_topic_approved_for_session(active_topic)
    )
    if not approved:
        outcome.status = "blocked_privacy"
        outcome.fallback_reason = "Cloud consent or outbound preview approval required."
        return outcome

    outbound = controller.privacy_guard.build_outbound_context(
        user_text=cleaned_input,
        evidence_passages=evidence.passages,
        topic_id=active_topic,
    )
    if outbound.blocked_reason:
        outcome.status = "blocked_privacy"
        outcome.fallback_reason = outbound.blocked_reason
        return outcome

    set_state(TurnState.ADVISING)
    skip_token = CancellationToken(turn_id=token.turn_id)
    controller._active_skip_cloud_token = skip_token
    try:
        adv_res = await controller.cloud_provider.advise(outbound, cancel_token=token, skip_token=skip_token)
        outcome.latency_ms = adv_res.latency_ms
        outcome.used = True
        usage_outcome = (
            "ok"
            if adv_res.outcome == "ok"
            else (
                adv_res.outcome
                if adv_res.outcome in {"timeout", "rate_limited", "auth_error", "cancelled", "fallback"}
                else "error"
            )
        )
        controller.storage.record_provider_usage(
            session_id=active_session,
            turn_id=token.turn_id,
            provider_kind=ProviderKind.CLOUD.value,
            model_id=adv_res.model_id,
            latency_ms=adv_res.latency_ms,
            prompt_tokens=adv_res.usage.prompt_tokens if adv_res.usage else None,
            completion_tokens=adv_res.usage.completion_tokens if adv_res.usage else None,
            total_tokens=adv_res.usage.total_tokens if adv_res.usage else None,
            outcome=usage_outcome,
        )
        if adv_res.packet is not None:
            outcome.packet = adv_res.packet
            outcome.advisory_text = adv_res.packet.model_dump_json()
            outcome.status = "ok"
        elif adv_res.outcome == "cancelled" and not token.is_cancelled:
            outcome.status = "skipped"
            outcome.fallback_reason = adv_res.error or "Cloud advisory skipped."
        else:
            outcome.status = "fallback"
            outcome.fallback_reason = adv_res.error or "Cloud verification unavailable."
    except Exception as exc:
        outcome.status = "fallback"
        outcome.fallback_reason = f"Cloud advisor error: {exc}"
    finally:
        if controller._active_skip_cloud_token is skip_token:
            controller._active_skip_cloud_token = None
    return outcome


def _persist_assistant_turn(
    controller: Any,
    *,
    active_session: int,
    active_topic: int | None,
    turn_id: str,
    assistant_text: str,
    final_status: MessageStatus,
    resolved_model: str,
    advisory_text: str,
    error_text: str | None,
    evidence_passages: list[EvidencePassage],
) -> None:
    if not (assistant_text or final_status in {MessageStatus.CANCELLED, MessageStatus.ERROR}):
        return
    persisted_content = assistant_text
    if not persisted_content and final_status == MessageStatus.CANCELLED:
        persisted_content = "[Cancelled before response output]"
    elif not persisted_content and final_status == MessageStatus.ERROR:
        persisted_content = f"[Local model error: {error_text}]"

    assistant_msg_id = controller.storage.add_message(
        session_id=active_session,
        turn_id=turn_id,
        role=MessageRole.ASSISTANT.value,
        content=persisted_content,
        status=final_status.value,
        model_id=resolved_model,
        prompt_version=TUTOR_PROMPT_VERSION,
        provider_kind=controller.provider_kind.value,
        advisory_json=advisory_text or None,
    )
    if evidence_passages:
        local_passages = [p for p in evidence_passages if p.section_or_page != "web"]
        web_passages = [p for p in evidence_passages if p.section_or_page == "web"]
        if local_passages:
            controller.storage.save_message_sources(
                message_id=assistant_msg_id, topic_id=active_topic, passages=local_passages, source_type="local_doc"
            )
        if web_passages:
            controller.storage.save_message_sources(
                message_id=assistant_msg_id, topic_id=active_topic, passages=web_passages, source_type="web"
            )
    controller.storage.touch_session(active_session)


async def execute_user_turn(
    controller: Any,
    user_text: str,
    *,
    session_id: int | None = None,
    cancel_token: CancellationToken | None = None,
    verify_with_cloud: bool = False,
    cloud_approved: bool | None = None,
    on_event: Callable[[LLMEvent], None] | None = None,
    on_state: Callable[[TurnState], None] | None = None,
) -> Any:
    """Run one local streaming study turn and persist messages, sources & telemetry."""
    from core.controller import TurnMetrics

    cleaned_input = user_text.strip()
    if not cleaned_input:
        raise ValueError("User input is empty.")

    active_session = _ensure_active_session(controller, cleaned_input, session_id)
    if controller._active_cancel_token is not None and not controller._active_cancel_token.is_cancelled:
        controller._active_cancel_token.cancel("superseded_by_new_turn")

    token = cancel_token or CancellationToken()
    controller._active_cancel_token = token

    def _set_state(state: TurnState) -> None:
        if state == TurnState.IDLE:
            controller.state_machine.reset()
        elif state in {TurnState.CANCELLED, TurnState.ERROR} and controller.state_machine.state == TurnState.IDLE:
            return
        else:
            controller.state_machine.transition(state, turn_id=token.turn_id)
        if on_state is not None:
            on_state(controller.state_machine.state)

    controller.state_machine.reset()
    active_topic = controller._active_topic_id
    evidence = await _gather_evidence(controller, cleaned_input, active_topic, _set_state)

    exam_directive = ""
    was_exam_ask = False
    if controller.study_mode == StudyMode.EXAM:
        if controller.exam_awaiting_attempt:
            exam_directive = EXAM_EVALUATE_DIRECTIVE
        else:
            exam_directive = EXAM_ASK_DIRECTIVE
            was_exam_ask = True

    cloud = await _consult_cloud_advisor(
        controller,
        cleaned_input=cleaned_input,
        active_session=active_session,
        active_topic=active_topic,
        evidence=evidence,
        verify_with_cloud=verify_with_cloud,
        cloud_approved=cloud_approved,
        token=token,
        set_state=_set_state,
    )

    if token.is_cancelled:
        _set_state(TurnState.CANCELLED)
        _set_state(TurnState.IDLE)
        if controller._active_cancel_token is token:
            controller._active_cancel_token = None
        return TurnMetrics(
            session_id=active_session,
            turn_id=token.turn_id,
            provider_kind=controller.provider_kind,
            model_id=controller.selected_model_id or "auto",
            status=MessageStatus.CANCELLED,
            retrieval_ms=evidence.retrieval_ms,
            retrieval_coverage=evidence.coverage,
            evidence_passages=evidence.passages,
            web_search_query=evidence.web_search_query,
            web_search_count=evidence.web_search_count,
            web_search_error=evidence.web_search_error,
            cloud_used=cloud.used,
            cloud_ms=cloud.latency_ms,
            cloud_status="skipped",
            cloud_fallback_reason="Turn cancelled during advising.",
        )

    _set_state(TurnState.GENERATING)
    effective_input = f"{exam_directive}\n\n{cleaned_input}" if exam_directive else cleaned_input
    effective_overview = evidence.topic_overview
    if evidence.web_search_ran and evidence.web_search_count == 0 and evidence.web_search_query:
        err_detail = evidence.web_search_error or "no results"
        web_note = (
            f'[Web Search Status] Live web search was attempted for "{evidence.web_search_query}" '
            f"and returned 0 sources ({err_detail}). Report this search failure directly to "
            f"the user and suggest rephrasing the query or using 'Fetch URL', instead of "
            f"claiming you cannot browse the internet."
        )
        effective_overview = f"{effective_overview}\n\n{web_note}".strip() if effective_overview.strip() else web_note

    prompt_messages = controller._build_bounded_messages(
        active_session,
        effective_input,
        evidence_passages=evidence.passages,
        coverage_status=evidence.coverage,
        topic_overview=effective_overview,
        advisory_text=cloud.advisory_text,
    )
    controller.storage.add_message(
        session_id=active_session,
        turn_id=token.turn_id,
        role=MessageRole.USER.value,
        content=cleaned_input,
        status=MessageStatus.COMPLETED.value,
        prompt_version=TUTOR_PROMPT_VERSION,
    )
    controller.storage.touch_session(active_session)

    extra_body = {"reasoning_effort": controller.config.local_reasoning_effort} if controller.config.local_reasoning_effort else None
    request = LLMRequest(
        messages=prompt_messages,
        model=controller.selected_model_id or None,
        temperature=controller.config.local_temperature,
        max_tokens=controller.config.local_max_output_tokens,
        extra_body=extra_body,
        turn_id=token.turn_id,
    )

    started = time.perf_counter()
    ttft_ms: float | None = None
    chunks: list[str] = []
    reasoning_chars = 0
    usage: LLMUsage | None = None
    final_status = MessageStatus.COMPLETED
    error_text: str | None = None

    try:
        async for event in controller.local_provider.stream(request, cancel_token=token):
            if event.turn_id is not None and event.turn_id != token.turn_id:
                continue
            if event.type == LLMEventType.TEXT_DELTA and event.text:
                if token.is_cancelled:
                    final_status = MessageStatus.CANCELLED
                    break
                if ttft_ms is None:
                    ttft_ms = round((time.perf_counter() - started) * 1000.0, 2)
                chunks.append(event.text)
                if on_event is not None:
                    on_event(event)
            elif event.type == LLMEventType.REASONING_DELTA and event.text:
                reasoning_chars += len(event.text)
                if on_event is not None:
                    on_event(event)
            elif event.type == LLMEventType.USAGE and event.usage is not None:
                usage = event.usage
            elif event.type == LLMEventType.CANCELLED:
                final_status = MessageStatus.CANCELLED
                if on_event is not None:
                    on_event(event)
                break
            elif event.type == LLMEventType.ERROR:
                final_status = MessageStatus.ERROR
                error_text = event.error or "Local model error."
                if on_event is not None:
                    on_event(event)
                break
            elif event.type == LLMEventType.DONE:
                if event.usage is not None:
                    usage = event.usage
                if on_event is not None:
                    on_event(event)
                break
        if token.is_cancelled and final_status == MessageStatus.COMPLETED:
            final_status = MessageStatus.CANCELLED
    except Exception as exc:
        final_status = MessageStatus.ERROR
        error_text = str(exc)
        if on_event is not None:
            on_event(LLMEvent(type=LLMEventType.ERROR, turn_id=token.turn_id, error=error_text))
    finally:
        if final_status == MessageStatus.CANCELLED:
            _set_state(TurnState.CANCELLED)
        elif final_status == MessageStatus.ERROR:
            _set_state(TurnState.ERROR)
        _set_state(TurnState.IDLE)
        if controller._active_cancel_token is token:
            controller._active_cancel_token = None

    total_latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
    assistant_text = "".join(chunks)
    resolved_model = controller.selected_model_id or "auto"
    est_tokens = usage.completion_tokens if (usage and usage.completion_tokens is not None) else _estimate_tokens(assistant_text)
    tok_per_s = round(est_tokens / (total_latency_ms / 1000.0), 2) if (est_tokens > 0 and total_latency_ms > 0) else None

    _persist_assistant_turn(
        controller,
        active_session=active_session,
        active_topic=active_topic,
        turn_id=token.turn_id,
        assistant_text=assistant_text,
        final_status=final_status,
        resolved_model=resolved_model,
        advisory_text=cloud.advisory_text,
        error_text=error_text,
        evidence_passages=evidence.passages,
    )

    if controller.study_mode == StudyMode.EXAM and final_status == MessageStatus.COMPLETED:
        controller.exam_awaiting_attempt = was_exam_ask
        controller.exam_last_question = assistant_text if was_exam_ask else None

    if final_status == MessageStatus.COMPLETED and controller.memory_service is not None and hasattr(controller.memory_service, "compact_session_if_needed"):
        try:
            controller.memory_service.compact_session_if_needed(active_session)
        except Exception:
            pass

    outcome_map = {
        MessageStatus.COMPLETED: "ok",
        MessageStatus.CANCELLED: "cancelled",
        MessageStatus.PARTIAL: "cancelled",
        MessageStatus.ERROR: "timeout" if (error_text and "timed out" in error_text.lower()) else "error",
    }
    controller.storage.record_provider_usage(
        session_id=active_session,
        turn_id=token.turn_id,
        provider_kind=controller.provider_kind.value,
        model_id=resolved_model,
        latency_ms=total_latency_ms,
        prompt_tokens=usage.prompt_tokens if usage else None,
        completion_tokens=usage.completion_tokens if usage else None,
        total_tokens=usage.total_tokens if usage else None,
        outcome=outcome_map[final_status],
    )

    return TurnMetrics(
        session_id=active_session,
        turn_id=token.turn_id,
        provider_kind=controller.provider_kind,
        model_id=resolved_model,
        status=final_status,
        assistant_text=assistant_text,
        reasoning_chars=reasoning_chars,
        ttft_ms=ttft_ms,
        total_latency_ms=total_latency_ms,
        tokens_per_second=tok_per_s,
        usage=usage,
        error=error_text,
        retrieval_ms=evidence.retrieval_ms,
        retrieval_coverage=evidence.coverage,
        evidence_passages=evidence.passages,
        web_search_query=evidence.web_search_query,
        web_search_count=evidence.web_search_count,
        web_search_error=evidence.web_search_error,
        cloud_used=cloud.used,
        cloud_ms=cloud.latency_ms,
        cloud_status=cloud.status,
        cloud_fallback_reason=cloud.fallback_reason,
        advisory_packet=cloud.packet,
    )
