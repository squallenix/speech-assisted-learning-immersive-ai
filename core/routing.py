"""Deterministic routing policy for local-only vs optional hybrid cloud advising."""

from __future__ import annotations

import re
from dataclasses import dataclass

from core.schemas import InferenceMode, StudyMode

_COMPLEXITY_KEYWORDS_RE = re.compile(
    r"\b("
    r"vs\.?|versus|compare|comparison|conflict|contradict\w*|trade[- ]?off\w*|"
    r"architectur\w*|difference between|why not|verify|fact[- ]?check"
    r")\b",
    re.IGNORECASE,
)


@dataclass(slots=True)
class RoutingDecision:
    use_cloud: bool
    reason: str
    mode: InferenceMode


class HybridRouter:
    """Decides whether a turn consults the optional cloud advisor (local always speaks)."""

    def decide(
        self,
        *,
        mode: InferenceMode,
        cloud_enabled: bool,
        cloud_available: bool,
        topic_local_only: bool,
        verify_with_cloud: bool,
        user_text: str,
        study_mode: StudyMode,
        evidence_count: int = 0,
        coverage_status: str | None = None,
    ) -> RoutingDecision:
        if mode == InferenceMode.LOCAL:
            return RoutingDecision(False, "local_only_mode", mode)
        if not cloud_enabled:
            return RoutingDecision(False, "cloud_disabled", mode)
        if not cloud_available:
            return RoutingDecision(False, "cloud_unavailable", mode)
        if topic_local_only:
            return RoutingDecision(False, "topic_local_only", mode)

        if mode == InferenceMode.HYBRID_MANUAL:
            if verify_with_cloud:
                return RoutingDecision(True, "manual_verification_requested", mode)
            return RoutingDecision(False, "manual_mode_not_requested", mode)

        # HYBRID_AUTO (explicitly opted in)
        if verify_with_cloud:
            return RoutingDecision(True, "manual_verification_requested", mode)

        cleaned = user_text.strip()
        if _COMPLEXITY_KEYWORDS_RE.search(cleaned):
            return RoutingDecision(True, "complexity_or_conflict_keyword", mode)
        if len(cleaned) >= 180:
            return RoutingDecision(True, "multi_claim_long_explanation", mode)
        if study_mode == StudyMode.RESEARCH and evidence_count >= 2:
            return RoutingDecision(True, "research_synthesis", mode)
        if coverage_status == "weak" and evidence_count >= 1:
            return RoutingDecision(True, "weak_evidence_verification", mode)

        return RoutingDecision(False, "simple_turn_local_sufficient", mode)
