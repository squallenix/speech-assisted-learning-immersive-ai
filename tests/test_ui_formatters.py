"""Fast pure-Python regression tests for `ui.formatters` and `core.web_query`."""

from __future__ import annotations

from core.controller import TurnMetrics
from core.schemas import EvidencePassage, MessageStatus, ProviderHealth, ProviderKind
from core.web_query import build_web_search_query, user_requested_web_search
from ui.formatters import (
    format_health_diagnostics,
    format_sources_html,
    format_turn_diagnostics,
    format_tutor_message_html,
    format_user_message_html,
    suggest_topic_slug,
)


def test_format_html_helpers_escape_untrusted_text() -> None:
    user_html = format_user_message_html("You", "<script>alert(1)</script>")
    assert "<script>" not in user_html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in user_html

    tutor_html = format_tutor_message_html("Tutor [Error]", "Failed <now>", status=MessageStatus.ERROR.value)
    assert "&lt;now&gt;" in tutor_html

    src_html = format_sources_html(
        [
            EvidencePassage(
                source_id="S1",
                title="Test <Doc>",
                path_or_url="study_materials/a.md",
                excerpt="Line 1\nLine 2",
                section_or_page="p.1",
                local_only=True,
            )
        ],
        coverage="sufficient",
        retrieval_ms=12.5,
    )
    assert "[S1]" in src_html
    assert "[local-only]" in src_html
    assert "Test &lt;Doc&gt;" in src_html
    assert "12.5 ms" in src_html


def test_format_health_and_turn_diagnostics() -> None:
    local_h = ProviderHealth(
        ok=True,
        provider=ProviderKind.LOCAL,
        base_url="http://127.0.0.1:1235/v1",
        available_models=["qwen3.5-9b"],
        selected_model="qwen3.5-9b",
        latency_ms=2.1,
    )
    cloud_h = ProviderHealth(
        ok=True,
        provider=ProviderKind.CLOUD,
        base_url="https://openrouter.ai/api/v1",
        available_models=["nvidia/nemotron-3.5-super-vl:free"],
        selected_model="nvidia/nemotron-3.5-super-vl:free",
        latency_ms=33.0,
    )
    health_txt = format_health_diagnostics(
        local_h,
        cloud_h,
        local_base_url=local_h.base_url,
        local_is_loopback=True,
        selected_model_id="qwen3.5-9b",
        cloud_enabled=True,
        cloud_base_url=cloud_h.base_url,
        cloud_model_id="nvidia/nemotron-3.5-super-vl:free",
        inference_mode_value="local",
        stt_info="faster-whisper",
        tts_info="kokoro",
    )
    assert "Cloud Advisor: OK" in health_txt
    assert "in catalog: yes" in health_txt

    metrics = TurnMetrics(
        session_id=1,
        turn_id="t1",
        provider_kind=ProviderKind.LOCAL,
        model_id="qwen3.5-9b",
        status=MessageStatus.COMPLETED,
        web_search_query="TTL systems",
        web_search_count=2,
    )
    turn_txt = format_turn_diagnostics(metrics, stt_diagnostic_log="[STT] Accepted: True")
    assert "Web Search: 'TTL systems' -> 2 source(s)" in turn_txt
    assert "[STT] Accepted: True" in turn_txt
    assert suggest_topic_slug("TTL AI Systems!", []) == "ttl_ai_systems"


def test_web_query_extraction_edge_cases() -> None:
    assert user_requested_web_search("Can you search online for LoRA?") is True
    assert user_requested_web_search("Explain LoRA rank matrices.") is False
    assert build_web_search_query("Hi, can you search for our latest defect detection techniques online?") == (
        "latest defect detection techniques"
    )
    assert build_web_search_query("I'm sorry, I actually meant can you search online about TTL systems") == (
        "TTL systems"
    )
    assert build_web_search_query("Actually, I meant some AI technique, TTL. Can you search online?") == (
        "AI technique TTL"
    )
