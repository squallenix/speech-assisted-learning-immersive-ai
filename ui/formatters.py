"""Pure formatting helpers for transcript HTML, source cards, and diagnostics text."""

from __future__ import annotations

import html
import re
from typing import Any

from core.schemas import EvidencePassage, MessageStatus, ProviderHealth
from services.text_normalizer import normalize_math_for_display
from ui.theme import (
    BORDER,
    ERROR,
    OUTLINE,
    PRIMARY,
    SUCCESS,
    SURFACE_HIGH,
    SURFACE_LOWEST,
    TEXT,
    TEXT_MUTED,
    VERMILION,
    WARN,
)

try:
    from markdown_it import MarkdownIt

    _MD_RENDERER: MarkdownIt | None = MarkdownIt("commonmark", {"html": False, "breaks": True})
except ImportError:  # pragma: no cover - fallback when markdown-it-py unavailable
    _MD_RENDERER = None


def render_markdown_html(text: str) -> str:
    """Safely normalize LaTeX math and render Markdown to Carbon Studio HTML (XSS-safe)."""
    normalized = normalize_math_for_display(text or "")
    if _MD_RENDERER is None:
        return html.escape(normalized).replace("\n", "<br>")

    rendered = _MD_RENDERER.render(normalized)
    # Apply compact Carbon Studio inline styling compatible with Qt QTextEdit rich text.
    rendered = rendered.replace(
        "<p>", f'<p style="margin:0 0 8px 0; color:{TEXT}; font-size:14px; line-height:1.55;">'
    )
    rendered = rendered.replace("<strong>", f'<strong style="color:{PRIMARY}; font-weight:600;">')
    rendered = rendered.replace(
        "<pre><code",
        f'<pre style="background-color:{SURFACE_LOWEST}; border:1px solid {BORDER}; '
        f'padding:8px 10px; margin:6px 0 8px 0;"><code style="font-family:Consolas,monospace; '
        f'font-size:12px; color:{TEXT};"',
    )
    rendered = rendered.replace(
        "<code>",
        f'<code style="background-color:{SURFACE_HIGH}; color:{PRIMARY}; '
        f'font-family:Consolas,monospace; font-size:12px;">',
    )
    rendered = rendered.replace("<ul>", '<ul style="margin:4px 0 8px 18px;">')
    rendered = rendered.replace("<ol>", '<ol style="margin:4px 0 8px 18px;">')
    rendered = rendered.replace(
        "<blockquote>",
        f'<blockquote style="border-left:2px solid {OUTLINE}; margin:4px 0 8px 0; '
        f'padding-left:10px; color:{TEXT_MUTED};">',
    )
    return rendered.strip()


def format_sources_html(
    passages: list[EvidencePassage],
    *,
    coverage: str | None = None,
    retrieval_ms: float | None = None,
) -> str:
    """Render retrieved evidence passages as Carbon Studio HTML cards."""
    blocks = [
        f'<div style="margin-bottom:10px; color:{TEXT_MUTED}; font-size:12px;">'
        f'<b style="color:{TEXT};">Retrieved {len(passages)} source(s)</b>'
        f'{f" &middot; Coverage: <b style=\'color:{SUCCESS};\'>{html.escape(coverage)}</b>" if coverage else ""}'
        f'{f" &middot; {retrieval_ms:.1f} ms" if retrieval_ms is not None else ""}'
        f"</div>"
    ]
    for p in passages:
        loc = html.escape(p.section_or_page or "")
        local_tag = (
            f' <span style="color:{WARN}; font-weight:600;">[local-only]</span>'
            if p.local_only
            else ""
        )
        excerpt_esc = html.escape(p.excerpt).replace("\n", "<br>")
        blocks.append(
            f'<div style="background-color:{SURFACE_HIGH}; border:1px solid {BORDER}; '
            f'padding:8px 10px; margin-bottom:10px;">'
            f'<b style="color:{SUCCESS};">[{html.escape(p.source_id)}]</b> '
            f'<b style="color:{TEXT};">{html.escape(p.title)}</b>{local_tag}<br>'
            f'<span style="color:{TEXT_MUTED}; font-size:11px;">{html.escape(p.path_or_url)}'
            f'{f" &middot; {loc}" if loc else ""}</span>'
            f'<div style="margin-top:6px; color:{TEXT}; line-height:1.45;">{excerpt_esc}</div></div>'
        )
    return "".join(blocks)


def format_user_message_html(speaker: str, text: str, *, meta: str | None = None) -> str:
    """Render a right-aligned dark Carbon Studio card for a user message."""
    escaped = html.escape(normalize_math_for_display(text)).replace("\n", "<br>")
    meta_html = (
        f'<span style="color:{OUTLINE}; font-family:Consolas,monospace; font-size:10px; '
        f'margin-left:8px;">{html.escape(meta)}</span>'
        if meta
        else ""
    )
    return (
        f'<table width="100%" cellspacing="0" cellpadding="0" style="margin:6px 0 12px 0;">'
        f'<tr><td width="18%"></td>'
        f'<td style="background-color:{SURFACE_HIGH}; border:1px solid {BORDER}; padding:10px 14px;">'
        f'<div style="color:{OUTLINE}; font-size:11px; font-weight:600; margin-bottom:4px;">'
        f'{html.escape(speaker)}{meta_html}</div>'
        f'<div style="color:{TEXT}; font-size:14px; line-height:1.5;">{escaped}</div>'
        f'</td></tr></table>'
    )


def format_tutor_message_html(
    speaker: str,
    text: str,
    status: str = "completed",
    *,
    meta: str | None = None,
    message_id: int | None = None,
    is_replaying: bool = False,
) -> str:
    """Render clean tutor prose matching Carbon Studio dark hierarchy with Markdown, math & replay action."""
    header_color = TEXT_MUTED
    if status == MessageStatus.CANCELLED.value:
        header_color = WARN
    elif status == MessageStatus.ERROR.value:
        header_color = ERROR
    body_html = render_markdown_html(text)
    meta_html = (
        f' <span style="color:{OUTLINE}; font-family:Consolas,monospace; font-size:10px; '
        f'font-weight:400;">&middot; {html.escape(meta)}</span>'
        if meta
        else ""
    )
    replay_html = ""
    if message_id is not None and (text or "").strip() and status != MessageStatus.ERROR.value:
        if is_replaying:
            replay_html = (
                f'<div style="margin-top:6px;">'
                f'<a href="replay://msg/{int(message_id)}" '
                f'style="background-color:{VERMILION}; color:#FFFFFF; text-decoration:none; '
                f'font-size:11px; font-weight:600; padding:3px 9px;">'
                f'&nbsp;&#9632; Stop voice&nbsp;</a></div>'
            )
        else:
            replay_html = (
                f'<div style="margin-top:6px;">'
                f'<a href="replay://msg/{int(message_id)}" '
                f'style="background-color:{SURFACE_HIGH}; color:{TEXT_MUTED}; text-decoration:none; '
                f'border:1px solid {BORDER}; font-size:11px; font-weight:500; padding:3px 9px;">'
                f'&nbsp;&#9654; Re-hear voice&nbsp;</a></div>'
            )
    return (
        f'<div style="margin:6px 0 14px 0; padding:4px 2px;">'
        f'<div style="color:{header_color}; font-size:12px; font-weight:600; margin-bottom:4px;">'
        f'{html.escape(speaker)}{meta_html}</div>'
        f'<div style="color:{TEXT}; font-size:14px; line-height:1.55;">{body_html}</div>'
        f'{replay_html}'
        f'</div>'
    )


def format_tutor_stream_header_html() -> str:
    return (
        f'<div style="margin:6px 0 4px 0;">'
        f'<span style="color:{TEXT_MUTED}; font-size:12px; font-weight:600;">Tutor</span></div>'
    )


def format_health_diagnostics(
    local_health: ProviderHealth | None,
    cloud_health: ProviderHealth | None,
    *,
    local_base_url: str,
    local_is_loopback: bool,
    selected_model_id: str,
    cloud_enabled: bool,
    cloud_base_url: str,
    cloud_model_id: str,
    inference_mode_value: str,
    stt_info: str,
    tts_info: str,
) -> str:
    """Format local + cloud provider health diagnostics for the Diagnostics tab."""
    diag_lines: list[str] = []
    if local_health is not None:
        diag_lines.extend(
            [
                f"Endpoint: {local_health.base_url or local_base_url}",
                f"Loopback: {local_is_loopback}",
                f"Status: {'OK' if local_health.ok else 'UNAVAILABLE'}",
                f"Latency: {local_health.latency_ms} ms",
                f"Models: {', '.join(local_health.available_models) if local_health.available_models else '(none)'}",
                f"Selected: {selected_model_id or '(auto)'}",
            ]
        )
        if local_health.error:
            diag_lines.append(f"Note: {local_health.error}")
    diag_lines.extend([f"STT: {stt_info}", f"TTS: {tts_info}"])

    if not cloud_enabled:
        diag_lines.append(f"Cloud Advisor: disabled (mode={inference_mode_value})")
    elif cloud_health is None:
        diag_lines.append(
            f"Cloud Advisor: checking... ({cloud_base_url}, model={cloud_model_id or '(none)'})"
        )
    else:
        sel = cloud_health.selected_model or cloud_model_id or "(none)"
        in_cat = (
            "yes"
            if (cloud_health.ok and sel != "(none)" and sel in cloud_health.available_models)
            else ("no" if (cloud_health.ok and sel != "(none)") else "n/a")
        )
        diag_lines.extend(
            [
                f"Cloud Advisor: {'OK' if cloud_health.ok else 'UNAVAILABLE'} (mode={inference_mode_value})",
                f"Cloud Endpoint: {cloud_health.base_url or cloud_base_url}",
                f"Cloud Model: {sel} (in catalog: {in_cat})",
                f"Cloud Latency: {cloud_health.latency_ms} ms",
                f"Cloud Models Returned: {len(cloud_health.available_models)}",
            ]
        )
        if cloud_health.error:
            diag_lines.append(f"Cloud Note: {cloud_health.error}")
    return "\n".join(diag_lines)


def format_turn_diagnostics(metrics: Any, *, stt_diagnostic_log: str | None = None) -> str:
    """Format per-turn telemetry metrics (plus optional STT/VAD log block)."""
    lines = [
        f"Turn ID: {metrics.turn_id}",
        f"Provider: {metrics.provider_kind.value}",
        f"Model: {metrics.model_id}",
        f"Status: {metrics.status.value}",
        f"Cloud: {metrics.cloud_status or 'not_used'}"
        + (f" ({metrics.cloud_ms} ms)" if metrics.cloud_ms is not None else ""),
        f"Retrieval: {metrics.retrieval_ms} ms" if metrics.retrieval_ms is not None else "Retrieval: n/a",
        f"Evidence: {len(metrics.evidence_passages)} passage(s) ({metrics.retrieval_coverage or 'none'})",
        f"STT: {metrics.stt_ms} ms" if metrics.stt_ms is not None else "STT: n/a",
        f"TTFT: {metrics.ttft_ms} ms" if metrics.ttft_ms is not None else "TTFT: n/a",
        f"First Audio: {metrics.first_audio_ms} ms"
        if metrics.first_audio_ms is not None
        else "First Audio: n/a",
        f"Total Latency: {metrics.total_latency_ms} ms",
        f"Est. Speed: {metrics.tokens_per_second} tok/s"
        if metrics.tokens_per_second is not None
        else "Est. Speed: n/a",
        f"TTS Backend: {metrics.tts_backend or 'off'}",
        f"Reasoning Chars (diagnostic only): {metrics.reasoning_chars}",
    ]
    if metrics.usage:
        lines.append(
            f"Usage: prompt={metrics.usage.prompt_tokens}, "
            f"completion={metrics.usage.completion_tokens}, total={metrics.usage.total_tokens}"
        )
    if metrics.web_search_query is not None:
        lines.append(
            f"Web Search: '{metrics.web_search_query}' -> {metrics.web_search_count} source(s)"
        )
        if metrics.web_search_error:
            lines.append(f"Web Error: {metrics.web_search_error}")
    if metrics.error:
        lines.append(f"Error: {metrics.error}")
    if stt_diagnostic_log:
        lines.append("")
        lines.append(stt_diagnostic_log)
    return "\n".join(lines)


def suggest_topic_slug(last_web_query: str, last_web_sources: list[Any]) -> str:
    """Derive a clean default folder name from the latest web query or source title."""
    raw = last_web_query.strip()
    if not raw and last_web_sources:
        raw = str(last_web_sources[0].title or "").strip()
    slug = re.sub(r"[^A-Za-z0-9]+", "_", raw.lower()).strip("_")
    return slug[:40] or "web_notes"
