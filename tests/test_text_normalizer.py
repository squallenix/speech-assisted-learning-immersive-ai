"""Tests for text normalization, LaTeX-to-Unicode/speech conversion, Markdown HTML, and streaming header separation."""

from __future__ import annotations

from pathlib import Path

from core.controller import StudyController
from providers.fake import FakeLLMProvider
from services.speech_buffer import sanitize_for_speech
from services.text_normalizer import (
    latex_to_speech,
    latex_to_unicode,
    normalize_for_speech,
    normalize_math_for_display,
    normalize_user_input,
)
from storage.sqlite import SQLiteStorage
from tests.ui_test_helpers import ensure_qt_app, make_ui_config
from ui.formatters import format_tutor_message_html, render_markdown_html
from ui.main_window import MainWindow

SAMPLE_TUTOR_REPLY = (
    'Perplexity measures how "surprised" a model is by the data it generates or sees; lower is better. '
    "It’s calculated from cross-entropy loss, which uses the natural logarithm ($\\ln$), "
    "so the unit is **nats** (where $1 \\text{ nat} \\approx 1.44 \\text{ bits}$). "
    "In practice, we often pass a model’s own generated text into a larger, frozen referee model "
    "(like `gpt2-large`) and measure how surprised that referee is—this is called **Generative Perplexity (Gen-PPL)**. "
    "A low Gen-PPL can be misleading if the model just repeats phrases, so we also track metrics like "
    "MAUVE and Distinct-2 to catch gibberish or collapse.\n\n"
    "Do you want to see how perplexity relates to the logit scores the model outputs?"
)


def test_normalize_user_input_cleans_unicode_and_zero_width() -> None:
    messy = "\ufeffHello\u200b \u00a0world! “It’s” fine.\r\nNext line\u00ad."
    assert normalize_user_input(messy) == 'Hello  world! "It\'s" fine.\nNext line.'


def test_latex_display_and_currency_code_protection() -> None:
    display = normalize_math_for_display(SAMPLE_TUTOR_REPLY)
    assert "(ln)" in display
    assert "1 nat ≈ 1.44 bits" in display
    assert "$" not in display
    assert "\\text" not in display
    assert "\\approx" not in display

    # Currency amounts and inline shell vars must remain untouched.
    assert normalize_math_for_display("Costs $5 and $10 today.") == "Costs $5 and $10 today."
    assert normalize_math_for_display("Run `echo $HOME` first.") == "Run `echo $HOME` first."

    assert latex_to_unicode(r"\frac{a}{b} + \sqrt{x} \leq \infty") == "a/b + √(x) ≤ ∞"
    assert latex_to_unicode(r"\alpha^2 + x_0") == "α² + x₀"


def test_markdown_and_tutor_html_rendering_and_xss_safety() -> None:
    rendered = format_tutor_message_html("Tutor", SAMPLE_TUTOR_REPLY)
    assert "nats</strong>" in rendered
    assert "Generative Perplexity (Gen-PPL)</strong>" in rendered
    assert ">gpt2-large</code>" in rendered
    assert "(ln)" in rendered
    assert "1 nat ≈ 1.44 bits" in rendered
    assert "**nats**" not in rendered
    assert "`gpt2-large`" not in rendered

    safe = render_markdown_html("Hello <script>alert(1)</script> **ok**")
    assert "<script>" not in safe
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in safe
    assert "ok</strong>" in safe


def test_speech_normalization_handles_latex_em_dashes_and_math_symbols() -> None:
    spoken = sanitize_for_speech(SAMPLE_TUTOR_REPLY)
    assert "natural log" in spoken
    assert "1 nat approximately 1.44 bits" in spoken
    assert "is, this is called" in spoken
    assert "is—this" not in spoken
    assert "$" not in spoken
    assert "\\" not in spoken
    assert "**" not in spoken
    assert "`" not in spoken
    assert "gpt2-large" in spoken

    assert "a over b" in latex_to_speech(r"\frac{a}{b}")
    assert "square root of x" in latex_to_speech(r"\sqrt{x}")
    assert "approximately" in normalize_for_speech("x ≈ 2 → y")


def test_main_window_streaming_never_glues_tutor_header(tmp_path: Path) -> None:
    app = ensure_qt_app()
    cfg = make_ui_config(tmp_path)
    storage = SQLiteStorage(cfg.db_path)
    controller = StudyController(config=cfg, storage=storage, local_provider=FakeLLMProvider())
    window = MainWindow(controller, auto_check_health=False)
    try:
        window._prepare_for_turn_ui()
        window._begin_assistant_stream_block()
        window._on_text_delta("t1", "Perplexity measures surprise.")
        plain = window.transcript_view.toPlainText()
        assert "TutorPerplexity" not in plain
        assert "Tutor" in plain
        assert "Perplexity measures surprise." in plain
    finally:
        window.close()
        app.processEvents()
