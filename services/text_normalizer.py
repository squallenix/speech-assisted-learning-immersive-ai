"""Text, Unicode, Markdown-safe math, and spoken-English normalization utilities.

Handles messy pasted input (smart quotes, zero-width chars, NBSP), converts inline
and display LaTeX math into crisp Unicode for transcript display, and turns math
and typography into smooth spoken English for Kokoro TTS — while protecting code
spans, fenced code blocks, and currency amounts like "$5 and $10".
"""

from __future__ import annotations

import re
import unicodedata

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")
_CODE_SPLIT_RE = re.compile(r"(```[\s\S]*?```|`[^`\n]+`)")

_SMART_TRANS = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00a0": " ",
        "\u202f": " ",
    }
)

# Display math delimiters: $$...$$, \[...\], \(...\), or conservative inline $...$.
_MATH_SEGMENT_RE = re.compile(
    r"(\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]|\\\((.+?)\\\)|(?<![\\$])\$([^$\n]+?)\$(?!\$))"
)

_FRAC_RE = re.compile(r"\\d?frac\{([^{}]+)\}\{([^{}]+)\}")
_SQRT_RE = re.compile(r"\\sqrt\{([^{}]+)\}")
_TEXT_WRAP_RE = re.compile(r"\\(?:text|mathrm|mathbf|mathit|operatorname|mathsf|mathtt)\{([^{}]*)\}")
_SPACING_CMD_RE = re.compile(r"\\(?:left|right|big|Big|bigg|Bigg|,|;|:|!|quad|qquad)(?![A-Za-z])")

_SUP_MAP = str.maketrans("0123456789+-=()nTi", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿᵀⁱ")
_SUB_MAP = str.maketrans("0123456789+-=()aeijklmnoprstuvx", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ")
_SUP_RE = re.compile(r"\^(?:\{([^{}]+)\}|([0-9nTi]))")
_SUB_RE = re.compile(r"_(?:\{([^{}]+)\}|([0-9aeijklmnoprstuvx]))")

_LATEX_UNICODE_MAP: dict[str, str] = {
    "approx": "≈",
    "neq": "≠",
    "ne": "≠",
    "leq": "≤",
    "le": "≤",
    "geq": "≥",
    "ge": "≥",
    "pm": "±",
    "mp": "∓",
    "times": "×",
    "cdot": "·",
    "div": "÷",
    "to": "→",
    "rightarrow": "→",
    "leftarrow": "←",
    "leftrightarrow": "↔",
    "Rightarrow": "⇒",
    "Leftarrow": "⇐",
    "iff": "⇔",
    "in": "∈",
    "notin": "∉",
    "subset": "⊂",
    "subseteq": "⊆",
    "supset": "⊃",
    "supseteq": "⊇",
    "cup": "∪",
    "cap": "∩",
    "infty": "∞",
    "sum": "∑",
    "prod": "∏",
    "int": "∫",
    "partial": "∂",
    "nabla": "∇",
    "forall": "∀",
    "exists": "∃",
    "dots": "…",
    "ldots": "…",
    "cdots": "…",
    "propto": "∝",
    "equiv": "≡",
    "sim": "∼",
    "ln": "ln",
    "log": "log",
    "exp": "exp",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "lim": "lim",
    "min": "min",
    "max": "max",
    "arg": "arg",
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "delta": "δ",
    "epsilon": "ε",
    "varepsilon": "ε",
    "zeta": "ζ",
    "eta": "η",
    "theta": "θ",
    "kappa": "κ",
    "lambda": "λ",
    "mu": "μ",
    "nu": "ν",
    "xi": "ξ",
    "pi": "π",
    "rho": "ρ",
    "sigma": "σ",
    "tau": "τ",
    "phi": "φ",
    "varphi": "φ",
    "chi": "χ",
    "psi": "ψ",
    "omega": "ω",
    "Gamma": "Γ",
    "Delta": "Δ",
    "Theta": "Θ",
    "Lambda": "Λ",
    "Xi": "Ξ",
    "Pi": "Π",
    "Sigma": "Σ",
    "Phi": "Φ",
    "Psi": "Ψ",
    "Omega": "Ω",
    "mid": "|",
    "vert": "|",
    "Vert": "‖",
    "langle": "⟨",
    "rangle": "⟩",
    "odot": "⊙",
    "oplus": "⊕",
    "otimes": "⊗",
}

_LATEX_SPEECH_MAP: dict[str, str] = {
    "approx": " approximately ",
    "neq": " not equal to ",
    "ne": " not equal to ",
    "leq": " less than or equal to ",
    "le": " less than or equal to ",
    "geq": " greater than or equal to ",
    "ge": " greater than or equal to ",
    "pm": " plus or minus ",
    "times": " times ",
    "cdot": " times ",
    "div": " divided by ",
    "to": " to ",
    "rightarrow": " goes to ",
    "leftarrow": " from ",
    "Rightarrow": " implies ",
    "iff": " if and only if ",
    "in": " in ",
    "notin": " not in ",
    "subset": " subset of ",
    "subseteq": " subset or equal to ",
    "cup": " union ",
    "cap": " intersection ",
    "infty": " infinity ",
    "sum": " sum of ",
    "prod": " product of ",
    "int": " integral of ",
    "partial": " partial ",
    "nabla": " gradient ",
    "forall": " for all ",
    "exists": " there exists ",
    "dots": " ",
    "ldots": " ",
    "cdots": " ",
    "propto": " proportional to ",
    "equiv": " equivalent to ",
    "sim": " distributed as ",
    "ln": "natural log",
    "log": "log",
    "exp": "e to the ",
    "sin": "sine",
    "cos": "cosine",
    "tan": "tangent",
    "lim": "limit",
    "min": "min",
    "max": "max",
    "arg": "arg",
    "alpha": " alpha ",
    "beta": " beta ",
    "gamma": " gamma ",
    "delta": " delta ",
    "epsilon": " epsilon ",
    "varepsilon": " epsilon ",
    "zeta": " zeta ",
    "eta": " eta ",
    "theta": " theta ",
    "kappa": " kappa ",
    "lambda": " lambda ",
    "mu": " mu ",
    "nu": " nu ",
    "xi": " xi ",
    "pi": " pi ",
    "rho": " rho ",
    "sigma": " sigma ",
    "tau": " tau ",
    "phi": " phi ",
    "varphi": " phi ",
    "chi": " chi ",
    "psi": " psi ",
    "omega": " omega ",
    "Gamma": " Gamma ",
    "Delta": " Delta ",
    "Theta": " Theta ",
    "Lambda": " Lambda ",
    "Pi": " Pi ",
    "Sigma": " Sigma ",
    "Phi": " Phi ",
    "Psi": " Psi ",
    "Omega": " Omega ",
}

_UNICODE_SPEECH_MAP: dict[str, str] = {
    "≈": " approximately ",
    "≠": " not equal to ",
    "≤": " less than or equal to ",
    "≥": " greater than or equal to ",
    "±": " plus or minus ",
    "×": " times ",
    "÷": " divided by ",
    "→": " to ",
    "←": " from ",
    "⇒": " implies ",
    "⇔": " if and only if ",
    "∞": " infinity ",
    "∝": " proportional to ",
    "≡": " equivalent to ",
    "∈": " in ",
    "∉": " not in ",
    "∑": " sum ",
    "∏": " product ",
    "∫": " integral ",
    "√": " square root of ",
}

_CMD_RE = re.compile(r"\\([A-Za-z]+)")
_CURRENCY_INLINE_RE = re.compile(r"^\d+(?:[.,]\d+)?(?:\s+[A-Za-z]+){1,}")
_MATH_HINT_RE = re.compile(r"[\\=≈≠≤≥±×÷^_/<>+\-*/]")
_SINGLE_VAR_RE = re.compile(r"^[A-Za-z]$")
_EM_DASH_RE = re.compile(r"\s*[—–]\s*")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


def normalize_user_input(text: str) -> str:
    """Clean pasted user input: NFC Unicode, strip zero-width chars, normalize quotes & NBSP."""
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFC", text)
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = cleaned.translate(_SMART_TRANS)
    lines = [line.strip() for line in cleaned.split("\n")]
    return "\n".join(lines).strip()


def _is_likely_inline_math(inner: str) -> bool:
    stripped = inner.strip()
    if not stripped:
        return False
    if "\\" in stripped:
        return True
    if _CURRENCY_INLINE_RE.match(stripped) and not _MATH_HINT_RE.search(stripped):
        return False
    if _SINGLE_VAR_RE.match(stripped):
        return True
    if _MATH_HINT_RE.search(stripped):
        return True
    # Bare number followed by whitespace and prose (e.g. "$5 and ") is currency, not math.
    if re.match(r"^\d+(?:[.,]\d+)?\s", stripped):
        return False
    return False


def _replace_sup_display(m: re.Match[str]) -> str:
    raw = m.group(1) if m.group(1) is not None else m.group(2)
    if all(ch in "0123456789+-=()nTi" for ch in raw):
        return raw.translate(_SUP_MAP)
    return f"^{raw}"


def _replace_sub_display(m: re.Match[str]) -> str:
    raw = m.group(1) if m.group(1) is not None else m.group(2)
    if all(ch in "0123456789+-=()aeijklmnoprstuvx" for ch in raw):
        return raw.translate(_SUB_MAP)
    return f"_{raw}"


def latex_to_unicode(expr: str) -> str:
    """Convert a LaTeX math expression into crisp readable Unicode text."""
    out = expr.strip()
    out = _SPACING_CMD_RE.sub(" ", out)
    # Iteratively unwrap \text{...}, \frac{a}{b}, \sqrt{x} for nested cases.
    for _ in range(4):
        prev = out
        out = _TEXT_WRAP_RE.sub(lambda m: m.group(1), out)
        out = _FRAC_RE.sub(
            lambda m: (
                f"({m.group(1).strip()})/({m.group(2).strip()})"
                if (" " in m.group(1).strip() or " " in m.group(2).strip())
                else f"{m.group(1).strip()}/{m.group(2).strip()}"
            ),
            out,
        )
        out = _SQRT_RE.sub(lambda m: f"√({m.group(1).strip()})", out)
        if out == prev:
            break

    out = _CMD_RE.sub(lambda m: _LATEX_UNICODE_MAP.get(m.group(1), m.group(1)), out)
    out = _SUP_RE.sub(_replace_sup_display, out)
    out = _SUB_RE.sub(_replace_sub_display, out)
    out = out.replace("{", "").replace("}", "")
    out = _MULTI_SPACE_RE.sub(" ", out).strip()
    return out


def latex_to_speech(expr: str) -> str:
    """Convert a LaTeX math expression into natural spoken English for TTS."""
    out = expr.strip()
    out = _SPACING_CMD_RE.sub(" ", out)
    for _ in range(4):
        prev = out
        out = _TEXT_WRAP_RE.sub(lambda m: f" {m.group(1)} ", out)
        out = _FRAC_RE.sub(lambda m: f" {m.group(1).strip()} over {m.group(2).strip()} ", out)
        out = _SQRT_RE.sub(lambda m: f" square root of {m.group(1).strip()} ", out)
        if out == prev:
            break

    out = re.sub(r"\^(?:\{2\}|2)(?!\d)", " squared ", out)
    out = re.sub(r"\^(?:\{3\}|3)(?!\d)", " cubed ", out)
    out = re.sub(r"\^(?:\{([^{}]+)\}|([A-Za-z0-9\-+]+))", lambda m: f" to the power of {m.group(1) or m.group(2)} ", out)
    out = re.sub(r"_(?:\{([^{}]+)\}|([A-Za-z0-9]+))", lambda m: f" sub {m.group(1) or m.group(2)} ", out)
    out = _CMD_RE.sub(lambda m: _LATEX_SPEECH_MAP.get(m.group(1), m.group(1)), out)
    for sym, spoken in _UNICODE_SPEECH_MAP.items():
        if sym in out:
            out = out.replace(sym, spoken)
    out = out.replace("{", "").replace("}", "")
    out = _MULTI_SPACE_RE.sub(" ", out).strip()
    return out


def _transform_non_code(text: str, fn) -> str:
    if not text:
        return ""
    parts = _CODE_SPLIT_RE.split(text)
    for idx in range(0, len(parts), 2):
        parts[idx] = fn(parts[idx])
    return "".join(parts)


def normalize_math_for_display(text: str) -> str:
    """Normalize smart typography and convert LaTeX math to Unicode outside code spans."""
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFC", text)
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)

    def _replace_math(chunk: str) -> str:
        chunk = chunk.translate(_SMART_TRANS)

        def _sub(m: re.Match[str]) -> str:
            display_dd, display_br, inline_par, inline_d = m.group(2), m.group(3), m.group(4), m.group(5)
            if display_dd is not None:
                return latex_to_unicode(display_dd)
            if display_br is not None:
                return latex_to_unicode(display_br)
            if inline_par is not None:
                return latex_to_unicode(inline_par)
            if inline_d is not None and _is_likely_inline_math(inline_d):
                return latex_to_unicode(inline_d)
            return m.group(0)

        return _MATH_SEGMENT_RE.sub(_sub, chunk)

    return _transform_non_code(cleaned, _replace_math)


def normalize_for_speech(text: str) -> str:
    """Convert LaTeX math, Unicode math symbols, smart quotes, and em-dashes for TTS."""
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFC", text)
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)

    def _replace_spoken(chunk: str) -> str:
        chunk = chunk.translate(_SMART_TRANS)

        def _sub(m: re.Match[str]) -> str:
            display_dd, display_br, inline_par, inline_d = m.group(2), m.group(3), m.group(4), m.group(5)
            if display_dd is not None:
                return latex_to_speech(display_dd)
            if display_br is not None:
                return latex_to_speech(display_br)
            if inline_par is not None:
                return latex_to_speech(inline_par)
            if inline_d is not None and _is_likely_inline_math(inline_d):
                return latex_to_speech(inline_d)
            return m.group(0)

        out = _MATH_SEGMENT_RE.sub(_sub, chunk)
        for sym, spoken in _UNICODE_SPEECH_MAP.items():
            if sym in out:
                out = out.replace(sym, spoken)
        # Convert word-joining em-dashes ("is—this") to natural spoken comma pauses.
        out = _EM_DASH_RE.sub(", ", out)
        return out

    return _transform_non_code(cleaned, _replace_spoken)
