"""Carbon Studio dark theme tokens and QSS loader (Msty / Cherry Studio style).

Follows the 90-8-2 product UI rule from `local_study_companion_design_system.md`:
- 90% neutral carbon surfaces (#0E0E10 .. #25252B)
- 8% crisp zinc typography (#E6E4EC / #ABAAB1) and 1px hairline borders (#2C2C33)
- 2% crisp white primary CTAs (#F4F4F5) and vermilion accent (#E5484D)
- Emerald (#34D399) reserved strictly for live connection status.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

_THEME_DIR = Path(__file__).resolve().parent
_QSS_PATH = _THEME_DIR / "carbon_studio.qss"
_CHECK_SVG_URL = (_THEME_DIR / "check.svg").as_posix()
_CHEVRON_DOWN_SVG_URL = (_THEME_DIR / "icons" / "chevron-down-muted.svg").as_posix()

# Carbon Studio color tokens
BG = "#0E0E10"
SURFACE_LOWEST = "#09090B"
SURFACE_LOW = "#131316"
SURFACE = "#19191D"
SURFACE_HIGH = "#1F1F24"
SURFACE_HIGHEST = "#25252B"

TEXT = "#E6E4EC"
TEXT_MUTED = "#ABAAB1"
OUTLINE = "#8C8C94"
BORDER = "#2C2C33"

PRIMARY = "#F4F4F5"
ON_PRIMARY = "#09090B"
VERMILION = "#E5484D"
VERMILION_DARK = "#C53A3F"

SUCCESS = "#34D399"
SUCCESS_BG = "#064E3B"
SUCCESS_TEXT = "#A7F3D0"
SUCCESS_BORDER = "#065F46"

WARN = "#FBBF24"
WARN_BG = "#422006"
WARN_TEXT = "#FDE68A"
WARN_BORDER = "#78350F"

ERROR = "#F87171"
ERROR_BG = "#450A0A"
ERROR_TEXT = "#FEE2E2"
ERROR_BORDER = "#7F1D1D"

INFO_BG = "#172554"
INFO_TEXT = "#BFDBFE"
INFO_BORDER = "#1E3A8A"

_QSS_TOKENS: dict[str, str] = {
    "BG": BG,
    "SURFACE_LOWEST": SURFACE_LOWEST,
    "SURFACE_LOW": SURFACE_LOW,
    "SURFACE": SURFACE,
    "SURFACE_HIGH": SURFACE_HIGH,
    "SURFACE_HIGHEST": SURFACE_HIGHEST,
    "TEXT": TEXT,
    "TEXT_MUTED": TEXT_MUTED,
    "OUTLINE": OUTLINE,
    "BORDER": BORDER,
    "PRIMARY": PRIMARY,
    "ON_PRIMARY": ON_PRIMARY,
    "VERMILION": VERMILION,
    "VERMILION_DARK": VERMILION_DARK,
    "SUCCESS": SUCCESS,
    "SUCCESS_BG": SUCCESS_BG,
    "SUCCESS_TEXT": SUCCESS_TEXT,
    "SUCCESS_BORDER": SUCCESS_BORDER,
    "WARN": WARN,
    "WARN_BG": WARN_BG,
    "WARN_TEXT": WARN_TEXT,
    "WARN_BORDER": WARN_BORDER,
    "ERROR": ERROR,
    "ERROR_BG": ERROR_BG,
    "ERROR_TEXT": ERROR_TEXT,
    "ERROR_BORDER": ERROR_BORDER,
    "INFO_BG": INFO_BG,
    "INFO_TEXT": INFO_TEXT,
    "INFO_BORDER": INFO_BORDER,
    "CHECK_SVG_URL": _CHECK_SVG_URL,
    "CHEVRON_DOWN_SVG_URL": _CHEVRON_DOWN_SVG_URL,
}

PILL_PALETTES: dict[str, tuple[str, str, str]] = {
    "off": (SURFACE_HIGH, TEXT_MUTED, BORDER),
    "neutral": (SURFACE_HIGH, TEXT_MUTED, BORDER),
    "checking": (WARN_BG, WARN_TEXT, WARN_BORDER),
    "warn": (WARN_BG, WARN_TEXT, WARN_BORDER),
    "ok": (SUCCESS_BG, SUCCESS_TEXT, SUCCESS_BORDER),
    "error": (ERROR_BG, ERROR_TEXT, ERROR_BORDER),
    "recording": (VERMILION, "#FFFFFF", VERMILION),
    "busy": (INFO_BG, INFO_TEXT, INFO_BORDER),
}


def pill_style(tone: str = "neutral", *, compact: bool = False) -> str:
    """Return a clean dark-theme pill stylesheet for status labels."""
    bg, fg, border = PILL_PALETTES.get(tone, PILL_PALETTES["neutral"])
    pad = "3px 8px" if compact else "4px 11px"
    radius = "11px" if compact else "12px"
    return (
        f"padding: {pad}; min-height: 16px; border-radius: {radius}; "
        f"font-size: 11px; font-weight: 600; "
        f"background-color: {bg}; color: {fg}; border: 1px solid {border};"
    )


def _load_carbon_qss() -> str:
    template = _QSS_PATH.read_text(encoding="utf-8")
    for token, value in _QSS_TOKENS.items():
        template = template.replace("{{" + token + "}}", value)
    return template


CARBON_STUDIO_QSS = _load_carbon_qss()


def apply_carbon_theme(target: Any) -> None:
    """Apply the Carbon Studio stylesheet to a QApplication or root QWidget."""
    target.setStyleSheet(CARBON_STUDIO_QSS)
