"""HiDPI SVG icon loader backed by local Lucide icons stored in `ui/icons/`."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QByteArray, QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

ICONS_DIR = Path(__file__).resolve().parent / "icons"

_PIXMAP_CACHE: dict[tuple[str, str, int], QPixmap] = {}
_ICON_CACHE: dict[tuple[str, str, str | None, str, int], QIcon] = {}


def svg_pixmap(name: str, *, color: str = "#ABAAB1", size: int = 16) -> QPixmap:
    """Render a local Lucide SVG icon at 2x DPI with *color* replacing `currentColor`."""
    key = (name, color, size)
    cached = _PIXMAP_CACHE.get(key)
    if cached is not None:
        return cached

    path = ICONS_DIR / f"{name}.svg"
    if not path.is_file():
        return QPixmap()

    raw_svg = path.read_text(encoding="utf-8").replace("currentColor", color)
    renderer = QSvgRenderer(QByteArray(raw_svg.encode("utf-8")))
    if not renderer.isValid():
        return QPixmap()

    scale = 2
    px = max(1, int(size))
    pixmap = QPixmap(px * scale, px * scale)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    renderer.render(painter)
    painter.end()
    pixmap.setDevicePixelRatio(float(scale))
    _PIXMAP_CACHE[key] = pixmap
    return pixmap


def svg_icon(
    name: str,
    *,
    color: str = "#ABAAB1",
    active_color: str | None = None,
    disabled_color: str = "#5C5C66",
    size: int = 16,
) -> QIcon:
    """Build a cached multi-state QIcon (normal, active/hover, checked/on, disabled)."""
    key = (name, color, active_color, disabled_color, size)
    cached = _ICON_CACHE.get(key)
    if cached is not None:
        return cached

    icon = QIcon()
    normal = svg_pixmap(name, color=color, size=size)
    if normal.isNull():
        return icon

    icon.addPixmap(normal, QIcon.Mode.Normal, QIcon.State.Off)
    if active_color:
        active = svg_pixmap(name, color=active_color, size=size)
        if not active.isNull():
            icon.addPixmap(active, QIcon.Mode.Active, QIcon.State.Off)
            icon.addPixmap(active, QIcon.Mode.Selected, QIcon.State.Off)
            icon.addPixmap(active, QIcon.Mode.Normal, QIcon.State.On)
            icon.addPixmap(active, QIcon.Mode.Active, QIcon.State.On)
    disabled = svg_pixmap(name, color=disabled_color, size=size)
    if not disabled.isNull():
        icon.addPixmap(disabled, QIcon.Mode.Disabled, QIcon.State.Off)
        icon.addPixmap(disabled, QIcon.Mode.Disabled, QIcon.State.On)

    _ICON_CACHE[key] = icon
    return icon


def icon_size(px: int) -> QSize:
    """Convenience helper returning a square QSize."""
    return QSize(px, px)
