"""Shared headless PySide6 helpers for UI regression test suites."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from config import AppConfig


def ensure_qt_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def pump_events_until(
    app: QApplication,
    predicate: Callable[[], Any],
    *,
    timeout: float = 3.0,
) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    app.processEvents()
    return bool(predicate())


def make_ui_config(tmp_path: Path, **overrides: Any) -> AppConfig:
    cfg = AppConfig(
        _env_file=None,
        study_materials_dir=tmp_path / "materials",
        study_data_dir=tmp_path / "data",
        cache_dir=tmp_path / ".cache",
        models_dir=tmp_path / "models",
        **overrides,
    )
    cfg.ensure_data_dirs()
    return cfg
