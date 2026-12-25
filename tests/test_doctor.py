"""Tests for scripts/doctor.py offline diagnostics and secret safety."""

from __future__ import annotations

import json
from pathlib import Path

from config import AppConfig
from scripts.doctor import run_doctor


def test_doctor_runs_offline_and_never_leaks_secrets(tmp_path: Path) -> None:
    secret = "nvapi-must-never-appear-in-doctor-output"
    cfg = AppConfig(
        _env_file=None,
        study_materials_dir=tmp_path / "materials",
        study_data_dir=tmp_path / "data",
        cloud_enabled=False,
        cloud_api_key=secret,
    )

    report = run_doctor(cfg, probe_local_server=False, db_path=cfg.db_path)
    serialized = json.dumps(report)

    assert report["ok"] is True
    assert secret not in serialized
    check_names = {c["name"] for c in report["checks"]}
    assert {"python", "core_packages", "sqlite", "local_url_safety", "cloud_advisor"}.issubset(
        check_names
    )
