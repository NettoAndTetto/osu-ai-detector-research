from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.train_fusion_detector import (
    _audit_model_report_binding,
    _load_oof,
    _sorted_oof_keys,
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_oof_loader_requires_exact_scores_and_exact_source_revision(tmp_path: Path) -> None:
    chart = tmp_path / "development.osu"
    chart.write_bytes(b"chart")
    report_path = tmp_path / "training.json"
    report = {
        "schema_version": 1,
        "model": "model.json",
        "model_sha256": "1" * 64,
        "data": [
            {
                "path": str(chart),
                "sha256": _sha(chart),
                "label": 0,
                "group": "set:1",
                "interval_ms": None,
            }
        ],
        "selected": {"oof_scores": {"0": 0.25}},
    }
    report_path.write_text(json.dumps(report), encoding="utf-8")
    rows, _ = _load_oof(report_path)
    assert next(iter(rows.values()))["oof_score"] == 0.25

    report["selected"]["oof_scores"]["extra"] = 0.1
    report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(SystemExit, match="coverage is not exact"):
        _load_oof(report_path)

    report["selected"]["oof_scores"].pop("extra")
    report_path.write_text(json.dumps(report), encoding="utf-8")
    chart.write_bytes(b"replaced")
    with pytest.raises(SystemExit, match="revision-mismatched"):
        _load_oof(report_path)


def test_oof_report_binding_accepts_only_current_or_precalibration_hash(tmp_path: Path) -> None:
    model_path = tmp_path / "content_v2.json"
    model_path.write_text("{}", encoding="utf-8")
    current = _sha(model_path)
    report_path = tmp_path / "content_training_report.json"
    report_path.write_text("{}", encoding="utf-8")
    model = {"training": {"runtime_parity": {"status": "verified"}}, "calibration": {}}
    report = {"model": str(model_path), "model_sha256": current}
    audit = _audit_model_report_binding(report, report_path, model, model_path)
    assert audit["binding"] == "current"

    old = "a" * 64
    calibrated = model | {"calibration": {"pre_calibration_model_sha256": old}}
    report["model_sha256"] = old
    audit = _audit_model_report_binding(report, report_path, calibrated, model_path)
    assert audit["binding"] == "pre_calibration_hash_bridge"

    report["model_sha256"] = "b" * 64
    with pytest.raises(SystemExit, match="not bound"):
        _audit_model_report_binding(report, report_path, calibrated, model_path)


def test_oof_identity_sort_supports_full_map_and_window_rows() -> None:
    prefix = ("a" * 64, 1, "source:1")
    full_map = prefix + (None, None)
    window = prefix + ((24_000, 48_000), "b" * 64)

    assert _sorted_oof_keys({window, full_map}) == [full_map, window]
