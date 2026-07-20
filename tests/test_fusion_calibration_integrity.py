from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.calibrate_fusion_detector import (
    _human_calibration_identities,
    _rows,
    _same_scores,
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_calibration_report_scores_must_equal_embedded_model_scores() -> None:
    _same_scores([0.1, 0.2], [0.2, 0.1], "content")
    with pytest.raises(SystemExit, match="differ from embedded"):
        _same_scores([0.1, 0.2], [0.1, 0.3], "content")


def test_calibration_detail_identity_rejects_fractional_ids() -> None:
    report = {
        "details": [
            {"set_id": 1.5, "beatmap_id": 2, "sha256": "a" * 64, "score": 0.2}
        ]
    }
    with pytest.raises(SystemExit, match="invalid integer identity"):
        _rows(report, "content")


def test_human_calibration_manifest_is_exact_and_revision_bound(tmp_path: Path) -> None:
    chart = tmp_path / "calibration.osu"
    chart.write_bytes(b"exact calibration revision")
    manifest = tmp_path / "human.json"
    manifest.write_text(
        json.dumps(
            {
                "records": [
                    {
                        "split": "calibration",
                        "status": "verified",
                        "set_id": 7,
                        "beatmap_id": 9,
                        "path": str(chart),
                        "sha256": _sha(chart),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    assert _human_calibration_identities(manifest, 1) == {(7, 9, _sha(chart))}
    chart.write_bytes(b"replacement")
    with pytest.raises(SystemExit, match="revision-mismatched"):
        _human_calibration_identities(manifest, 1)

