from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

import osu_ai_detector.corpus_integrity as corpus_integrity
from osu_ai_detector.corpus_integrity import (
    CorpusIntegrityError,
    sha256_file,
    verify_generation_manifests,
)
from osu_ai_detector.registered_attrition import V31_ZERO_OBJECT_ATTRITION


ROOT = Path(__file__).resolve().parents[1]


def test_live_v31_zero_object_output_is_registered_and_excluded() -> None:
    registration = V31_ZERO_OBJECT_ATTRITION
    manifest = ROOT / registration["manifest_path"]
    receipt = ROOT / registration["receipt_path"]
    log = ROOT / registration["generation_log_path"]
    assert sha256_file(manifest) == registration["manifest_sha256"]
    assert sha256_file(receipt) == registration["receipt_sha256"]
    assert sha256_file(log) == registration["generation_log_sha256"]
    receipt_payload = json.loads(receipt.read_text(encoding="utf-8"))
    assert receipt_payload["policy_id"] == registration["policy_id"]

    rows = verify_generation_manifests([manifest], project_root=ROOT)
    keys = {(int(row["set_id"]), int(row["seed"])) for row in rows}
    assert len(rows) == registration["usable_record_count"] == 119
    assert (324303, 303) not in keys
    assert all(int(row["objects"]) > 0 for row in rows)


def test_v31_registration_fails_closed_when_receipt_identity_drifts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    changed = copy.deepcopy(V31_ZERO_OBJECT_ATTRITION)
    changed["receipt_sha256"] = "0" * 64
    monkeypatch.setattr(corpus_integrity, "V31_ZERO_OBJECT_ATTRITION", changed)
    with pytest.raises(CorpusIntegrityError, match="receipt SHA-256 mismatch"):
        verify_generation_manifests(
            [ROOT / changed["manifest_path"]], project_root=ROOT
        )
