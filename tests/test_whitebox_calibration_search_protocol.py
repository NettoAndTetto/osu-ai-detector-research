from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from scripts import calibrate_whitebox_detector as calibrator

from osu_ai_detector.whitebox import SCHEMA_VERSION as WHITEBOX_SCHEMA_VERSION
from osu_ai_detector.whitebox_model import (
    BASE_FEATURE_NAMES,
    CHECKPOINT_IDENTITY_SCHEMA_VERSION,
    EXPANDED_FEATURE_NAMES,
    MODEL_SCHEMA_VERSION,
    checkpoint_identity_sha256,
)
from osu_ai_detector.whitebox_protocol import (
    CANDIDATE_SELECTION_METHOD,
    CANDIDATE_SELECTION_SCHEMA_VERSION,
    SELECTION_POLICY_METHOD,
    SELECTION_POLICY_SCHEMA_VERSION,
    derive_search_protocol,
    search_protocol_sha256,
)


def _identity() -> dict:
    digest = hashlib.sha256(b"v30-fixture").hexdigest()
    value = {
        "schema_version": CHECKPOINT_IDENTITY_SCHEMA_VERSION,
        "status": "ok",
        "checkpoint": "v30",
        "source_kind": "huggingface_cache_snapshot",
        "repo_id": "fixture/v30",
        "resolved_revision": "fixture-revision",
        "resolved_snapshot_sha256": digest,
        "resolved_model_weights_sha256": digest,
        "resolved_tokenizer_sha256": digest,
    }
    value["identity_sha256"] = checkpoint_identity_sha256(value)
    return value


def _result() -> dict:
    intervals = [[0, 60_000]]
    return {
        "schema_version": WHITEBOX_SCHEMA_VERSION,
        "status": "ok",
        "settings": {
            "temperature": 0.9,
            "top_p": 0.9,
            "precision": "bf16",
            "attention_implementation": "sdpa",
            "start_ms": None,
            "end_ms": None,
            "intervals_ms": intervals,
            "windows_per_interval": 1,
            "forward_batch_size": 1,
            "max_windows": None,
            "condition_view": "symmetric_stripped_v1",
        },
        "candidate_interval_selection": {
            "schema_version": CANDIDATE_SELECTION_SCHEMA_VERSION,
            "method": CANDIDATE_SELECTION_METHOD,
            "label_free": True,
            "content_model_id": "fixture-content-v2",
            "content_model_sha256": "a" * 64,
            "content_model_calibrated": True,
            "parameters": {
                "content_windows": 3,
                "edge_duration_ms": 30_000,
                "dense_duration_ms": 45_000,
                "join_gap_ms": 4_000,
            },
            "selection_policy": {
                "schema_version": SELECTION_POLICY_SCHEMA_VERSION,
                "method": SELECTION_POLICY_METHOD,
                "windows_per_interval": 1,
                "overlap_required": True,
                "deduplicate_overlapping_proposals": True,
            },
            "intervals_ms": intervals,
            "interval_details": [],
            "total_selected_ms": 60_000,
            "chart_object_range_ms": [0, 60_000],
        },
        "checkpoints": [
            {
                "checkpoint": "v30",
                "config_name": "v30",
                "status": "ok",
                "condition_view": {
                    "name": "symmetric_stripped_v1",
                    "label_symmetric": True,
                    "deployment_allowed": True,
                },
                "checkpoint_identity": _identity(),
                "windows": [
                    {
                        "window_index": 0,
                        "scored_interval_start_ms": 0,
                        "scored_interval_end_ms": 1_000,
                        "token_count": 1,
                        "families": {},
                    }
                ],
            }
        ],
    }


def _artifact() -> dict:
    settings = {
        "v30": {
            "temperature": 0.9,
            "top_p": 0.9,
            "schema_version": WHITEBOX_SCHEMA_VERSION,
            "condition_view": "symmetric_stripped_v1",
        }
    }
    return {
        "schema_version": MODEL_SCHEMA_VERSION,
        "model_id": "fixture-whitebox-v3",
        "feature_names": list(BASE_FEATURE_NAMES),
        "expanded_feature_names": list(EXPANDED_FEATURE_NAMES),
        "imputation": {"strategy": "median", "values": [0.0] * len(BASE_FEATURE_NAMES)},
        "scaler": {
            "center": [0.0] * len(EXPANDED_FEATURE_NAMES),
            "scale": [1.0] * len(EXPANDED_FEATURE_NAMES),
        },
        "weights": [0.0] * len(EXPANDED_FEATURE_NAMES),
        "intercept": 0.0,
        "aggregation": {"method": "mean_top_k_windows", "top_k": 1},
        "training": {
            "corpus_audit": {
                "checkpoint_settings": settings,
                "checkpoint_identities": {"v30": _identity()},
            }
        },
        "calibration": {"status": "empty", "human_scores": [], "thresholds": {}},
    }


def test_calibrator_embeds_the_exact_result_derived_search_protocol(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model_path = tmp_path / "whitebox.json"
    model_path.write_text(json.dumps(_artifact()), encoding="utf-8")
    chart_sha = hashlib.sha256(b"chart").hexdigest()
    audio_sha = hashlib.sha256(b"audio").hexdigest()
    manifest_path = tmp_path / "human-audio.json"
    manifest_path.write_text(
        json.dumps(
            {
                "source_split": "calibration",
                "records": [
                    {
                        "status": "verified",
                        "split": "calibration",
                        "sample_id": "human-calibration:123:456",
                        "set_id": 123,
                        "beatmap_id": 456,
                        "chart": {"sha256": chart_sha},
                        "audio": {"sha256": audio_sha},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    result = _result()
    protocol = derive_search_protocol(result)
    input_path = tmp_path / "v30.jsonl"
    input_path.write_text(
        json.dumps(
            {
                "sample": {
                    "sample_id": "human-calibration:123:456",
                    "label": "human_calibration",
                    "source_split": "calibration",
                    "set_id": 123,
                    "beatmap_id": 456,
                    "chart_sha256": chart_sha,
                    "audio_sha256": audio_sha,
                },
                "result": result,
                "search_protocol": protocol,
                "search_protocol_sha256": search_protocol_sha256(protocol),
                "extraction_fingerprint": "b" * 64,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    report_path = tmp_path / "report.json"
    monkeypatch.setattr(
        calibrator,
        "_np_threshold",
        lambda scores, alpha, delta: {
            "supported": False,
            "threshold": None,
            "operator": ">",
            "n": len(scores),
            "target_fpr": alpha,
            "delta": delta,
        },
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "calibrate_whitebox_detector.py",
            "--model",
            str(model_path),
            "--input",
            str(input_path),
            "--human-audio-manifest",
            str(manifest_path),
            "--expected-maps",
            "1",
            "--output",
            str(report_path),
        ],
    )
    assert calibrator.main() == 0
    calibrated = json.loads(model_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert calibrated["calibration"]["required_search_protocol"] == protocol
    assert calibrated["calibration"]["required_search_protocol_sha256"] == search_protocol_sha256(protocol)
    assert report["required_search_protocol"] == protocol
    assert report["required_search_protocol_sha256"] == search_protocol_sha256(protocol)
