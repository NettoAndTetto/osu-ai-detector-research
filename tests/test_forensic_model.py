from pathlib import Path

import pytest

from osu_ai_detector.forensic import (
    ForensicEnsemble,
    forensic_feature_family,
    forensic_representation_audit,
)
from osu_ai_detector.parser import Beatmap, HitObject, TimingPoint


def _beatmap(*, bom: bool = True) -> Beatmap:
    objects = tuple(
        HitObject(16 + (index % 8) * 32, 16 + (index % 6) * 32, index * 180, 1, 0, "circle", raw="0:0:0:0:")
        for index in range(24)
    )
    return Beatmap(
        path=Path("memory.osu"),
        format_version=14,
        sections={},
        properties={"General": {"Mode": "0"}, "Editor": {"Bookmarks": "-330001"}},
        timing_points=(TimingPoint(0, 500, 4, 2, -1, 70, True, 0, "500"),),
        hit_objects=objects,
        raw_text="",
        had_utf8_bom=bom,
    )


def _artifact(probability: float = 0.9) -> dict:
    return {
        "schema_version": 1,
        "model_id": "toy-forensic",
        "window_ms": 24_000,
        "stride_ms": 8_000,
        "min_objects": 12,
        "aggregation_top_windows": 1,
        "feature_names": ["file_utf8_bom"],
        "trees": [
            {
                "feature": [0, -2, -2],
                "threshold": [0.5, -2.0, -2.0],
                "left": [1, -1, -1],
                "right": [2, -1, -1],
                "probability": [0.5, 0.1, probability],
            }
        ],
        "calibration": {
            "human_scores": [0.1, 0.2, 0.3],
            "minimum_conformal_p": 0.25,
            "thresholds": {
                "elevated_np_fpr_1pct_delta_5pct": {
                    "supported": True,
                    "threshold": 0.8,
                    "operator": ">",
                },
                "high_np_fpr_0_1pct_delta_5pct": {
                    "supported": True,
                    "threshold": 0.9,
                    "operator": ">",
                },
            },
        },
    }


def test_forensic_allow_list_is_separate_and_fails_closed():
    assert forensic_feature_family("file_utf8_bom") == "serialization_template"
    assert forensic_feature_family("space_head_mod32_16") == "decoder_coordinate_grid"
    assert forensic_feature_family("space_jump_delta_folded_mod32_target_4_8_12_nonzero") == "decoder_coordinate_grid"
    assert forensic_feature_family("timing_sv_epsilon_ratio") == "sv_float_postprocessor"
    assert forensic_feature_family("rhythm_interval_beats_mean") is None
    assert forensic_feature_family("hitsound_nonzero") is None
    assert forensic_feature_family("new_future_feature") is None
    audit = forensic_representation_audit(["file_utf8_bom"])
    assert audit["separate_from_semantic_content"] is True
    assert audit["serialization_fields_used"] is True


def test_forensic_runtime_rejects_semantic_feature_artifact():
    artifact = _artifact()
    artifact["feature_names"] = ["hitsound_nonzero"]
    with pytest.raises(ValueError, match="non-allow-listed"):
        ForensicEnsemble(artifact)


def test_forensic_runtime_reports_source_anchored_evidence_and_strict_threshold():
    result = ForensicEnsemble(_artifact()).analyze(_beatmap())
    assert result["available"] is True
    assert result["score"] == pytest.approx(0.9)
    assert result["human_null_p_value"] == 0.25
    assert result["threshold_flags"]["elevated"] is True
    assert result["threshold_flags"]["high"] is False
    assert result["top_evidence"][0]["feature"] == "file_utf8_bom"
    assert result["source_anchored_positive_evidence"]


def test_forensic_uncalibrated_model_never_becomes_decision_usable():
    artifact = _artifact()
    artifact["calibration"] = {"human_scores": [], "thresholds": {}}
    result = ForensicEnsemble(artifact).analyze(_beatmap())
    assert result["available"] is True
    assert result["calibrated"] is False
    assert result["decision_usable"] is False
