from __future__ import annotations

import pytest

from osu_ai_detector.fusion import (
    CheapFusionModel,
    SCHEMA_VERSION,
    TAIL_TIE_BREAK_SCALE,
    tail_surprisal,
    upper_tail_p,
)


def _artifact() -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "model_id": "toy-fusion",
        "channels": ["content_v2", "revision_forensics_v3"],
        "development_human_oof_reference": {
            "content_v2": [0.1, 0.2, 0.3, 0.4],
            "revision_forensics_v3": [0.01, 0.02, 0.03, 0.04],
        },
        "combination": {
            "method": "weighted_sum_tail_surprisal",
            "weights": {"content_v2": 1.0, "revision_forensics_v3": 1.0},
        },
        "base_model_binding": {
            "content_v2": {"model_id": "content", "sha256": "aa"},
            "revision_forensics_v3": {"model_id": "forensic", "sha256": "bb"},
        },
        "calibration": {
            "human_scores": [0.1, 0.2, 0.3, 0.4],
            "minimum_conformal_p": 0.2,
            "thresholds": {
                "elevated_np_fpr_1pct_delta_5pct": {
                    "supported": True,
                    "operator": ">",
                    "threshold": 0.5,
                },
                "high_np_fpr_0_1pct_delta_5pct": {
                    "supported": True,
                    "operator": ">",
                    "threshold": 1.0,
                },
            },
        },
    }


def _channels() -> tuple[dict, dict]:
    return (
        {
            "available": True,
            "model_id": "content",
            "score": 0.9,
            "windows": [{"score": 0.9}],
            "ood": {"abstain": False},
        },
        {
            "available": True,
            "model_id": "forensic",
            "score": 0.9,
            "windows": [{"score": 0.9}],
        },
    )


def test_upper_tail_rank_is_smoothed_and_includes_ties() -> None:
    reference = [0.1, 0.2, 0.2, 0.4]
    assert upper_tail_p(reference, 0.2) == pytest.approx(4 / 5)
    assert upper_tail_p(reference, 0.5) == pytest.approx(1 / 5)


def test_tail_tie_break_orders_scores_only_within_the_same_rank_bin() -> None:
    reference = [0.1, 0.2, 0.3]
    assert upper_tail_p(reference, 0.8) == upper_tail_p(reference, 0.9)
    gap = tail_surprisal(
        reference, 0.9, tie_break_scale=TAIL_TIE_BREAK_SCALE
    ) - tail_surprisal(reference, 0.8, tie_break_scale=TAIL_TIE_BREAK_SCALE)
    assert gap == pytest.approx(TAIL_TIE_BREAK_SCALE * 0.1)
    assert tail_surprisal(
        reference, 0.31, tie_break_scale=TAIL_TIE_BREAK_SCALE
    ) < tail_surprisal(reference, 0.8, tie_break_scale=TAIL_TIE_BREAK_SCALE)


def test_fusion_is_calibrated_and_reports_channel_contributions() -> None:
    model = CheapFusionModel(_artifact())
    content, forensic = _channels()
    result = model.analyze(
        content,
        forensic,
        observed_model_sha256={"content_v2": "aa", "revision_forensics_v3": "bb"},
    )
    assert result["decision_usable"] is True
    assert result["threshold_flags"]["high"] is True
    assert result["human_null_p_value"] == pytest.approx(0.2)
    assert {row["channel"] for row in result["channels"]} == {
        "content_v2",
        "revision_forensics_v3",
    }


def test_fusion_fails_closed_on_base_hash_mismatch() -> None:
    model = CheapFusionModel(_artifact())
    content, forensic = _channels()
    result = model.analyze(
        content,
        forensic,
        observed_model_sha256={"content_v2": "wrong", "revision_forensics_v3": "bb"},
    )
    assert result["status"] == "abstain"
    assert result["decision_usable"] is False
    assert any("hash mismatch" in reason for reason in result["abstention_reasons"])


def test_fusion_abstains_when_content_representation_is_ood() -> None:
    model = CheapFusionModel(_artifact())
    content, forensic = _channels()
    content["ood"]["abstain"] = True
    result = model.analyze(
        content,
        forensic,
        observed_model_sha256={"content_v2": "aa", "revision_forensics_v3": "bb"},
    )
    assert result["decision_usable"] is False
    assert any("outside" in reason for reason in result["abstention_reasons"])


def test_unknown_threshold_operator_is_not_used() -> None:
    artifact = _artifact()
    artifact["calibration"]["thresholds"]["high_np_fpr_0_1pct_delta_5pct"]["operator"] = ">="
    model = CheapFusionModel(artifact)
    content, forensic = _channels()
    result = model.analyze(
        content,
        forensic,
        observed_model_sha256={"content_v2": "aa", "revision_forensics_v3": "bb"},
    )
    assert result["calibrated"] is False
    assert result["threshold_flags"]["high"] is False
