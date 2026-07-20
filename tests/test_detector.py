from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from osu_ai_detector.detector import Detector, DetectorConfig, Verdict
from osu_ai_detector.features import extract_features
from osu_ai_detector.parser import parse_beatmap


def chart(*, creator: str = "human", mode: int = 0, epsilon_points: bool = False) -> str:
    timing = ["0,500,4,2,1,70,1,0"]
    if epsilon_points:
        timing.extend(f"{1000 + i * 500},-133.33333333323336,4,2,-1,70,0,0" for i in range(6))
    objects = [f"{101 + i % 17},{91 + i % 13},{1000 + i * 250},1,0,0:0:0:0:" for i in range(45)]
    return "\n".join([
        "osu file format v14",
        "",
        "[General]",
        f"Mode:{mode}",
        "",
        "[Metadata]",
        "Title:test",
        "Artist:test",
        f"Creator:{creator}",
        "Version:test",
        "Tags:",
        "",
        "[Difficulty]",
        "SliderMultiplier:1.4",
        "",
        "[TimingPoints]",
        *timing,
        "",
        "[HitObjects]",
        *objects,
        "",
    ])


def write(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "test.osu"
    path.write_text(content, encoding="utf-8-sig")
    return path


def test_explicit_disclosure_is_high_confidence(tmp_path: Path) -> None:
    report = Detector().analyze(write(tmp_path, chart(creator="Mapperatorinator")))
    assert report.verdict is Verdict.HIGH_CONFIDENCE_AI
    assert report.evidence[0].key == "explicit_disclosure"


@pytest.mark.parametrize(
    "creator",
    ["not Mapperatorinator", "made without osuT5", "human, not AI-generated", "未使用 Mapperatorinator"],
)
def test_negated_generator_metadata_is_not_a_disclosure(tmp_path: Path, creator: str) -> None:
    report = Detector().analyze(write(tmp_path, chart(creator=creator)))
    assert all(item.key != "explicit_disclosure" for item in report.evidence)
    assert report.decision_trace.get("primary_reason") != "explicit_self_disclosure"


def test_epsilon_sv_signature_is_recognized(tmp_path: Path) -> None:
    report = Detector(content_model_path=tmp_path / "missing-content.json").analyze(
        write(tmp_path, chart(epsilon_points=True))
    )
    assert report.verdict is Verdict.INCONCLUSIVE
    assert any(item.key == "epsilon_sv_signature" for item in report.evidence)
    assert report.counts["sv_epsilon_matches"] == 6
    assert report.analysis_channels["deprecated_exploratory_v0_2"]["would_have_been_high"] is True
    assert report.analysis_channels["deprecated_exploratory_v0_2"]["used_for_final_verdict"] is False


def test_ordinary_small_fixture_is_never_high_confidence(tmp_path: Path) -> None:
    report = Detector(content_model_path=tmp_path / "missing-content.json").analyze(write(tmp_path, chart()))
    # The deliberately repetitive synthetic fixture may cross the p99
    # suspicious threshold, but must never be promoted to a high verdict.
    assert report.verdict in {Verdict.INCONCLUSIVE, Verdict.SUSPICIOUS}
    assert report.decision_trace["statistical_high"] is False


def test_nonstandard_mode_is_unsupported(tmp_path: Path) -> None:
    report = Detector().analyze(write(tmp_path, chart(mode=3)))
    assert report.verdict is Verdict.UNSUPPORTED_MODE


def test_combo3_cgj_is_recorded_but_not_evidence(tmp_path: Path) -> None:
    path = write(tmp_path, chart().replace("[HitObjects]", "[Colours]\n\u034fCombo3 : 1,2,3\n\n[HitObjects]"))
    features = extract_features(parse_beatmap(path))
    report = Detector().analyze(path)
    assert features.values["template_combo3_cgj"] == 1.0
    assert all("combo" not in item.key for item in report.evidence)


def test_v29_fixed_cell_centres_are_an_exact_signature(tmp_path: Path) -> None:
    content = chart().replace(
        "\n".join(f"{101 + i % 17},{91 + i % 13},{1000 + i * 250},1,0,0:0:0:0:" for i in range(45)),
        "\n".join(
            f"{16 + 32 * (i % 15)},{16 + 32 * ((i * 7) % 11)},{1000 + i * 250},1,0,0:0:0:0:"
            for i in range(60)
        ),
    )
    report = Detector(content_model_path=tmp_path / "missing-content.json").analyze(write(tmp_path, content))
    assert report.verdict is Verdict.INCONCLUSIVE
    assert report.decision_trace["exact_signature"] is True
    assert any(item.key == "v29_cell_center_signature" for item in report.evidence)
    assert report.decision_trace["deprecated_v0_2_used_for_final_verdict"] is False


def _content_artifact(path: Path, *, calibrated: bool = True) -> Path:
    artifact = {
        "schema_version": 2,
        "model_id": "test-content-v2",
        "window_ms": 24000,
        "stride_ms": 8000,
        "min_objects": 12,
        "aggregation_top_windows": 1,
        "ngram_dimensions": 1,
        "feature_names": ["object_count"],
        "trees": [{
            "feature": [0, -2, -2],
            "threshold": [30.0, -2.0, -2.0],
            "left": [1, -1, -1],
            "right": [2, -1, -1],
            "probability": [0.5, 0.1, 0.9],
        }],
        "ood_reference": {
            "median": [45.0],
            "robust_scale": [100.0],
            "abstain_distance": 10.0,
        },
        "calibration": {
            "human_scores": [0.1, 0.2, 0.3] if calibrated else [],
            "minimum_conformal_p": 0.25 if calibrated else None,
            "thresholds": {
                "elevated_np_fpr_1pct_delta_5pct": 0.7,
                "high_np_fpr_0_1pct_delta_5pct": 0.85,
            } if calibrated else {},
        },
        "representation_audit": {"serialization_features_used": False},
        "limitations": ["test model"],
    }
    path.write_text(json.dumps(artifact), encoding="utf-8")
    return path


def _forensic_artifact(path: Path, *, calibrated: bool = True, leaf_probability: float = 0.95) -> Path:
    artifact = {
        "schema_version": 1,
        "model_id": "test-revision-forensics-v3",
        "window_ms": 24000,
        "stride_ms": 8000,
        "min_objects": 12,
        "aggregation_top_windows": 1,
        "feature_names": ["file_trailing_colon"],
        "trees": [{
            "feature": [0, -2, -2],
            "threshold": [0.5, -2.0, -2.0],
            "left": [1, -1, -1],
            "right": [2, -1, -1],
            "probability": [0.5, 0.1, leaf_probability],
        }],
        "calibration": {
            "human_scores": [0.1, 0.2, 0.3] if calibrated else [],
            "minimum_conformal_p": 0.25 if calibrated else None,
            "thresholds": {
                "elevated_np_fpr_1pct_delta_5pct": {
                    "supported": True,
                    "threshold": 0.7,
                    "operator": ">",
                },
                "high_np_fpr_0_1pct_delta_5pct": {
                    "supported": True,
                    "threshold": 0.85,
                    "operator": ">",
                },
            } if calibrated else {},
        },
        "representation_audit": {"purpose": "unit-test revision mechanics"},
        "training": {"fixture": True},
        "limitations": ["unit test"],
    }
    path.write_text(json.dumps(artifact), encoding="utf-8")
    return path


def _registry_chart(beatmap_id: int, set_id: int) -> str:
    return chart().replace(
        "Version:test",
        f"Version:test\nBeatmapID:{beatmap_id}\nBeatmapSetID:{set_id}",
    )


def _revision_entry(path: Path, *, beatmap_id: int, set_id: int, positive: bool, label: str) -> dict:
    raw = path.read_bytes()
    return {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "md5": hashlib.md5(raw).hexdigest(),  # nosec - osu revision convention in a test fixture
        "bytes": len(raw),
        "beatmap_id": beatmap_id,
        "beatmapset_id": set_id,
        "label": label,
        "exact_verified_positive": positive,
        "interpretation": "unit-test exact historical revision",
    }


def _revision_registry(path: Path, entries: list[dict], missing: list[dict] | None = None) -> Path:
    path.write_text(
        json.dumps({
            "schema_version": 1,
            "registry_id": "unit-test-public-revisions",
            "source_audit_sha256": "a" * 64,
            "exact_revisions": entries,
            "missing_reported_revisions": missing or [],
        }),
        encoding="utf-8",
    )
    return path


def _fusion_artifact(
    path: Path,
    content_path: Path,
    forensic_path: Path,
    *,
    elevated_threshold: float = 0.5,
    high_threshold: float = 1.0,
    content_hash_override: str | None = None,
) -> Path:
    artifact = {
        "schema_version": "osu-ai-detector.cheap-fusion/v1",
        "model_id": "test-cheap-fusion-v1",
        "channels": ["content_v2", "revision_forensics_v3"],
        "development_human_oof_reference": {
            "content_v2": [0.1, 0.2, 0.3, 0.4],
            "revision_forensics_v3": [0.1, 0.2, 0.3, 0.4],
        },
        "combination": {
            "method": "weighted_sum_tail_surprisal",
            "weights": {"content_v2": 1.0, "revision_forensics_v3": 1.0},
        },
        "base_model_binding": {
            "content_v2": {
                "model_id": "test-content-v2",
                "sha256": content_hash_override or hashlib.sha256(content_path.read_bytes()).hexdigest(),
            },
            "revision_forensics_v3": {
                "model_id": "test-revision-forensics-v3",
                "sha256": hashlib.sha256(forensic_path.read_bytes()).hexdigest(),
            },
        },
        "calibration": {
            "human_scores": [0.1, 0.2, 0.3],
            "minimum_conformal_p": 0.25,
            "thresholds": {
                "elevated_np_fpr_1pct_delta_5pct": {
                    "supported": True,
                    "operator": ">",
                    "threshold": elevated_threshold,
                },
                "high_np_fpr_0_1pct_delta_5pct": {
                    "supported": True,
                    "operator": ">",
                    "threshold": high_threshold,
                },
            },
        },
        "training": {"fixture": True},
        "limitations": ["unit test"],
    }
    path.write_text(json.dumps(artifact), encoding="utf-8")
    return path


def test_missing_content_model_is_explicit_unavailable_and_abstains(tmp_path: Path) -> None:
    report = Detector(content_model_path=tmp_path / "missing.json").analyze(write(tmp_path, chart()))
    content_result = report.analysis_channels["content_v2"]
    assert report.verdict is Verdict.INCONCLUSIVE
    assert content_result["available"] is False
    assert content_result["decision_usable"] is False
    assert "missing" in content_result["reason"]


def test_missing_forensic_model_is_explicit_independent_abstention(tmp_path: Path) -> None:
    report = Detector(
        content_model_path=tmp_path / "missing-content.json",
        forensic_model_path=tmp_path / "missing-forensic.json",
    ).analyze(write(tmp_path, chart()))
    forensic = report.analysis_channels["revision_forensics_v3"]
    assert report.verdict is Verdict.INCONCLUSIVE
    assert forensic["status"] == "unavailable"
    assert forensic["available"] is False
    assert forensic["score"] is None
    assert forensic["decision_usable"] is False
    assert forensic["used_for_final_verdict"] is False
    assert "missing" in forensic["reason"]


def test_uncalibrated_forensic_score_is_visible_but_must_abstain(tmp_path: Path) -> None:
    forensic_model = _forensic_artifact(tmp_path / "forensic.json", calibrated=False)
    report = Detector(
        content_model_path=tmp_path / "missing-content.json",
        forensic_model_path=forensic_model,
    ).analyze(write(tmp_path, chart()))
    forensic = report.analysis_channels["revision_forensics_v3"]
    assert forensic["available"] is True
    assert forensic["status"] == "abstain"
    assert forensic["score"] == 0.95
    assert forensic["calibrated"] is False
    assert forensic["decision_usable"] is False
    assert forensic["threshold_flags"] == {"elevated": False, "high": False}
    assert report.verdict is Verdict.INCONCLUSIVE
    assert report.decision_trace["primary_reason"] == "content_v2_unavailable"


def test_calibrated_forensic_high_is_capped_at_suspicious(tmp_path: Path) -> None:
    forensic_model = _forensic_artifact(tmp_path / "forensic.json")
    report = Detector(
        content_model_path=tmp_path / "missing-content.json",
        forensic_model_path=forensic_model,
    ).analyze(write(tmp_path, chart()))
    forensic = report.analysis_channels["revision_forensics_v3"]
    assert forensic["decision_usable"] is True
    assert forensic["threshold_flags"]["high"] is True
    assert forensic["high_confidence_verdict_allowed"] is False
    assert forensic["used_for_final_verdict"] is True
    assert forensic["channel_role"] == "suspicious_cap"
    assert report.verdict is Verdict.SUSPICIOUS
    assert report.decision_trace["primary_reason"] == "revision_forensics_v3_high_suspicious_cap"
    assert report.decision_trace["primary_channel"] == "revision_forensics_v3"


def test_forensic_high_only_corroborates_existing_content_high(tmp_path: Path) -> None:
    content_model = _content_artifact(tmp_path / "content.json")
    forensic_model = _forensic_artifact(tmp_path / "forensic.json")
    report = Detector(
        content_model_path=content_model,
        forensic_model_path=forensic_model,
    ).analyze(write(tmp_path, chart()))
    forensic = report.analysis_channels["revision_forensics_v3"]
    assert report.verdict is Verdict.HIGH_CONFIDENCE_AI
    assert report.decision_trace["primary_reason"] == "content_v2_high_np_threshold"
    assert report.decision_trace["primary_channel"] == "content_v2"
    assert forensic["channel_role"] == "corroborates_content_v2_high"
    assert forensic["used_for_final_verdict"] is False


def test_calibrated_cheap_fusion_becomes_statistical_primary_high(tmp_path: Path) -> None:
    content_model = _content_artifact(tmp_path / "content.json")
    forensic_model = _forensic_artifact(tmp_path / "forensic.json")
    fusion_model = _fusion_artifact(tmp_path / "fusion.json", content_model, forensic_model)
    report = Detector(
        content_model_path=content_model,
        forensic_model_path=forensic_model,
        fusion_model_path=fusion_model,
        revision_registry_path=tmp_path / "missing-registry.json",
    ).analyze(write(tmp_path, chart()))
    fusion = report.analysis_channels["cheap_fusion_v1"]
    assert report.verdict is Verdict.HIGH_CONFIDENCE_AI
    assert report.decision_trace["primary_reason"] == "cheap_fusion_v1_high_np_threshold"
    assert report.decision_trace["primary_channel"] == "cheap_fusion_v1"
    assert fusion["status"] == "ok"
    assert fusion["decision_usable"] is True
    assert fusion["used_for_final_verdict"] is True
    assert fusion["threshold_flags"]["high"] is True
    assert fusion["whitebox_included"] is False
    assert {row["channel"] for row in fusion["channels"]} == {"content_v2", "revision_forensics_v3"}
    assert all(row["weighted_contribution"] > 0 for row in fusion["channels"])
    assert fusion["observed_base_model_sha256"]["content_v2"] == hashlib.sha256(
        content_model.read_bytes()
    ).hexdigest()
    assert report.analysis_channels["revision_forensics_v3"]["used_via_cheap_fusion"] is True


def test_calibrated_cheap_fusion_elevated_sets_suspicious(tmp_path: Path) -> None:
    content_model = _content_artifact(tmp_path / "content.json")
    forensic_model = _forensic_artifact(tmp_path / "forensic.json")
    fusion_model = _fusion_artifact(
        tmp_path / "fusion.json",
        content_model,
        forensic_model,
        elevated_threshold=1.0,
        high_threshold=2.0,
    )
    report = Detector(
        content_model_path=content_model,
        forensic_model_path=forensic_model,
        fusion_model_path=fusion_model,
        revision_registry_path=tmp_path / "missing-registry.json",
    ).analyze(write(tmp_path, chart()))
    assert report.verdict is Verdict.SUSPICIOUS
    assert report.decision_trace["primary_reason"] == "cheap_fusion_v1_elevated_np_threshold"
    assert report.analysis_channels["cheap_fusion_v1"]["threshold_flags"] == {
        "elevated": True,
        "high": False,
    }


def test_usable_fusion_below_threshold_is_primary_without_forensic_or_content_or_rule(tmp_path: Path) -> None:
    content_model = _content_artifact(tmp_path / "content.json")
    forensic_model = _forensic_artifact(tmp_path / "forensic.json")
    fusion_model = _fusion_artifact(
        tmp_path / "fusion.json",
        content_model,
        forensic_model,
        elevated_threshold=2.0,
        high_threshold=3.0,
    )
    report = Detector(
        content_model_path=content_model,
        forensic_model_path=forensic_model,
        fusion_model_path=fusion_model,
        revision_registry_path=tmp_path / "missing-registry.json",
    ).analyze(write(tmp_path, chart()))
    assert report.verdict is Verdict.INCONCLUSIVE
    assert report.decision_trace["primary_reason"] == "cheap_fusion_v1_below_elevated_threshold"
    assert report.decision_trace["primary_channel"] == "cheap_fusion_v1"
    assert report.analysis_channels["content_v2"]["threshold_flags"]["high"] is True
    assert report.analysis_channels["revision_forensics_v3"]["threshold_flags"]["high"] is True
    assert report.analysis_channels["revision_forensics_v3"]["channel_role"] == "input_to_calibrated_cheap_fusion"


def test_fusion_binding_mismatch_abstains_and_preserves_content_fallback(tmp_path: Path) -> None:
    content_model = _content_artifact(tmp_path / "content.json")
    forensic_model = _forensic_artifact(tmp_path / "forensic.json")
    fusion_model = _fusion_artifact(
        tmp_path / "fusion.json",
        content_model,
        forensic_model,
        content_hash_override="0" * 64,
    )
    report = Detector(
        content_model_path=content_model,
        forensic_model_path=forensic_model,
        fusion_model_path=fusion_model,
        revision_registry_path=tmp_path / "missing-registry.json",
    ).analyze(write(tmp_path, chart()))
    fusion = report.analysis_channels["cheap_fusion_v1"]
    assert fusion["status"] == "abstain"
    assert fusion["decision_usable"] is False
    assert fusion["used_for_final_verdict"] is False
    assert any("hash mismatch" in reason for reason in fusion["abstention_reasons"])
    assert report.verdict is Verdict.HIGH_CONFIDENCE_AI
    assert report.decision_trace["primary_reason"] == "content_v2_high_np_threshold"


def test_explicit_disclosure_remains_prior_to_usable_fusion(tmp_path: Path) -> None:
    content_model = _content_artifact(tmp_path / "content.json")
    forensic_model = _forensic_artifact(tmp_path / "forensic.json")
    fusion_model = _fusion_artifact(tmp_path / "fusion.json", content_model, forensic_model)
    report = Detector(
        content_model_path=content_model,
        forensic_model_path=forensic_model,
        fusion_model_path=fusion_model,
        revision_registry_path=tmp_path / "missing-registry.json",
    ).analyze(write(tmp_path, chart(creator="Mapperatorinator")))
    fusion = report.analysis_channels["cheap_fusion_v1"]
    assert fusion["decision_usable"] is True
    assert fusion["used_for_final_verdict"] is False
    assert report.verdict is Verdict.HIGH_CONFIDENCE_AI
    assert report.decision_trace["primary_reason"] == "explicit_self_disclosure"
    assert report.decision_trace["primary_channel"] == "declaration"


def test_exact_known_public_revision_sets_identity_high_not_statistical_reason(tmp_path: Path) -> None:
    beatmap_id, set_id = 12345, 67890
    map_path = write(tmp_path, _registry_chart(beatmap_id, set_id))
    entry = _revision_entry(
        map_path,
        beatmap_id=beatmap_id,
        set_id=set_id,
        positive=True,
        label="verified_positive",
    )
    registry_path = _revision_registry(tmp_path / "registry.json", [entry])
    content_model = _content_artifact(tmp_path / "content.json")
    forensic_model = _forensic_artifact(tmp_path / "forensic.json")
    fusion_model = _fusion_artifact(tmp_path / "fusion.json", content_model, forensic_model)
    report = Detector(
        content_model_path=content_model,
        forensic_model_path=forensic_model,
        fusion_model_path=fusion_model,
        revision_registry_path=registry_path,
    ).analyze(map_path)
    registry = report.analysis_channels["public_revision_registry"]
    assert report.verdict is Verdict.HIGH_CONFIDENCE_AI
    assert report.decision_trace["primary_reason"] == "known_exact_public_positive_revision"
    assert report.decision_trace["primary_channel"] == "public_revision_registry"
    assert registry["status"] == "exact_verified_public_positive"
    assert registry["known_exact_positive"] is True
    assert registry["used_for_final_verdict"] is True
    assert registry["used_as_statistical_training_label"] is False
    assert registry["observed"]["sha256"] == entry["sha256"]
    assert report.analysis_channels["cheap_fusion_v1"]["decision_usable"] is True
    assert report.analysis_channels["cheap_fusion_v1"]["used_for_final_verdict"] is False


def test_same_beatmap_id_with_different_sha_never_inherits_registry_positive(tmp_path: Path) -> None:
    beatmap_id, set_id = 12345, 67890
    map_path = write(tmp_path, _registry_chart(beatmap_id, set_id))
    entry = _revision_entry(
        map_path,
        beatmap_id=beatmap_id,
        set_id=set_id,
        positive=True,
        label="verified_positive",
    )
    registry_path = _revision_registry(tmp_path / "registry.json", [entry])
    map_path.write_text(_registry_chart(beatmap_id, set_id) + "\n// replacement save\n", encoding="utf-8-sig")
    report = Detector(
        content_model_path=tmp_path / "missing-content.json",
        forensic_model_path=tmp_path / "missing-forensic.json",
        revision_registry_path=registry_path,
    ).analyze(map_path)
    registry = report.analysis_channels["public_revision_registry"]
    assert report.verdict is Verdict.INCONCLUSIVE
    assert registry["status"] == "identity_seen_but_checksum_not_matched"
    assert registry["known_exact_positive"] is False
    assert registry["used_for_final_verdict"] is False
    assert "does not inherit" in registry["reason"]


def test_exact_known_replacement_revision_never_inherits_old_positive(tmp_path: Path) -> None:
    beatmap_id, set_id = 5472000, 2218044
    map_path = write(tmp_path, _registry_chart(beatmap_id, set_id))
    replacement = _revision_entry(
        map_path,
        beatmap_id=beatmap_id,
        set_id=set_id,
        positive=False,
        label="replaced_revision",
    )
    registry_path = _revision_registry(
        tmp_path / "registry.json",
        [replacement],
        missing=[{"beatmap_id": 5315242, "beatmapset_id": set_id, "label": "missing_reported_positive"}],
    )
    report = Detector(
        content_model_path=tmp_path / "missing-content.json",
        forensic_model_path=tmp_path / "missing-forensic.json",
        revision_registry_path=registry_path,
    ).analyze(map_path)
    registry = report.analysis_channels["public_revision_registry"]
    assert report.verdict is Verdict.INCONCLUSIVE
    assert registry["status"] == "exact_context_revision"
    assert registry["exact_match"]["label"] == "replaced_revision"
    assert registry["known_exact_positive"] is False
    assert registry["used_for_final_verdict"] is False


def test_missing_revision_registry_does_not_block_other_primary_channel(tmp_path: Path) -> None:
    content_model = _content_artifact(tmp_path / "content.json")
    report = Detector(
        content_model_path=content_model,
        forensic_model_path=tmp_path / "missing-forensic.json",
        revision_registry_path=tmp_path / "missing-registry.json",
    ).analyze(write(tmp_path, chart()))
    registry = report.analysis_channels["public_revision_registry"]
    assert registry["status"] == "unavailable"
    assert registry["known_exact_positive"] is False
    assert report.verdict is Verdict.HIGH_CONFIDENCE_AI
    assert report.decision_trace["primary_reason"] == "content_v2_high_np_threshold"


def test_calibrated_non_ood_content_model_can_set_primary_verdict(tmp_path: Path) -> None:
    model = _content_artifact(tmp_path / "content.json")
    report = Detector(content_model_path=model).analyze(write(tmp_path, chart()))
    content_result = report.analysis_channels["content_v2"]
    assert content_result["available"] is True
    assert content_result["calibrated"] is True
    assert content_result["ood"]["abstain"] is False
    assert content_result["human_null_p_value"] == 0.25
    assert content_result["windows"]
    assert content_result["top_evidence"]
    assert report.verdict is Verdict.HIGH_CONFIDENCE_AI
    assert report.decision_trace["primary_reason"] == "content_v2_high_np_threshold"


def test_uncalibrated_content_artifact_is_visible_but_cannot_set_verdict(tmp_path: Path) -> None:
    model = _content_artifact(tmp_path / "content.json", calibrated=False)
    artifact = json.loads(model.read_text(encoding="utf-8"))
    artifact["ood_reference"]["abstain_distance"] = None
    model.write_text(json.dumps(artifact), encoding="utf-8")
    report = Detector(content_model_path=model).analyze(write(tmp_path, chart()))
    content_result = report.analysis_channels["content_v2"]
    assert content_result["available"] is True
    assert content_result["calibrated"] is False
    assert content_result["decision_usable"] is False
    assert content_result["ood"]["abstain_distance"] is None
    assert report.verdict is Verdict.INCONCLUSIVE
    assert report.decision_trace["primary_reason"] == "content_v2_not_calibrated_or_no_windows"


def test_detector_config_rejects_unknown_and_invalid_values() -> None:
    try:
        DetectorConfig.from_dict({"does_not_exist": 1})
        raise AssertionError("unknown configuration field was accepted")
    except ValueError as exc:
        assert "does_not_exist" in str(exc)
    try:
        DetectorConfig(v32_even_start=1.2)
        raise AssertionError("invalid ratio was accepted")
    except ValueError as exc:
        assert "v32_even_start" in str(exc)
    try:
        DetectorConfig.from_dict({"template_reliability": 2})
        raise AssertionError("integer value outside a probability range was accepted")
    except ValueError as exc:
        assert "template_reliability" in str(exc)
