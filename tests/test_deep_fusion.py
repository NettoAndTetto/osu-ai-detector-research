from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import calibrate_deep_fusion_detector as calibrator  # noqa: E402
import train_deep_fusion_detector as trainer  # noqa: E402
from osu_ai_detector.deep_fusion import (  # noqa: E402
    CHANNELS,
    SCHEMA_VERSION,
    DeepFusionModel,
    combine_surprisals,
    tail_surprisal,
    weighted_upper_tail_p,
)
from osu_ai_detector.detector import Detector  # noqa: E402
from osu_ai_detector.corpus_integrity import canonical_lineage_sha256  # noqa: E402
from osu_ai_detector.whitebox import SCHEMA_VERSION as WHITEBOX_RESULT_SCHEMA  # noqa: E402
from osu_ai_detector.whitebox_model import (  # noqa: E402
    BASE_FEATURE_NAMES,
    CHECKPOINT_IDENTITY_SCHEMA_VERSION,
    EXPANDED_FEATURE_NAMES,
    MODEL_SCHEMA_VERSION as WHITEBOX_MODEL_SCHEMA,
    WhiteboxDiscriminator,
    checkpoint_identities_sha256,
    checkpoint_identity_sha256,
    checkpoint_settings_sha256,
)


def _artifact() -> dict:
    reference = {
        "scores": [0.1, 0.2, 0.3, 0.4],
        "weights": [0.5, 0.5, 0.5, 0.5],
        "smoothing_mass": 1.0,
        "maps": 4,
        "independent_groups": 2,
        "weighting": "fixture",
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "model_id": "deep-fixture",
        "channels": list(CHANNELS),
        "development_human_oof_reference": {
            "cheap_fusion_v1": dict(reference),
            "whitebox_discriminator_v1": dict(reference),
        },
        "combination": {
            "method": "weighted_sum_tail_surprisal",
            "weights": {"cheap_fusion_v1": 1.0, "whitebox_discriminator_v1": 1.0},
        },
        "base_model_binding": {
            "cheap_fusion_v1": {"model_id": "cheap-fixture", "sha256": "a" * 64},
            "whitebox_discriminator_v1": {
                "model_id": "whitebox-fixture",
                "sha256": "b" * 64,
            },
        },
        "calibration": {
            "status": "available",
            "human_scores": [0.1, 0.2, 0.3, 0.4],
            "minimum_conformal_p": 0.2,
            "thresholds": {
                "elevated_np_fpr_1pct_delta_5pct": {
                    "supported": True,
                    "operator": ">",
                    "threshold": 0.3,
                    "target_fpr": 0.01,
                    "delta": 0.05,
                },
                "high_np_fpr_0_1pct_delta_5pct": {
                    "supported": True,
                    "operator": ">",
                    "threshold": 0.4,
                    "target_fpr": 0.001,
                    "delta": 0.05,
                },
            },
        },
        "limitations": ["fixture limitation"],
    }


def _base_results() -> tuple[dict, dict]:
    cheap = {
        "model_id": "cheap-fixture",
        "available": True,
        "status": "ok",
        "decision_usable": True,
        "calibrated": True,
        "score": 0.9,
    }
    whitebox = {
        "model_id": "whitebox-fixture",
        "available": True,
        "status": "ok",
        "uncalibrated": False,
        "aggregate": {"ranking_score": 0.9},
        "calibration": {"calibrated": True},
    }
    return cheap, whitebox


def _hashes() -> dict[str, str]:
    return {"cheap_fusion_v1": "a" * 64, "whitebox_discriminator_v1": "b" * 64}


def test_weighted_upper_tail_is_smoothed_group_balanced_and_includes_ties() -> None:
    scores = [0.1, 0.2, 0.2, 0.4]
    weights = [0.5, 0.25, 0.75, 0.5]
    # At score .2, both tied rows and .4 are in the upper tail: mass 1.5.
    assert weighted_upper_tail_p(scores, weights, 0.2) == pytest.approx((1 + 1.5) / 3)
    assert weighted_upper_tail_p(scores, weights, 0.5) == pytest.approx(1 / 3)


def test_runtime_reports_auditable_contributions_and_independent_calibration() -> None:
    result = DeepFusionModel(_artifact()).analyze(
        *_base_results(), observed_model_sha256=_hashes()
    )
    assert result["status"] == "ok"
    assert result["decision_usable"] is True
    assert result["calibrated"] is True
    assert result["threshold_flags"] == {"elevated": True, "high": True}
    assert result["human_null_p_value"] == pytest.approx(0.2)
    assert [row["channel"] for row in result["channels"]] == list(CHANNELS)
    assert math.fsum(row["weighted_contribution"] for row in result["channels"]) == pytest.approx(
        result["score"]
    )
    assert all(row["base_calibrated"] for row in result["channels"])
    assert result["limitations"] == ["fixture limitation"]


def test_runtime_requires_observed_exact_hashes_and_calibrated_bases() -> None:
    model = DeepFusionModel(_artifact())
    cheap, whitebox = _base_results()
    missing_hash = model.analyze(cheap, whitebox, observed_model_sha256={})
    assert missing_hash["status"] == "abstain"
    assert missing_hash["score"] is None
    assert sum("hash mismatch" in reason for reason in missing_hash["abstention_reasons"]) == 2

    cheap["calibrated"] = False
    cheap["decision_usable"] = False
    uncalibrated = model.analyze(cheap, whitebox, observed_model_sha256=_hashes())
    assert uncalibrated["decision_usable"] is False
    assert any("not calibrated" in reason for reason in uncalibrated["abstention_reasons"])


def test_deep_fusion_inherits_whitebox_checkpoint_protocol_abstention() -> None:
    settings = {
        checkpoint: {
            "temperature": 0.9,
            "top_p": 0.9,
            "schema_version": WHITEBOX_RESULT_SCHEMA,
        }
        for checkpoint in ("v30", "v32")
    }
    identities = {}
    for checkpoint in ("v30", "v32"):
        content_digest = hashlib.sha256(checkpoint.encode()).hexdigest()
        identity = {
            "schema_version": CHECKPOINT_IDENTITY_SCHEMA_VERSION,
            "status": "ok",
            "checkpoint": checkpoint,
            "source_kind": "huggingface_cache_snapshot",
            "repo_id": f"fixture/{checkpoint}",
            "resolved_revision": "fixture-revision",
            "resolved_snapshot_sha256": content_digest,
            "resolved_model_weights_sha256": content_digest,
            "resolved_tokenizer_sha256": content_digest,
        }
        identity["identity_sha256"] = checkpoint_identity_sha256(identity)
        identities[checkpoint] = identity
    whitebox_artifact = {
        "schema_version": WHITEBOX_MODEL_SCHEMA,
        "model_id": "whitebox-fixture",
        "feature_names": list(BASE_FEATURE_NAMES),
        "expanded_feature_names": list(EXPANDED_FEATURE_NAMES),
        "imputation": {"strategy": "median", "values": [0.0] * len(BASE_FEATURE_NAMES)},
        "scaler": {
            "center": [0.0] * len(EXPANDED_FEATURE_NAMES),
            "scale": [1.0] * len(EXPANDED_FEATURE_NAMES),
        },
        "weights": [0.0] * len(EXPANDED_FEATURE_NAMES),
        "intercept": 0.0,
        "aggregation": {"method": "mean_top_k_windows", "top_k": 2},
        "calibration": {
            "status": "available",
            "human_scores": [0.1, 0.2, 0.8],
            "thresholds": {"review": 0.4},
            "required_checkpoints": ["v30", "v32"],
            "required_checkpoint_settings": settings,
            "required_checkpoint_identities": identities,
        },
    }
    incomplete_result = {
        "schema_version": WHITEBOX_RESULT_SCHEMA,
        "status": "ok",
        "settings": {"temperature": 0.9, "top_p": 0.9},
        "checkpoints": [{
            "checkpoint": "v30",
            "config_name": "v30",
            "status": "ok",
            "checkpoint_identity": identities["v30"],
            "windows": [{
                "window_index": 0,
                "scored_interval_start_ms": 1000,
                "scored_interval_end_ms": 2000,
                "token_count": 10,
                "families": {},
            }],
        }],
    }
    whitebox = WhiteboxDiscriminator(whitebox_artifact).score(incomplete_result)
    assert whitebox["status"] == "abstain"
    assert whitebox["calibration_protocol_audit"]["missing_checkpoints"] == ["v32"]

    cheap, _ = _base_results()
    deep = DeepFusionModel(_artifact()).analyze(
        cheap,
        whitebox,
        observed_model_sha256=_hashes(),
    )
    assert deep["status"] == "abstain"
    assert deep["decision_usable"] is False
    assert deep["score"] is None
    assert any("whitebox_discriminator_v1" in reason for reason in deep["abstention_reasons"])


def test_deep_calibration_requires_exact_whitebox_settings_and_identity_lineage() -> None:
    checkpoints = ["v30", "v32"]
    settings = {
        checkpoint: {
            "temperature": 0.9,
            "top_p": 0.9,
            "schema_version": WHITEBOX_RESULT_SCHEMA,
        }
        for checkpoint in checkpoints
    }
    identities = {}
    for checkpoint in checkpoints:
        content_digest = hashlib.sha256(f"lineage:{checkpoint}".encode()).hexdigest()
        identity = {
            "schema_version": CHECKPOINT_IDENTITY_SCHEMA_VERSION,
            "status": "ok",
            "checkpoint": checkpoint,
            "source_kind": "huggingface_cache_snapshot",
            "repo_id": f"fixture/{checkpoint}",
            "resolved_revision": "3" * 40,
            "resolved_snapshot_sha256": content_digest,
            "resolved_model_weights_sha256": content_digest,
            "resolved_tokenizer_sha256": content_digest,
        }
        identity["identity_sha256"] = checkpoint_identity_sha256(identity)
        identities[checkpoint] = identity
    protocol = {
        "required_checkpoints": checkpoints,
        "required_checkpoint_settings": settings,
        "required_checkpoint_settings_sha256": checkpoint_settings_sha256(settings),
        "required_checkpoint_identities": identities,
        "required_checkpoint_identities_sha256": checkpoint_identities_sha256(identities),
    }
    artifact = {"calibration": json.loads(json.dumps(protocol))}
    report = json.loads(json.dumps(protocol))

    audit = calibrator.audit_whitebox_calibration_protocol(report, artifact)
    assert audit["required_checkpoints"] == checkpoints
    assert audit["report_artifact_exact"] is True

    report["required_checkpoint_identities"]["v32"]["repo_id"] = "fixture/changed"
    with pytest.raises(ValueError, match="does not reconcile"):
        calibrator.audit_whitebox_calibration_protocol(report, artifact)


def test_detector_post_audio_integration_rehashes_both_bound_artifacts(tmp_path: Path) -> None:
    cheap_path = tmp_path / "cheap.json"
    whitebox_path = tmp_path / "whitebox.json"
    cheap_path.write_text('{"fixture":"cheap"}', encoding="utf-8")
    whitebox_path.write_text('{"fixture":"whitebox"}', encoding="utf-8")
    artifact = _artifact()
    artifact["base_model_binding"]["cheap_fusion_v1"]["sha256"] = hashlib.sha256(
        cheap_path.read_bytes()
    ).hexdigest()
    artifact["base_model_binding"]["whitebox_discriminator_v1"]["sha256"] = hashlib.sha256(
        whitebox_path.read_bytes()
    ).hexdigest()
    deep_path = tmp_path / "deep.json"
    deep_path.write_text(json.dumps(artifact), encoding="utf-8")
    detector = Detector(
        content_model_enabled=False,
        forensic_model_enabled=False,
        revision_registry_enabled=False,
        fusion_model_path=cheap_path,
        fusion_model_enabled=False,
        deep_fusion_model_path=deep_path,
        deep_fusion_model_enabled=True,
    )
    result = detector.analyze_deep_fusion(
        *_base_results(), whitebox_model_path=whitebox_path
    )
    assert result["status"] == "ok"
    assert result["decision_usable"] is True
    assert result["independent_deep_conclusion"] == "high_confidence_ai"
    assert result["eligible_for_frozen_verdict_policy"] is True
    assert result["used_for_final_verdict"] is False


def test_runtime_uses_strict_np_operator_and_equality_does_not_trigger() -> None:
    artifact = _artifact()
    reference = artifact["development_human_oof_reference"]
    surprisals = {
        channel: tail_surprisal(
            reference[channel]["scores"],
            reference[channel]["weights"],
            0.9,
            smoothing_mass=1.0,
        )
        for channel in CHANNELS
    }
    score, _ = combine_surprisals(surprisals, artifact["combination"]["weights"], artifact["combination"]["method"])
    artifact["calibration"]["thresholds"]["high_np_fpr_0_1pct_delta_5pct"]["threshold"] = score
    result = DeepFusionModel(artifact).analyze(
        *_base_results(), observed_model_sha256=_hashes()
    )
    assert result["threshold_flags"]["high"] is False

    artifact["calibration"]["thresholds"]["high_np_fpr_0_1pct_delta_5pct"]["operator"] = ">="
    unsupported = DeepFusionModel(artifact).analyze(
        *_base_results(), observed_model_sha256=_hashes()
    )
    assert unsupported["status"] == "abstain"
    assert unsupported["decision_usable"] is False


def test_artifact_rejects_missing_binding_and_unreconciled_reference_mass() -> None:
    artifact = _artifact()
    artifact["base_model_binding"]["cheap_fusion_v1"]["sha256"] = "short"
    with pytest.raises(ValueError, match="invalid SHA-256"):
        DeepFusionModel(artifact)

    artifact = _artifact()
    artifact["development_human_oof_reference"]["cheap_fusion_v1"]["weights"][0] = 1.0
    with pytest.raises(ValueError, match="reconcile"):
        DeepFusionModel(artifact)


def _aligned_rows() -> tuple[dict, dict, set[int], set[int]]:
    cheap, whitebox = {}, {}
    for group in (1, 2, 3):
        for label in (0, 1):
            digest = hashlib.sha256(f"{group}:{label}".encode()).hexdigest()
            provenance = None
            lineage_sha = None
            if label:
                provenance = {
                    "schema_version": 1,
                    "kind": "generation",
                    "manifest": {
                        "path": f"data/manifests/fixture-{group}.json",
                        "sha256": hashlib.sha256(f"manifest:{group}".encode()).hexdigest(),
                        "schema_version": 2,
                        "split": "development",
                    },
                    "record": {"set_id": group, "seed": 101},
                    "artifacts": {"output": {"sha256": digest}},
                }
                lineage_sha = canonical_lineage_sha256(provenance)
            cheap_identity = (digest, label, group, None)
            whitebox_identity = (digest, label, group, (1000, 2000))
            cheap[cheap_identity] = {
                "score": group / 10 + label / 2,
                "generator": "raw_generated" if label else "human",
                "path": f"data/development/{group}/{digest}.osu",
                "report_index": len(cheap),
                "generation_lineage_sha256": lineage_sha,
            }
            whitebox[whitebox_identity] = {
                "score": group / 20 + label / 2,
                "checkpoints": ["v30"],
                "window_count": 1,
                "report_index": len(whitebox),
                "generation_lineage_sha256": lineage_sha,
                "generation_provenance": provenance,
            }
    return cheap, whitebox, {1, 2, 3}, {4}


def test_training_alignment_is_full_outer_and_source_split_strict() -> None:
    cheap, whitebox, development, heldout = _aligned_rows()
    rows, audit = trainer.align_development_rows(cheap, whitebox, development, heldout)
    assert len(rows) == 6
    assert audit["source_group_coverage_complete"] is True
    assert audit["cheap_only_charts"] == audit["whitebox_only_charts"] == 0
    assert "generation_lineage_sha256" in audit["cross_channel_identity"]
    assert audit["generated_lineage_cross_channel_match"] is True

    removed = dict(whitebox)
    removed.pop(next(identity for identity in removed if identity[1] == 1))
    with pytest.raises(ValueError, match="projected chart coverage differs"):
        trainer.align_development_rows(cheap, removed, development, heldout)

    # A frozen cheap report may contain a strictly balanced human-reference
    # superset of the score-independent white-box cohort.  Only this exact
    # asymmetric case is projected; it is recorded explicitly in the audit.
    cheap_human_superset = dict(cheap)
    for group in development:
        digest = hashlib.sha256(f"extra-human:{group}".encode()).hexdigest()
        cheap_human_superset[(digest, 0, group, None)] = {
            "score": 0.15,
            "generator": "human",
            "path": f"data/development/{group}/{digest}.osu",
            "report_index": 200 + group,
        }
    projected, superset_audit = trainer.align_development_rows(
        cheap_human_superset, whitebox, development, heldout
    )
    assert len(projected) == 6
    assert superset_audit["cheap_balanced_human_superset_projection"] == {
        "excluded_charts": 3,
        "source_groups": [1, 2, 3],
        "rows_per_source_group": 1,
        "all_excluded_rows_are_human": True,
        "selection_is_score_independent": True,
    }

    extra_identity, extra_row = next(
        (key, value) for key, value in cheap_human_superset.items() if key not in cheap
    )
    unbalanced = dict(cheap)
    unbalanced[extra_identity] = extra_row
    with pytest.raises(ValueError, match="projected chart coverage differs"):
        trainer.align_development_rows(unbalanced, whitebox, development, heldout)

    # Legitimate legacy/development-report supersets are explicitly projected
    # away and listed; they are not silently inner-joined.
    extra_digest = hashlib.sha256(b"99:0").hexdigest()
    cheap_extra, whitebox_extra = dict(cheap), dict(whitebox)
    cheap_extra[(extra_digest, 0, 99, None)] = {
        "score": 0.2,
        "generator": "human",
        "path": "data/human_v2/development/99/map.osu",
        "report_index": 99,
    }
    whitebox_extra[(extra_digest, 0, 99, (1000, 2000))] = {
        "score": 0.3,
        "checkpoints": ["v30"],
        "window_count": 1,
        "report_index": 99,
    }
    projected, projected_audit = trainer.align_development_rows(
        cheap_extra, whitebox_extra, development, heldout
    )
    assert len(projected) == 6
    assert projected_audit["cheap_input_projection"]["excluded_source_groups"] == [99]
    assert projected_audit["whitebox_input_projection"]["excluded_source_groups"] == [99]

    # Heldout rows fail rather than being treated as harmless extras.
    heldout_digest = hashlib.sha256(b"4:0").hexdigest()
    cheap_extra[(heldout_digest, 0, 4, None)] = {
        "score": 0.2,
        "generator": "human",
        "path": "data/heldout/4/map.osu",
        "report_index": 100,
    }
    with pytest.raises(ValueError, match="heldout"):
        trainer.align_development_rows(cheap_extra, whitebox_extra, development, heldout)


def test_training_alignment_rejects_same_chart_with_different_generation_lineage() -> None:
    cheap, whitebox, development, heldout = _aligned_rows()
    positive_identity = next(identity for identity in whitebox if identity[1] == 1)
    whitebox[positive_identity]["generation_lineage_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="lineage differs"):
        trainer.align_development_rows(cheap, whitebox, development, heldout)


def test_whitebox_intervals_are_audited_and_prefrozen_top_k_aggregated_per_chart() -> None:
    cheap, whitebox, development, heldout = _aligned_rows()
    first_identity = next(identity for identity in whitebox if identity[1] == 0)
    digest, label, group, _ = first_identity
    full_cheap_identity = next(
        identity
        for identity in cheap
        if identity[:3] == (digest, label, group) and identity[3] is None
    )
    cheap[(digest, label, group, (1000, 2000))] = {
        **cheap[full_cheap_identity],
        "score": 0.99,
        "generator": "human_paired_window",
        "report_index": 499,
    }
    whitebox[first_identity]["score"] = 0.2
    whitebox[(digest, label, group, (2000, 3000))] = {
        "score": 0.8,
        "checkpoints": ["v31"],
        "window_count": 1,
        "report_index": 500,
        "generation_lineage_sha256": whitebox[first_identity].get("generation_lineage_sha256"),
        "generation_provenance": whitebox[first_identity].get("generation_provenance"),
    }
    rows, audit = trainer.align_development_rows(cheap, whitebox, development, heldout)
    row = next(item for item in rows if item["sha256"] == digest)
    assert row["cheap_fusion_v1"] == cheap[full_cheap_identity]["score"]
    assert [item["selected_as_deployment_full_map_score"] for item in row["cheap_chart_rows"]] == [
        True,
        False,
    ]
    assert row["whitebox_discriminator_v1"] == pytest.approx(0.5)
    aggregation = row["whitebox_chart_aggregation"]
    assert aggregation["method"] == trainer.WHITEBOX_INTERVAL_AGGREGATION
    assert aggregation["top_k"] == 2
    assert aggregation["interval_prediction_count"] == 2
    assert [item["interval_ms"] for item in aggregation["interval_predictions"]] == [
        [1000, 2000],
        [2000, 3000],
    ]
    assert audit["whitebox_interval_predictions_aggregated"] == 7


def test_whitebox_production_report_schema_accepts_human_development_only(tmp_path: Path) -> None:
    digest = hashlib.sha256(b"human-development-chart").hexdigest()
    report = {
        "status": "development_oof_only_not_calibration",
        "selected_C": 0.3,
        "map_predictions": [
            {
                "candidate_key": f"{digest}@1000:2000",
                "chart_sha256": digest,
                "interval_ms": [1000, 2000],
                "source_beatmapset_id": "101",
                "label": 0,
                "label_name": "human_development",
                "ranking_score": 0.25,
                "window_count": 2,
                "checkpoints": ["v30", "v31"],
            }
        ],
    }
    report_path = tmp_path / "whitebox-oof.json"
    model_path = tmp_path / "whitebox-model.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    model_path.write_text(
        json.dumps(
            {
                "schema_version": trainer.WHITEBOX_SCHEMA_VERSION,
                "model_id": "production-schema-fixture",
                "training": {"selected_C": 0.3},
                "oof_report": report,
            }
        ),
        encoding="utf-8",
    )
    rows, _, audit = trainer.load_whitebox_oof(report_path, model_path)
    assert len(rows) == 1
    assert next(iter(rows.values()))["label_name"] == "human_development"
    assert audit["report_exactly_embedded_in_model"] is True

    report["map_predictions"][0]["label_name"] = "human_calibration"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    model_path.write_text(
        json.dumps(
            {
                "schema_version": trainer.WHITEBOX_SCHEMA_VERSION,
                "model_id": "production-schema-fixture",
                "training": {"selected_C": 0.3},
                "oof_report": report,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="forbidden/non-development"):
        trainer.load_whitebox_oof(report_path, model_path)


def test_production_schema_projects_cheap_superset_then_aligns_chart_level_whitebox_intervals(
    tmp_path: Path,
) -> None:
    cheap_model_path = tmp_path / "cheap-model.json"
    cheap_report_path = tmp_path / "cheap-report.json"
    references = {
        "content_v2": [0.1, 0.2, 0.3, 0.4],
        "revision_forensics_v3": [0.01, 0.02, 0.03, 0.04],
    }
    cheap_artifact = {
        "schema_version": trainer.CHEAP_SCHEMA_VERSION,
        "model_id": "cheap-production-schema-fixture",
        "development_human_oof_reference": references,
        "combination": {
            "method": "weighted_sum_tail_surprisal",
            "weights": {"content_v2": 1.0, "revision_forensics_v3": 1.0},
        },
        "calibration": {"human_scores": [], "thresholds": {}},
    }
    cheap_model_path.write_text(json.dumps(cheap_artifact), encoding="utf-8")
    cheap_rows = []
    chart_identities = []
    locked_lineages = {}
    lineage_by_identity = {}
    for group in (1, 2, 3):
        for label in (0, 1):
            digest = hashlib.sha256(f"production:{group}:{label}".encode()).hexdigest()
            lineage_sha = None
            if label:
                provenance = {
                    "schema_version": 1,
                    "kind": "generation",
                    "manifest": {
                        "path": f"data/manifests/production-{group}.json",
                        "sha256": hashlib.sha256(f"production-manifest:{group}".encode()).hexdigest(),
                        "schema_version": 2,
                        "split": "development",
                    },
                    "record": {"set_id": group, "seed": 101},
                    "artifacts": {"output": {"sha256": digest}},
                }
                lineage_sha = canonical_lineage_sha256(provenance)
                locked_lineages[lineage_sha] = provenance
                lineage_by_identity[(digest, label, group)] = (lineage_sha, provenance)
            channel_scores = {
                "content_v2": 0.15 + 0.02 * group + 0.6 * label,
                "revision_forensics_v3": 0.015 + 0.002 * group + 0.06 * label,
            }
            cheap_rows.append(
                {
                    "sha256": digest,
                    "label": label,
                    "group": str(group),
                    "interval_ms": None,
                    "generator": "v30_raw" if label else "human_development",
                    "path": f"data/development/{group}/{digest}.osu",
                    "generation_lineage_sha256": lineage_sha,
                    **channel_scores,
                }
            )
            chart_identities.append((digest, label, group))
    # This is the legitimate report-superset row that the old protocol
    # incorrectly required the white-box corpus to contain.
    extra_digest = hashlib.sha256(b"legacy-extra-human").hexdigest()
    cheap_rows.append(
        {
            "sha256": extra_digest,
            "label": 0,
            "group": "999",
            "interval_ms": None,
            "generator": "human_development",
            "path": "data/human_v2/development/999/map.osu",
            "content_v2": 0.2,
            "revision_forensics_v3": 0.02,
        }
    )
    cheap_oof = []
    for row in cheap_rows:
        surprisals = {
            channel: trainer.cheap_tail_surprisal(references[channel], row[channel])
            for channel in ("content_v2", "revision_forensics_v3")
        }
        score, _ = trainer.combine_cheap_surprisals(
            surprisals,
            {"content_v2": 1.0, "revision_forensics_v3": 1.0},
            "weighted_sum_tail_surprisal",
        )
        cheap_oof.append(score)
    cheap_report = {
        "schema_version": 1,
        "model_sha256": hashlib.sha256(cheap_model_path.read_bytes()).hexdigest(),
        "selected": {
            "method": "weighted_sum_tail_surprisal",
            "weights": {"content_v2": 1.0, "revision_forensics_v3": 1.0},
            "oof_scores": cheap_oof,
        },
        "rows": cheap_rows,
    }
    cheap_report_path.write_text(json.dumps(cheap_report), encoding="utf-8")

    whitebox_predictions = []
    for digest, label, group in chart_identities:
        intervals = ((1000, 2000), (2000, 3000)) if label == 0 else ((1000, 2000),)
        for interval_index, (start, end) in enumerate(intervals):
            lineage_sha, provenance = lineage_by_identity.get(
                (digest, label, group), (None, None)
            )
            whitebox_predictions.append(
                {
                    "candidate_key": f"{digest}@{start}:{end}",
                    "chart_sha256": digest,
                    "interval_ms": [start, end],
                    "source_beatmapset_id": str(group),
                    "label": label,
                    "label_name": "human_development" if label == 0 else "generated",
                    "ranking_score": 0.2 + 0.1 * interval_index + 0.6 * label,
                    "window_count": 2,
                    "checkpoints": ["v30", "v31"],
                    "generation_lineage_sha256": lineage_sha,
                    "generation_lineage_sha256s": [lineage_sha] if lineage_sha else [],
                    "generation_provenance": provenance,
                }
            )
    whitebox_report = {
        "status": "development_oof_only_not_calibration",
        "selected_C": 0.3,
        "map_predictions": whitebox_predictions,
    }
    whitebox_report_path = tmp_path / "whitebox-report.json"
    whitebox_model_path = tmp_path / "whitebox-model.json"
    whitebox_report_path.write_text(json.dumps(whitebox_report), encoding="utf-8")
    whitebox_model_path.write_text(
        json.dumps(
            {
                "schema_version": trainer.WHITEBOX_SCHEMA_VERSION,
                "model_id": "whitebox-production-schema-fixture",
                "training": {
                    "selected_C": 0.3,
                    "corpus_audit": {
                        "generation_corpus_lock": {"sha256": "f" * 64},
                        "generation_lineage_ledger": locked_lineages,
                    },
                },
                "oof_report": whitebox_report,
            }
        ),
        encoding="utf-8",
    )

    corpus_lock = {"lineages": locked_lineages}
    lock_audit = {"sha256": "f" * 64}
    loaded_cheap, _, _ = trainer.load_cheap_oof(
        cheap_report_path, cheap_model_path, corpus_lock
    )
    loaded_whitebox, _, _ = trainer.load_whitebox_oof(
        whitebox_report_path, whitebox_model_path, corpus_lock, lock_audit
    )
    rows, audit = trainer.align_development_rows(
        loaded_cheap, loaded_whitebox, {1, 2, 3}, {4}
    )
    assert len(rows) == 6
    assert audit["cheap_input_projection"]["input_rows"] == 7
    assert audit["cheap_input_projection"]["excluded_source_groups"] == [999]
    assert audit["whitebox_input_projection"]["excluded_rows"] == 0
    assert audit["common_charts"] == 6
    human = next(row for row in rows if row["source_beatmapset_id"] == 1 and row["label"] == 0)
    assert human["whitebox_chart_aggregation"]["interval_prediction_count"] == 2
    assert human["whitebox_discriminator_v1"] == pytest.approx(0.25)


def test_group_balanced_references_give_each_source_one_unit_mass() -> None:
    rows = [
        {"label": 0, "source_beatmapset_id": 1, "sha256": "a", **{channel: 0.1 for channel in CHANNELS}},
        {"label": 0, "source_beatmapset_id": 1, "sha256": "b", **{channel: 0.2 for channel in CHANNELS}},
        {"label": 0, "source_beatmapset_id": 2, "sha256": "c", **{channel: 0.3 for channel in CHANNELS}},
    ]
    references = trainer.make_references(rows)
    for reference in references.values():
        assert reference["weights"] == [0.5, 0.5, 1.0]
        assert sum(reference["weights"]) == pytest.approx(2.0)
        assert reference["independent_groups"] == 2


def test_calibration_manifests_require_audio_to_bind_exact_source_revision(tmp_path: Path) -> None:
    chart_sha = "c" * 64
    human_path = tmp_path / "human.json"
    human_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "records": [
                    {
                        "set_id": 10,
                        "beatmap_id": 20,
                        "sha256": chart_sha,
                        "split": "calibration",
                        "status": "verified",
                        "path": "data/human_v2/calibration/10/20.osu",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    identities, human_audit = calibrator.load_human_manifest(human_path, 1)
    audio_path = tmp_path / "audio.json"
    audio = {
        "schema_version": 1,
        "source_split": "calibration",
        "source_manifest_sha256": human_audit["sha256"],
        "records": [
            {
                "set_id": 10,
                "beatmap_id": 20,
                "split": "calibration",
                "status": "verified",
                "expected_chart_sha256": chart_sha,
                "chart": {"sha256": chart_sha},
                "audio": {"sha256": "d" * 64},
            }
        ],
    }
    audio_path.write_text(json.dumps(audio), encoding="utf-8")
    audio_rows, audio_audit = calibrator.load_audio_manifest(
        audio_path, human_audit["sha256"], set(identities)
    )
    assert set(audio_rows) == set(identities)
    assert audio_audit["source_manifest_sha256"] == human_audit["sha256"]

    audio["source_manifest_sha256"] = "e" * 64
    audio_path.write_text(json.dumps(audio), encoding="utf-8")
    with pytest.raises(ValueError, match="not bound"):
        calibrator.load_audio_manifest(audio_path, human_audit["sha256"], set(identities))

def test_frozen_cheap_oof_set_group_decodes_to_source_set_id() -> None:
    identity = trainer._identity("a" * 64, 1, "set:19225", None, "cheap row")
    assert identity[2] == 19225
    with pytest.raises(ValueError, match="invalid set"):
        trainer._identity("a" * 64, 1, "set:not-a-number", None, "cheap row")
