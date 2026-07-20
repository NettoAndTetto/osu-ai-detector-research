from __future__ import annotations

import json
import hashlib
import math
import copy
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import train_whitebox_detector as trainer  # noqa: E402
from osu_ai_detector.whitebox_model import (  # noqa: E402
    BASE_FEATURE_NAMES,
    CHECKPOINT_IDENTITY_SCHEMA_VERSION,
    EXPANDED_FEATURE_NAMES,
    MODEL_SCHEMA_VERSION,
    WhiteboxDiscriminator,
    candidate_map_key,
    canonical_checkpoint_settings,
    checkpoint_identities_sha256,
    checkpoint_identity_sha256,
    checkpoint_settings_sha256,
    flatten_whitebox_result,
    representation_audit,
)
from osu_ai_detector.whitebox import SCHEMA_VERSION as WHITEBOX_SCHEMA_VERSION  # noqa: E402
from osu_ai_detector.whitebox_protocol import (  # noqa: E402
    CANDIDATE_SELECTION_METHOD,
    CANDIDATE_SELECTION_SCHEMA_VERSION,
    SELECTION_POLICY_METHOD,
    SELECTION_POLICY_SCHEMA_VERSION,
    derive_search_protocol,
    search_protocol_sha256,
)
from osu_ai_detector.generation_provenance import (  # noqa: E402
    create_corpus_lock,
    load_generation_entries,
    write_corpus_lock,
)
from scripts.extract_whitebox_corpus import _generation_samples  # noqa: E402


def _summary(value: float, count: int) -> dict[str, float | int]:
    return {"count": count, "mean": value, "p50": value + 0.1, "p90": value + 0.2}


def _bundle(count: int, value: float = 1.0) -> dict:
    return {
        "token_count": count,
        "family_conditioned": {
            name: _summary(value + offset, count)
            for offset, name in enumerate(("nll", "rank", "entropy", "curvature_z", "log_rank"))
        },
        "raw_full_vocabulary": {
            name: _summary(value + offset + 10.0, count)
            for offset, name in enumerate(("nll", "rank", "entropy", "curvature_z", "log_rank"))
        },
        "detectllm_lrr": {
            "raw_full_vocabulary": {
                "defined": True,
                "value": value + 15.0,
                "mean_nll": value + 10.0,
                "mean_log_rank": 0.75,
                "token_count": count,
                "undefined_reason": None,
            },
            "family_conditioned": {
                "defined": True,
                "value": value + 5.0,
                "mean_nll": value,
                "mean_log_rank": 0.5,
                "token_count": count,
                "undefined_reason": None,
            },
            "generation_policy_pre_truncation": {
                "defined": True,
                "value": value + 18.0,
                "mean_nll": value + 3.0,
                "mean_log_rank": 0.25,
                "token_count": count,
                "undefined_reason": None,
            },
        },
        "fast_detectgpt_sequence_discrepancy": {
            "raw_full_vocabulary": {
                "defined": True,
                "value": value + 20.0,
                "token_count": count,
                "numerator": 2.0,
                "variance_sum": 1.0,
                "undefined_reason": None,
            },
            "family_conditioned": {
                "defined": True,
                "value": value + 25.0,
                "token_count": count,
                "numerator": 3.0,
                "variance_sum": 1.0,
                "undefined_reason": None,
            },
        },
        "fast_detectgpt_policy_aware_sequence_discrepancy": {
            "defined": True,
            "value": value + 30.0,
            "token_count": count,
            "numerator": 4.0,
            "variance_sum": 1.0,
            "undefined_reason": None,
        },
        "generation_policy": {
            "available_token_count": count,
            "requested_token_count": count,
            "coverage_fraction": 1.0,
            "pre_truncation_full_vocabulary": {
                name: _summary(value + offset + 30.0, count)
                for offset, name in enumerate(
                    ("nll", "log_rank", "entropy", "curvature_z", "sample_nll")
                )
            },
            "sampling_support": {
                "in_support_count": count - 1,
                "in_support_fraction": (count - 1) / count,
                "support_size": _summary(123.0, count),
                "removed_mass": _summary(0.08, count),
            },
            "runs": {
                "sampling_support_violations": {
                    "fraction": 1 / count,
                    "longest_run": 2,
                }
            },
        },
        "sampling": {
            "in_nucleus_fraction": 0.75,
            "nucleus_size": _summary(3.0, count),
            "nucleus_mass": _summary(0.95, count),
        },
        "runs": {
            "top_p_violations": {"fraction": 0.25, "longest_run": 2},
        },
    }


def _window(index: int, start: int, checkpoint_family: str | None = None, tokens: int = 10) -> dict:
    families = {checkpoint_family: _bundle(tokens, 2.0)} if checkpoint_family else {}
    return {
        "window_index": index,
        "scored_interval_start_ms": start,
        "scored_interval_end_ms": start + 1000,
        "token_count": tokens,
        "summary": _bundle(tokens, 1.5),
        "families": families,
    }


def _checkpoint_identity(checkpoint: str, *, revision: str = "fixture-revision") -> dict:
    content_digest = hashlib.sha256(f"{checkpoint}:{revision}".encode()).hexdigest()
    identity = {
        "schema_version": CHECKPOINT_IDENTITY_SCHEMA_VERSION,
        "status": "ok",
        "checkpoint": checkpoint,
        "source_kind": "huggingface_cache_snapshot",
        "repo_id": f"fixture/{checkpoint}",
        "resolved_revision": revision,
        "resolved_snapshot_sha256": content_digest,
        "resolved_model_weights_sha256": content_digest,
        "resolved_tokenizer_sha256": content_digest,
    }
    identity["identity_sha256"] = checkpoint_identity_sha256(identity)
    return identity


def _result(*checkpoint_specs: tuple[str, list[dict]]) -> dict:
    intervals = [[0, 200_000]]
    return {
        "schema_version": WHITEBOX_SCHEMA_VERSION,
        "status": "ok",
        "settings": {
            "temperature": 0.9,
            "top_p": 0.9,
            "condition_view": "symmetric_stripped_v1",
            "precision": "bf16",
            "attention_implementation": "sdpa",
            "start_ms": None,
            "end_ms": None,
            "intervals_ms": copy.deepcopy(intervals),
            "windows_per_interval": 1,
            "forward_batch_size": 1,
            "max_windows": None,
        },
        "candidate_interval_selection": {
            "schema_version": CANDIDATE_SELECTION_SCHEMA_VERSION,
            "method": CANDIDATE_SELECTION_METHOD,
            "label_free": True,
            "content_model_id": "fixture-content-v1",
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
            "intervals_ms": copy.deepcopy(intervals),
            "interval_details": [],
            "total_selected_ms": 200_000,
            "chart_object_range_ms": [0, 200_000],
        },
        "checkpoints": [
            {
                "checkpoint": checkpoint,
                "config_name": checkpoint,
                "status": "ok",
                "checkpoint_identity": _checkpoint_identity(checkpoint),
                "condition_view": {
                    "name": "symmetric_stripped_v1",
                    "label_symmetric": True,
                    "deployment_allowed": True,
                },
                "windows": windows,
            }
            for checkpoint, windows in checkpoint_specs
        ],
    }


def _required_protocol(*checkpoints: str) -> dict:
    settings = {
        checkpoint: {
            "temperature": 0.9,
            "top_p": 0.9,
            "schema_version": WHITEBOX_SCHEMA_VERSION,
            "condition_view": "symmetric_stripped_v1",
        }
        for checkpoint in checkpoints
    }
    identities = {checkpoint: _checkpoint_identity(checkpoint) for checkpoint in checkpoints}
    search_protocol = derive_search_protocol(_result())
    return {
        "required_checkpoints": list(checkpoints),
        "required_checkpoint_settings": settings,
        "required_checkpoint_settings_sha256": checkpoint_settings_sha256(settings),
        "required_checkpoint_identities": identities,
        "required_checkpoint_identities_sha256": checkpoint_identities_sha256(identities),
        "required_search_protocol": search_protocol,
        "required_search_protocol_sha256": search_protocol_sha256(search_protocol),
    }


def _artifact(*, checkpoint_logits: dict[str, float] | None = None, calibration: dict | None = None) -> dict:
    checkpoint_logits = checkpoint_logits or {}
    weights = [0.0] * len(EXPANDED_FEATURE_NAMES)
    for checkpoint, value in checkpoint_logits.items():
        weights[EXPANDED_FEATURE_NAMES.index(f"checkpoint.{checkpoint}")] = value
    return {
        "schema_version": MODEL_SCHEMA_VERSION,
        "model_id": "unit-test-model",
        "feature_names": list(BASE_FEATURE_NAMES),
        "expanded_feature_names": list(EXPANDED_FEATURE_NAMES),
        "imputation": {"strategy": "median", "values": [0.0] * len(BASE_FEATURE_NAMES)},
        "scaler": {
            "center": [0.0] * len(EXPANDED_FEATURE_NAMES),
            "scale": [1.0] * len(EXPANDED_FEATURE_NAMES),
        },
        "weights": weights,
        "intercept": 0.0,
        "aggregation": {"method": "mean_top_k_windows", "top_k": 2},
        "calibration": calibration
        or {"status": "empty", "human_scores": [], "thresholds": {}, "reason": "independent null absent"},
    }


def test_fixed_flattening_handles_v29_and_v31_families_and_deduplicates() -> None:
    result = _result(
        ("v29", [_window(0, 1000, "pos", 12), _window(99, 1000, "pos", 2)]),
        ("v31", [_window(0, 1000, "pos_x", 10)]),
    )
    windows = flatten_whitebox_result(result)
    assert len(windows) == 2
    v29 = next(window for window in windows if window.checkpoint == "v29")
    v31 = next(window for window in windows if window.checkpoint == "v31")
    assert v29.token_count == 12
    assert len(v29.values) == len(BASE_FEATURE_NAMES)
    assert v29.feature_dict()["family.pos.present"] == 1.0
    assert math.isnan(v29.feature_dict()["family.pos_x.conditioned.nll.mean"])
    assert v29.feature_dict()["family.pos.token_fraction"] == 1.0
    assert v29.feature_dict()["checkpoint.v29"] == 1.0
    assert v29.feature_dict()["checkpoint.v31"] == 0.0
    assert v31.feature_dict()["family.pos_x.conditioned.curvature_z.p90"] == pytest.approx(5.2)
    assert v31.feature_dict()["family.pos_x.conditioned.log_rank.mean"] == pytest.approx(6.0)
    assert v31.feature_dict()["family.pos_x.detectllm_lrr.family_conditioned_heuristic"] == pytest.approx(7.0)
    assert v31.feature_dict()["family.pos_x.detectllm_lrr.raw_full_vocabulary"] == pytest.approx(17.0)
    assert v31.feature_dict()["family.pos_x.fast_detectgpt_sequence.raw_full_vocabulary"] == pytest.approx(22.0)
    assert v31.feature_dict()["window.detectllm_lrr.raw_full_vocabulary"] == pytest.approx(16.5)
    assert v31.feature_dict()["window.fast_detectgpt_sequence.raw_full_vocabulary"] == pytest.approx(21.5)
    assert v31.feature_dict()["family.pos_x.generation_policy.detectllm_lrr"] == pytest.approx(20.0)
    assert v31.feature_dict()["family.pos_x.generation_policy.fast_detectgpt_policy_aware"] == pytest.approx(32.0)
    assert v31.feature_dict()["family.pos_x.generation_policy.in_support_fraction"] == pytest.approx(0.9)
    assert representation_audit()["feature_count"] == len(BASE_FEATURE_NAMES)


def test_flattening_includes_family_and_timing_context_temptest_features() -> None:
    window = _window(0, 1000, "t", 10)
    family_bundle = window["families"]["t"]
    family_bundle["local_normalization"] = {
        "tau_0_9": {
            "temp_test": {
                "count": 10,
                "mean": 0.4,
                "p10": 0.1,
                "p50": 0.3,
                "p90": 0.9,
            }
        }
    }
    timing_bundle = _bundle(4, 3.0)
    timing_bundle["local_normalization"] = {
        "tau_0_1": {
            "temp_test": {
                "count": 4,
                "mean": 1.4,
                "p10": 1.1,
                "p50": 1.3,
                "p90": 1.9,
            }
        }
    }
    window["contexts"] = {"timing": {"families": {"t": timing_bundle}}}

    flattened = flatten_whitebox_result(_result(("v31", [window])))
    features = flattened[0].feature_dict()
    assert features["family.t.temp_test.tau_0_9.mean"] == pytest.approx(0.4)
    assert features["family.t.temp_test.tau_0_9.p10"] == pytest.approx(0.1)
    assert features["context.timing.family.t.temp_test.tau_0_1.p90"] == pytest.approx(1.9)
    audit = representation_audit()["temperature_normalization"]
    assert audit["all_families"]["temperature"] == pytest.approx(0.9)
    assert audit["timing_context_family_t"]["temperature"] == pytest.approx(0.1)


def test_logistic_math_missing_indicator_and_json_round_trip(tmp_path: Path) -> None:
    artifact = _artifact()
    feature = "family.dist.conditioned.nll.mean"
    missing_name = f"missing::{feature}"
    artifact["weights"][EXPANDED_FEATURE_NAMES.index(missing_name)] = 2.0
    artifact["intercept"] = -1.0
    model = WhiteboxDiscriminator(artifact)
    result = model.score(_result(("v29", [_window(0, 1000)])))
    expected = 1.0 / (1.0 + math.exp(-1.0))
    assert result["aggregate"]["ranking_score"] == pytest.approx(expected)
    window = result["windows"][0]
    assert window["logit"] == pytest.approx(1.0)
    assert feature in window["missing_features"]
    assert window["contribution_reconciliation"]["reconstructed_logit"] == pytest.approx(1.0)
    assert any(row["feature"] == missing_name for row in window["top_contributions"])
    assert result["uncalibrated"] is True
    assert result["calibration"]["human_null_p_value"] is None

    path = tmp_path / "model.json"
    path.write_text(model.to_json(), encoding="utf-8")
    restored = WhiteboxDiscriminator.from_path(path)
    assert restored.to_dict() == artifact
    assert restored.score(_result(("v29", [_window(0, 1000)])))["aggregate"]["ranking_score"] == pytest.approx(
        expected
    )


def test_cross_checkpoint_top_two_aggregation() -> None:
    model = WhiteboxDiscriminator(_artifact(checkpoint_logits={"v29": -2.0, "v30": 0.0, "v31": 2.0}))
    scored = model.score(
        _result(
            ("v29", [_window(0, 1000, "pos")]),
            ("v30", [_window(0, 1000, "pos_x")]),
            ("v31", [_window(0, 1000, "pos_y")]),
        )
    )
    high = 1.0 / (1.0 + math.exp(-2.0))
    assert scored["aggregate"]["ranking_score"] == pytest.approx((high + 0.5) / 2)
    assert [row["checkpoint"] for row in scored["aggregate"]["selected_windows"]] == ["v31", "v30"]
    assert scored["aggregate"]["total_window_count"] == 3
    assert {row["checkpoint"] for row in scored["checkpoint_coverage"]} == {"v29", "v30", "v31"}


def test_future_human_null_scores_enable_upper_tail_conformal_value() -> None:
    artifact = _artifact(
        calibration={
            "status": "available",
            "human_scores": [0.1, 0.2, 0.8],
            "thresholds": {"review": 0.4},
            "reason": "independent fixture",
            **_required_protocol("v30"),
        }
    )
    scored = WhiteboxDiscriminator(artifact).score(_result(("v30", [_window(0, 1000)])))
    # Aggregate is 0.5; one of three null scores is at least as large.
    assert scored["calibration"]["human_null_p_value"] == pytest.approx(0.5)
    assert scored["calibration"]["threshold_flags"]["review"]["exceeded"] is True
    assert scored["uncalibrated"] is False


def test_nested_np_threshold_uses_strict_greater_than_and_preserves_guarantee() -> None:
    guarantee = {
        "supported": True,
        "threshold": 0.5,
        "operator": ">",
        "target_fpr": 0.01,
        "confidence_delta": 0.05,
        "calibration_maps": 500,
    }
    artifact = _artifact(
        calibration={
            "status": "available",
            "human_scores": [0.1, 0.2, 0.8],
            "thresholds": {
                "review": guarantee,
                "unsupported": {"supported": False, "threshold": 0.1, "operator": ">"},
            },
            **_required_protocol("v30"),
        }
    )
    # Zero weights/intercept produce exactly 0.5: equality must not trigger a
    # strict Neyman-Pearson order-statistic threshold.
    calibration = WhiteboxDiscriminator(artifact).score(
        _result(("v30", [_window(0, 1000)]))
    )["calibration"]
    assert calibration["threshold_flags"]["review"]["exceeded"] is False
    assert calibration["threshold_flags"]["review"]["operator"] == ">"
    assert "unsupported" not in calibration["threshold_flags"]
    assert calibration["threshold_guarantees"]["review"] == guarantee


def test_calibrated_protocol_accepts_exact_v32_full_coverage_and_settings() -> None:
    artifact = _artifact(
        checkpoint_logits={"v30": 0.0, "v32": 1.0},
        calibration={
            "status": "available",
            "human_scores": [0.1, 0.2, 0.8],
            "thresholds": {"review": 0.4},
            **_required_protocol("v30", "v32"),
        },
    )
    scored = WhiteboxDiscriminator(artifact).score(
        _result(("v30", [_window(0, 1000)]), ("v32", [_window(0, 1000)]))
    )
    assert scored["status"] == "ok"
    assert scored["decision_usable"] is True
    assert scored["uncalibrated"] is False
    assert scored["calibration"]["protocol_compatible"] is True
    audit = scored["calibration_protocol_audit"]
    assert audit["exact_match"] is True
    assert audit["required_checkpoints"] == ["v30", "v32"]
    assert audit["required_checkpoint_settings_sha256"] == audit["observed_checkpoint_settings_sha256"]
    v32 = next(window for window in scored["windows"] if window["checkpoint"] == "v32")
    assert v32["raw_features"]["checkpoint.v32"] == 1.0
    assert v32["raw_features"]["checkpoint.other"] == 0.0


def test_calibrated_protocol_accepts_production_split_settings_layout() -> None:
    """Shared condition_view plus checkpoint generation settings is canonical.

    Production extractor rows put condition_view in result.settings and retain
    the per-checkpoint condition proof next to audit_distribution_settings.
    Calibration consumes that same layout, so runtime scoring must not require
    a redundant condition_view copy inside audit_distribution_settings.
    """

    artifact = _artifact(
        calibration={
            "status": "available",
            "human_scores": [0.1, 0.2, 0.8],
            "thresholds": {"review": 0.4},
            **_required_protocol("v30", "v32"),
        }
    )
    result = _result(("v30", [_window(0, 1000)]), ("v32", [_window(0, 1000)]))
    for entry in result["checkpoints"]:
        entry["audit_distribution_settings"] = {
            "temperature": 0.9,
            "top_p": 0.9,
            "runtime_source_identity_sha256": "a" * 64,
            "generation_policy_profile": {
                "schema_version": "mapperatorinator-generation-policy/v1",
                "replay_mode": "sequential_batch_1_prefix",
                "temperature": 0.9,
                "top_p": 0.9,
                "top_k": 0,
                "timing_temperature": 0.1,
                "mania_column_temperature": 0.8,
                "taiko_hit_temperature": 0.8,
                "lookback_time_ms": 1000.0,
                "lookahead_time_ms": 1000.0,
                "timeshift_bias": 0.0,
                "types_first": False,
                "super_timing": False,
                "cfg_scale": 1.0,
                "v29_super_timing_policy": "not_applicable",
            },
        }

    scored = WhiteboxDiscriminator(artifact).score(result)

    assert scored["status"] == "ok"
    assert scored["decision_usable"] is True
    audit = scored["calibration_protocol_audit"]
    assert audit["checkpoint_settings_exact"] is True
    assert audit["settings_errors"] == []
    assert all(
        settings["condition_view"] == "symmetric_stripped_v1"
        for settings in audit["observed_checkpoint_settings"].values()
    )


def test_calibrated_protocol_rejects_unproven_split_condition_view() -> None:
    artifact = _artifact(
        calibration={
            "status": "available",
            "human_scores": [0.1, 0.2, 0.8],
            "thresholds": {"review": 0.4},
            **_required_protocol("v30"),
        }
    )
    result = _result(("v30", [_window(0, 1000)]))
    result["checkpoints"][0]["audit_distribution_settings"] = {
        "temperature": 0.9,
        "top_p": 0.9,
    }
    result["checkpoints"][0]["condition_view"]["deployment_allowed"] = False

    scored = WhiteboxDiscriminator(artifact).score(result)

    assert scored["status"] == "abstain"
    assert scored["decision_usable"] is False
    audit = scored["calibration_protocol_audit"]
    assert audit["checkpoint_settings_exact"] is False
    assert any("condition audit" in item["reason"] for item in audit["settings_errors"])


@pytest.mark.parametrize(
    ("mutation", "reason_fragment"),
    [
        ("missing", "missing required checkpoints"),
        ("extra", "unexpected extra checkpoints"),
        ("duplicate", "duplicate checkpoint entries"),
        ("temperature", "settings do not match"),
        ("top_p", "settings do not match"),
        ("schema", "settings do not match"),
        ("identity", "identities do not match"),
        ("identity_missing", "identities are missing"),
    ],
)
def test_calibrated_protocol_mismatch_retains_ranking_but_abstains(mutation, reason_fragment) -> None:
    artifact = _artifact(
        calibration={
            "status": "available",
            "human_scores": [0.1, 0.2, 0.8],
            "thresholds": {"review": 0.4},
            **_required_protocol("v30", "v32"),
        }
    )
    result = _result(("v30", [_window(0, 1000)]), ("v32", [_window(0, 1000)]))
    if mutation == "missing":
        result["checkpoints"] = result["checkpoints"][:1]
    elif mutation == "extra":
        result["checkpoints"].append({
            "checkpoint": "v29", "config_name": "v29", "status": "ok",
            "checkpoint_identity": _checkpoint_identity("v29"),
            "windows": [_window(0, 1000)],
        })
    elif mutation == "duplicate":
        result["checkpoints"].append(copy.deepcopy(result["checkpoints"][0]))
    elif mutation == "temperature":
        result["settings"]["temperature"] = 0.8
    elif mutation == "top_p":
        result["settings"]["top_p"] = 0.95
    elif mutation == "schema":
        result["schema_version"] = "different-schema/v9"
    elif mutation == "identity":
        result["checkpoints"][1]["checkpoint_identity"] = _checkpoint_identity(
            "v32", revision="changed-upstream-revision"
        )
    else:
        result["checkpoints"][1].pop("checkpoint_identity")

    scored = WhiteboxDiscriminator(artifact).score(result)
    assert scored["status"] == "abstain"
    assert scored["available"] is True
    assert scored["aggregate"]["ranking_score"] is not None
    assert scored["decision_usable"] is False
    assert scored["uncalibrated"] is True
    assert scored["calibration"]["calibrated"] is False
    assert scored["calibration"]["human_null_p_value"] is None
    assert scored["calibration_protocol_audit"]["exact_match"] is False
    assert any(reason_fragment in reason for reason in scored["calibration_protocol_audit"]["reasons"])


def test_published_v32_standard_only_snapshot_is_an_exact_audited_equivalence() -> None:
    expected = {
        "schema_version": CHECKPOINT_IDENTITY_SCHEMA_VERSION,
        "status": "ok",
        "checkpoint": "v32",
        "config_name": "v32",
        "configured_model_source": "OliBomby/Mapperatorinator-v32",
        "source_kind": "huggingface_cache_snapshot",
        "repo_id": "OliBomby/Mapperatorinator-v32",
        "resolved_revision": "74f22583400d259bf424819e11027c17933efe54",
        "resolved_snapshot_sha256": "ee63f6b8412bcc9b5a1bfc31ad580596a8d40251be9fe7828a2c19ba5202dd7c",
        "resolved_model_weights_sha256": "16288ac58f973ba9d197ec5d281f6e36f8e16434561d8063b0bf8554d6d342ad",
        "resolved_tokenizer_sha256": "a67d3ec2420ecb1c3c2b8b8b8894faa8e159b091226a27a63d8ba375d1c44cda",
        "snapshot_file_count": 18,
        "model_weight_file_count": 4,
        "tokenizer_file_count": 4,
        "identity_sha256": "a00ccc0a14e8747b762f35712101dc203159ad7437a7fe0800c2e4360e2936f4",
    }
    observed = {
        "schema_version": CHECKPOINT_IDENTITY_SCHEMA_VERSION,
        "status": "ok",
        "checkpoint": "v32",
        "config_name": "v32",
        "configured_model_source": "OliBomby/Mapperatorinator-v32",
        "source_kind": "huggingface_cache_snapshot",
        "repo_id": "OliBomby/Mapperatorinator-v32",
        "resolved_revision": "74f22583400d259bf424819e11027c17933efe54",
        "resolved_snapshot_sha256": "a3c092adb75f9b2964895e1e48e1fccc4f573f7949e812db8408bcc3d6ab099f",
        "resolved_model_weights_sha256": "9509678b926e4f5d84f623abfb16ff5b9bf9aa0feb295915cda9a79eb6309d1f",
        "resolved_tokenizer_sha256": "1258b7c9bf01cab14e1246c69dc4d09e268aba3cd7e0c833dd7795634e24acaf",
        "snapshot_file_count": 4,
        "model_weight_file_count": 1,
        "tokenizer_file_count": 1,
        "identity_sha256": "9ffaa04b724fda39c2cde41e4e51ab8cfe184b1e2004e0d423d7ebb8c3ab7199",
    }
    protocol = _required_protocol("v32")
    protocol["required_checkpoint_identities"] = {"v32": expected}
    protocol["required_checkpoint_identities_sha256"] = checkpoint_identities_sha256({"v32": expected})
    artifact = _artifact(
        calibration={
            "status": "available",
            "human_scores": [0.1, 0.2, 0.8],
            "thresholds": {"review": 0.4},
            **protocol,
        }
    )
    artifact["model_id"] = "mapperatorinator-whitebox-logistic-v1-501c17853200"
    result = _result(("v32", [_window(0, 1000)]))
    result["checkpoints"][0]["checkpoint_identity"] = observed
    result["checkpoints"][0]["condition_view"]["preserved_fields"] = {"gamemode": 0}

    scored = WhiteboxDiscriminator(artifact).score(result)

    assert scored["status"] == "ok"
    assert scored["decision_usable"] is True
    audit = scored["calibration_protocol_audit"]
    assert audit["exact_match"] is True
    assert audit["checkpoint_identities_byte_exact"] is False
    assert audit["identity_mismatches"] == []
    assert audit["identity_deployment_equivalences"][0]["projection"] == "gamemode=0"

    wrong_mode = copy.deepcopy(result)
    wrong_mode["checkpoints"][0]["condition_view"]["preserved_fields"]["gamemode"] = 1
    rejected = WhiteboxDiscriminator(artifact).score(wrong_mode)
    assert rejected["status"] == "abstain"
    assert rejected["decision_usable"] is False
    assert rejected["calibration_protocol_audit"]["identity_mismatches"]


def test_calibration_ignores_unread_snapshot_files_but_binds_loaded_payload() -> None:
    expected = {
        "schema_version": CHECKPOINT_IDENTITY_SCHEMA_VERSION,
        "status": "ok",
        "checkpoint": "v29",
        "config_name": "v29",
        "configured_model_source": "OliBomby/Mapperatorinator-v29.1",
        "source_kind": "huggingface_cache_snapshot",
        "repo_id": "OliBomby/Mapperatorinator-v29.1",
        "requested_revision": "main",
        "resolved_revision": "656db0cd04a8a6a77d94a96e7af89810fb6de5ef",
        "resolved_snapshot_sha256": "9624d3e734993d51718574597da413a993222074f56fe95b4ba8dbf4dc65fb31",
        "resolved_model_weights_sha256": "90b6c23dfc3b2672437a8f6b1c7da491692733f7a8d291d267e939a7391b1b95",
        "resolved_tokenizer_sha256": "aac16cd056f789ec94743a96d8f0f87b44d001250610d0634634e24efd77ce4f",
        "snapshot_file_count": 4,
        "model_weight_file_count": 1,
        "tokenizer_file_count": 1,
        "identity_sha256": "06bdb62e19ecdb8d3ead8a3dd089ad03eaa56dd740d3cd27a958eed7a94e56d0",
    }
    active_files = {
        "config.json": {
            "bytes": 1756,
            "sha256": "9c2430265b817aac884ca650cd14c6121e0e4e4b9a7e9a28ba7714a0d88d0963",
        },
        "generation_config.json": {
            "bytes": 231,
            "sha256": "f87c708d474172a24345b50335958e6046fd1322cfaf864f8de3e289749b35bf",
        },
        "model.safetensors": {
            "bytes": 877083296,
            "sha256": "945b49765a3eeef88751474c9aa31d0e4e7670875005d06aebe323bb2a3bc2fe",
        },
        "tokenizer.json": {
            "bytes": 3082602,
            "sha256": "44b7e494652440bbbf964b7fbd25b2cdac0ffed84118121be9a07e01494e06ca",
        },
    }

    def observed_identity(files: dict[str, dict]) -> dict:
        observed = copy.deepcopy(expected)
        observed["resolved_snapshot_sha256"] = "f" * 64
        observed["snapshot_file_count"] = 57
        observed["identity_sha256"] = checkpoint_identity_sha256(observed)
        observed["active_runtime_mode"] = 0
        observed["active_runtime_subfolder"] = ""
        observed["active_runtime_files"] = copy.deepcopy(files)
        observed["active_runtime_file_count"] = len(files)
        observed["active_runtime_payload_sha256"] = hashlib.sha256(
            json.dumps(
                files,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()
        runtime_identity = {
            key: observed.get(key)
            for key in (
                "schema_version",
                "checkpoint",
                "config_name",
                "repo_id",
                "resolved_revision",
                "active_runtime_mode",
                "active_runtime_subfolder",
                "active_runtime_payload_sha256",
            )
        }
        observed["active_runtime_identity_sha256"] = hashlib.sha256(
            json.dumps(
                runtime_identity,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()
        return observed

    protocol = _required_protocol("v29")
    protocol["required_checkpoint_identities"] = {"v29": expected}
    protocol["required_checkpoint_identities_sha256"] = (
        checkpoint_identities_sha256({"v29": expected})
    )
    artifact = _artifact(
        calibration={
            "status": "available",
            "human_scores": [0.1, 0.2, 0.8],
            "thresholds": {"review": 0.4},
            **protocol,
        }
    )
    artifact["model_id"] = "mapperatorinator-whitebox-logistic-v1-501c17853200"
    result = _result(("v29", [_window(0, 1000)]))
    result["checkpoints"][0]["checkpoint_identity"] = observed_identity(active_files)
    result["checkpoints"][0]["condition_view"]["preserved_fields"] = {"gamemode": 0}

    scored = WhiteboxDiscriminator(artifact).score(result)
    assert scored["status"] == "ok"
    assert scored["decision_usable"] is True
    equivalence = scored["calibration_protocol_audit"][
        "identity_deployment_equivalences"
    ][0]
    assert equivalence["projection"] == "active standard-mode runtime payload"

    changed_files = copy.deepcopy(active_files)
    changed_files["model.safetensors"]["sha256"] = "0" * 64
    changed = copy.deepcopy(result)
    changed["checkpoints"][0]["checkpoint_identity"] = observed_identity(
        changed_files
    )
    rejected = WhiteboxDiscriminator(artifact).score(changed)
    assert rejected["status"] == "abstain"
    assert rejected["decision_usable"] is False
    assert rejected["calibration_protocol_audit"]["identity_mismatches"]


@pytest.mark.parametrize(
    ("mutation", "audit_field"),
    [
        ("selection_missing", "search_protocol_errors"),
        ("custom_start", "search_protocol_errors"),
        ("custom_end", "search_protocol_errors"),
        ("global_max_windows", "search_protocol_errors"),
        ("multiple_windows", "search_protocol_mismatches"),
        ("precision", "search_protocol_mismatches"),
        ("attention", "search_protocol_mismatches"),
        ("forward_batch_size", "search_protocol_mismatches"),
        ("content_sha", "search_protocol_mismatches"),
        ("selector_parameters", "search_protocol_mismatches"),
    ],
)
def test_calibrated_search_protocol_mismatch_retains_ranking_but_abstains(
    mutation: str,
    audit_field: str,
) -> None:
    artifact = _artifact(
        calibration={
            "status": "available",
            "human_scores": [0.1, 0.2, 0.8],
            "thresholds": {"review": 0.4},
            **_required_protocol("v30"),
        }
    )
    result = _result(("v30", [_window(0, 1000)]))
    if mutation == "selection_missing":
        result.pop("candidate_interval_selection")
    elif mutation == "custom_start":
        result["settings"]["start_ms"] = 10
    elif mutation == "custom_end":
        result["settings"]["end_ms"] = 20
    elif mutation == "global_max_windows":
        result["settings"]["max_windows"] = 2
    elif mutation == "multiple_windows":
        result["settings"]["windows_per_interval"] = 2
        result["candidate_interval_selection"]["selection_policy"]["windows_per_interval"] = 2
    elif mutation == "precision":
        result["settings"]["precision"] = "fp32"
    elif mutation == "attention":
        result["settings"]["attention_implementation"] = "eager"
    elif mutation == "forward_batch_size":
        result["settings"]["forward_batch_size"] = 2
    elif mutation == "content_sha":
        result["candidate_interval_selection"]["content_model_sha256"] = "b" * 64
    else:
        result["candidate_interval_selection"]["parameters"]["content_windows"] = 2

    scored = WhiteboxDiscriminator(artifact).score(result)
    assert scored["status"] == "abstain"
    assert scored["available"] is True
    assert scored["aggregate"]["ranking_score"] is not None
    assert scored["decision_usable"] is False
    assert scored["calibration"]["human_null_p_value"] is None
    audit = scored["calibration_protocol_audit"]
    assert audit["search_protocol_exact"] is False
    assert audit[audit_field]


def test_calibrated_artifact_search_protocol_hash_is_self_authenticating() -> None:
    protocol = _required_protocol("v30")
    artifact = _artifact(
        calibration={
            "status": "available",
            "human_scores": [0.1],
            "thresholds": {},
            **protocol,
        }
    )
    artifact["calibration"]["required_search_protocol_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="search protocol hash does not reconcile"):
        WhiteboxDiscriminator(artifact)


def test_development_model_audits_incomplete_coverage_without_claiming_calibration() -> None:
    artifact = _artifact()
    protocol = _required_protocol("v30", "v32")
    artifact["training"] = {
        "corpus_audit": {
            "checkpoint_settings": protocol["required_checkpoint_settings"],
            "checkpoint_identities": protocol["required_checkpoint_identities"],
        }
    }
    scored = WhiteboxDiscriminator(artifact).score(_result(("v30", [_window(0, 1000)])))
    assert scored["status"] == "ok"
    assert scored["aggregate"]["ranking_score"] is not None
    assert scored["decision_usable"] is False
    assert scored["uncalibrated"] is True
    assert scored["calibration"]["calibrated"] is False
    assert scored["calibration_protocol_audit"]["missing_checkpoints"] == ["v32"]
    assert scored["calibration_protocol_audit"]["enforced_for_calibration"] is False
    assert scored["calibration_protocol_audit"]["checkpoint_identity_binding_source"] == "training_audit_fallback"


def test_calibrated_artifact_without_required_coverage_fails_closed() -> None:
    artifact = _artifact(
        calibration={
            "status": "available",
            "human_scores": [0.1, 0.2, 0.8],
            "thresholds": {"review": 0.4},
        }
    )
    scored = WhiteboxDiscriminator(artifact).score(_result(("v30", [_window(0, 1000)])))
    assert scored["status"] == "abstain"
    assert scored["decision_usable"] is False
    assert "lacks calibration.required_checkpoints" in scored["calibration"]["reason"]


def test_checkpoint_settings_bind_optional_runtime_source_and_generation_profile() -> None:
    settings = {
        "temperature": 0.9,
        "top_p": 0.9,
        "runtime_source_identity_sha256": "a" * 64,
        "generation_policy_profile": {
            "schema_version": "mapperatorinator-generation-policy/v1",
            "replay_mode": "sequential_batch_1_prefix",
            "temperature": 0.9,
            "timing_temperature": 0.1,
            "mania_column_temperature": 0.8,
            "taiko_hit_temperature": 0.8,
            "top_p": 0.9,
            "top_k": 0,
            "cfg_scale": 1.0,
            "timeshift_bias": 0.0,
            "types_first": True,
            "lookback_time_ms": 0.0,
            "lookahead_time_ms": 0.0,
            "super_timing": True,
            "v29_super_timing_policy": "timing_context_unavailable",
        },
    }
    canonical = canonical_checkpoint_settings(settings, WHITEBOX_SCHEMA_VERSION)
    assert canonical["runtime_source_identity_sha256"] == "a" * 64
    assert canonical["generation_policy_profile"]["timing_temperature"] == pytest.approx(0.1)
    changed = copy.deepcopy(settings)
    changed["generation_policy_profile"]["top_p"] = 1.5
    with pytest.raises(ValueError, match="top_p"):
        canonical_checkpoint_settings(changed, WHITEBOX_SCHEMA_VERSION)


def test_checkpoint_settings_hash_and_training_protocol_are_self_consistent() -> None:
    protocol = _required_protocol("v30", "v32")
    artifact = _artifact(
        calibration={
            "status": "available",
            "human_scores": [0.1],
            "thresholds": {},
            **protocol,
        }
    )
    artifact["training"] = {
        "corpus_audit": {"checkpoint_settings": copy.deepcopy(protocol["required_checkpoint_settings"])}
    }
    WhiteboxDiscriminator(artifact)

    changed_hash = copy.deepcopy(artifact)
    changed_hash["calibration"]["required_checkpoint_settings_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="does not reconcile"):
        WhiteboxDiscriminator(changed_hash)

    changed_training = copy.deepcopy(artifact)
    changed_training["training"]["corpus_audit"]["checkpoint_settings"]["v32"]["top_p"] = 0.8
    with pytest.raises(ValueError, match="differ from frozen training"):
        WhiteboxDiscriminator(changed_training)

    changed_identity = copy.deepcopy(artifact)
    changed_identity["training"]["corpus_audit"]["checkpoint_identities"] = {
        "v30": _checkpoint_identity("v30"),
        "v32": _checkpoint_identity("v32", revision="different-training-revision"),
    }
    with pytest.raises(ValueError, match="identities differ from frozen training"):
        WhiteboxDiscriminator(changed_identity)


def test_candidate_key_and_corpus_merge_are_checkpoint_independent(tmp_path: Path) -> None:
    output = tmp_path / "generated.osu"
    reference = tmp_path / "reference.osu"
    audio = tmp_path / "audio.mp3"
    output.write_bytes(b"generated")
    reference.write_bytes(b"reference")
    audio.write_bytes(b"audio")

    def digest_file(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    manifest = tmp_path / "generation.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "generator_repository": "https://github.com/OliBomby/Mapperatorinator",
                "generator_commit": "1" * 40,
                "source_revision": "fixture-revision",
                "config": "v30",
                "corpus_variant": "v30-fixture",
                "model_path": "fixture/v30",
                "model_revision": "2" * 40,
                "split": "development",
                "precision": "bf16",
                "seed_difficulties": [{"seed": 101, "difficulty": 4.2}],
                "seeds": [101],
                "difficulties": [4.2],
                "records": [
                    {
                        "status": "generated",
                        "config": "v30",
                        "source_revision": "fixture-revision",
                        "model_path": "fixture/v30",
                        "model_revision": "2" * 40,
                        "set_id": 123,
                        "seed": 101,
                        "difficulty": 4.2,
                        "hitsounded": False,
                        "output": str(output),
                        "output_sha256": digest_file(output),
                        "reference": str(reference),
                        "reference_sha256": digest_file(reference),
                        "audio": str(audio),
                        "audio_sha256": digest_file(audio),
                        "range_ms": [1000, 2000],
                        "objects": 10,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    digest = digest_file(output)
    assert candidate_map_key(digest, 1000, 2000) == candidate_map_key(digest.lower(), 1000, 2000)
    sample = next(item for item in _generation_samples([manifest]) if item["label"] == "generated")
    lock_path = tmp_path / "corpus.lock.json"
    write_corpus_lock(
        lock_path,
        create_corpus_lock(
            generation_manifests=[manifest],
            project_root=ROOT,
        ),
    )
    rows = []
    for checkpoint, family in (("v29", "pos"), ("v31", "pos_x")):
        result = _result((checkpoint, [_window(0, 1000, family)]))
        identity = result["checkpoints"][0]["checkpoint_identity"]
        rows.append(
            {
                "schema_version": 1,
                "checkpoint": checkpoint,
                "base_extraction_fingerprint": "a" * 64,
                "extraction_fingerprint": "b" * 64,
                "resolved_checkpoint_identities": {checkpoint: identity},
                "sample": sample,
                "result": result,
            }
        )
    inputs = []
    for index, row in enumerate(rows):
        path = tmp_path / f"cp{index}.jsonl"
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        inputs.append(path)
    candidates, audit = trainer.load_corpus(inputs, lock_path)
    assert len(candidates) == 1
    assert len(candidates[0].windows) == 2
    assert {window.checkpoint for window in candidates[0].windows.values()} == {"v29", "v31"}
    assert audit["checkpoint_map_counts"] == {"v29": 1, "v31": 1}
    assert candidates[0].generation_lineages == {
        load_generation_entries([manifest], project_root=ROOT)[0]["lineage_sha256"]:
        load_generation_entries([manifest], project_root=ROOT)[0]["lineage"]
    }
    assert audit["generation_corpus_lock"]["sha256"] == hashlib.sha256(lock_path.read_bytes()).hexdigest()

    missing_binding = copy.deepcopy(rows[0])
    missing_binding.pop("extraction_fingerprint")
    broken_path = tmp_path / "missing-binding.jsonl"
    broken_path.write_text(json.dumps(missing_binding) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="extraction_fingerprint"):
        trainer.load_corpus([broken_path], lock_path)

    native_conditions = copy.deepcopy(rows[0])
    native_conditions["result"]["settings"]["condition_view"] = "native"
    native_path = tmp_path / "native-conditions.jsonl"
    native_path.write_text(json.dumps(native_conditions) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="label-symmetric stripped condition view"):
        trainer.load_corpus([native_path], lock_path)


def test_byte_identical_generated_variants_are_retained_as_provenance_aliases() -> None:
    candidate = trainer.CandidateMap(
        key=f"{'a' * 64}@1000:2000",
        label=1,
        label_name="generated",
        group="123",
        chart_sha256="a" * 64,
        start_ms=1000,
        end_ms=2000,
    )
    ledger: dict[str, set[str]] = {}
    first = {
        "lineage_sha256": "1" * 64,
        "lineage": {"kind": "stress", "record": {"variant": "editor_reserialized"}},
        "role": "stress_output",
    }
    second = {
        "lineage_sha256": "2" * 64,
        "lineage": {"kind": "stress", "record": {"variant": "global_reflect_x"}},
        "role": "stress_output",
    }
    trainer._record_verified_generation_lineage(candidate, first, ledger)
    trainer._record_verified_generation_lineage(candidate, second, ledger)
    assert sorted(candidate.generation_lineages) == ["1" * 64, "2" * 64]
    assert ledger == {"1" * 64: {candidate.key}, "2" * 64: {candidate.key}}

    collision = dict(first)
    collision["lineage"] = {"kind": "stress", "record": {"variant": "changed"}}
    with pytest.raises(ValueError, match="canonical generation lineage collision"):
        trainer._record_verified_generation_lineage(candidate, collision, ledger)


def test_unpinned_public_positive_is_never_training_positive(tmp_path: Path) -> None:
    row = {
        "sample": {
            "sample_id": "public:updated",
            "label": "verified_positive",
            "set_id": 99,
            "chart_sha256": "b" * 64,
            "start_ms": 1000,
            "end_ms": 2000,
            "revision_verdict": "current_revision_only",
        },
        "result": _result(("v31", [_window(0, 1000, "pos_x")])),
    }
    path = tmp_path / "unpinned.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    candidates, audit = trainer.load_corpus([path])
    assert candidates == []
    assert audit["exclusion_counts"]["verified_positive_without_pinned_revision"] == 1


def test_preregistered_heldout_groups_are_excluded_before_training(tmp_path: Path) -> None:
    def candidate(key: str, group: int, label: int, label_name: str, checkpoint: str):
        window = flatten_whitebox_result(
            _result((checkpoint, [_window(0, 1000, "pos" if checkpoint == "v29" else "pos_x")]))
        )[0]
        return trainer.CandidateMap(
            key=key,
            label=label,
            label_name=label_name,
            group=str(group),
            chart_sha256=key,
            start_ms=1000,
            end_ms=2000,
            windows={(window.checkpoint, window.start_ms, window.end_ms, -1): window},
        )

    candidates = [
        candidate("a" * 64, 10, 0, "human_paired", "v29"),
        candidate("b" * 64, 20, 0, "human_paired", "v29"),
        candidate("c" * 64, 20, 1, "generated", "v31"),
        candidate("d" * 64, 30, 1, "generated", "v31"),
    ]
    manifest = tmp_path / "paired_v3_split.json"
    manifest.write_text(
        json.dumps({
            "schema_version": 1,
            "created_before_any_v3_detector_score_review": True,
            "independence_unit": "BeatmapSetID/source song",
            "development_set_ids": [10, 30],
            "heldout_generated_test_set_ids": [20, 40],
        }),
        encoding="utf-8",
    )
    kept, audit = trainer.exclude_preregistered_heldout(candidates, manifest)
    assert {candidate.group for candidate in kept} == {"10", "30"}
    assert audit["heldout_set_ids"] == [20, 40]
    assert audit["excluded_candidate_maps"] == 2
    assert audit["excluded_windows"] == 2
    assert audit["excluded_source_groups"] == 1
    assert audit["excluded_source_group_ids_present"] == [20]
    assert audit["excluded_label_counts"] == {"generated": 1, "human_paired": 1}
    assert audit["candidate_maps_before"] == 4
    assert audit["candidate_maps_after"] == 2
    assert audit["split_manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert "before preprocessing" in audit["policy"]


def test_malformed_or_overlapping_heldout_manifest_fails_closed(tmp_path: Path) -> None:
    overlap = tmp_path / "overlap.json"
    overlap.write_text(
        json.dumps({
            "schema_version": 1,
            "development_set_ids": [123],
            "heldout_generated_test_set_ids": [123],
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="overlap"):
        trainer.exclude_preregistered_heldout([], overlap)

    malformed = tmp_path / "malformed.json"
    malformed.write_text(json.dumps({"schema_version": 1, "heldout_generated_test_set_ids": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty"):
        trainer.exclude_preregistered_heldout([], malformed)


def test_model_rejects_feature_reordering() -> None:
    artifact = _artifact()
    artifact["feature_names"][0], artifact["feature_names"][1] = (
        artifact["feature_names"][1],
        artifact["feature_names"][0],
    )
    with pytest.raises(ValueError, match="feature_names"):
        WhiteboxDiscriminator(artifact)


def test_no_successful_windows_is_explicitly_unavailable() -> None:
    scored = WhiteboxDiscriminator(_artifact()).score(
        {"status": "error", "checkpoints": [{"checkpoint": "v29", "status": "error", "windows": []}]}
    )
    assert scored["status"] == "unavailable"
    assert scored["aggregate"] is None
    assert scored["calibration"]["calibrated"] is False
