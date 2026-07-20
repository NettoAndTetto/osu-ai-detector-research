from __future__ import annotations

import io
import json
import time
import zipfile
import hashlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from osu_ai_detector.web import create_app
from osu_ai_detector import __version__
from osu_ai_detector.whitebox_model import (
    BASE_FEATURE_NAMES,
    CHECKPOINT_IDENTITY_SCHEMA_VERSION,
    EXPANDED_FEATURE_NAMES,
    MODEL_SCHEMA_VERSION,
    checkpoint_identity_sha256,
)
from osu_ai_detector.whitebox import SCHEMA_VERSION as WHITEBOX_RESULT_SCHEMA
from osu_ai_detector.deep_fusion import SCHEMA_VERSION as DEEP_FUSION_SCHEMA
from osu_ai_detector.whitebox_protocol import derive_search_protocol


def disclosed_chart() -> str:
    objects = [f"{100 + i % 19},{90 + i % 17},{1000 + i * 250},1,0,0:0:0:0:" for i in range(45)]
    return "\n".join([
        "osu file format v14",
        "[General]",
        "Mode:0",
        "[Metadata]",
        "Title:test",
        "Artist:test",
        "Creator:Mapperatorinator",
        "Version:V32-mini",
        "Tags:",
        "[Difficulty]",
        "SliderMultiplier:1.4",
        "[TimingPoints]",
        "0,500,4,2,1,70,1,0",
        "[HitObjects]",
        *objects,
        "",
    ])


def long_human_chart() -> str:
    objects = [f"{100 + i % 19},{90 + i % 17},{1000 + i * 15000},1,0,0:0:0:0:" for i in range(45)]
    return "\n".join([
        "osu file format v14",
        "[General]",
        "Mode:0",
        "[Metadata]",
        "Title:long test",
        "Artist:test",
        "Creator:human",
        "Version:test",
        "[Difficulty]",
        "SliderMultiplier:1.4",
        "[TimingPoints]",
        "0,500,4,2,1,70,1,0",
        "[HitObjects]",
        *objects,
        "",
    ])


def _whitebox_artifact(path: Path) -> Path:
    weights = [0.0] * len(EXPANDED_FEATURE_NAMES)
    weights[EXPANDED_FEATURE_NAMES.index("checkpoint.v31")] = 1.0
    artifact = {
        "schema_version": MODEL_SCHEMA_VERSION,
        "model_id": "web-test-whitebox-discriminator",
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
        "calibration": {
            "status": "empty",
            "human_scores": [],
            "thresholds": {},
            "reason": "unit-test artifact intentionally uncalibrated",
        },
    }
    path.write_text(json.dumps(artifact), encoding="utf-8")
    return path


def _checkpoint_identity(checkpoint: str) -> dict:
    content_digest = hashlib.sha256(f"web:{checkpoint}".encode()).hexdigest()
    identity = {
        "schema_version": CHECKPOINT_IDENTITY_SCHEMA_VERSION,
        "status": "ok",
        "checkpoint": checkpoint,
        "source_kind": "huggingface_cache_snapshot",
        "repo_id": f"fixture/{checkpoint}",
        "resolved_revision": "web-fixture-revision",
        "resolved_snapshot_sha256": content_digest,
        "resolved_model_weights_sha256": content_digest,
        "resolved_tokenizer_sha256": content_digest,
    }
    identity["identity_sha256"] = checkpoint_identity_sha256(identity)
    return identity


def _calibrated_whitebox_artifact(path: Path) -> Path:
    artifact = json.loads(_whitebox_artifact(path).read_text(encoding="utf-8"))
    artifact["model_id"] = "web-calibrated-whitebox-fixture"
    artifact["calibration"] = {
        "status": "available",
        "human_scores": [0.1, 0.2, 0.8],
        "thresholds": {"review": {"supported": True, "operator": ">", "threshold": 0.4}},
        "required_checkpoints": ["v31", "v32"],
        "required_checkpoint_settings": {
            checkpoint: {
                "temperature": 0.9,
                "top_p": 0.9,
                "schema_version": WHITEBOX_RESULT_SCHEMA,
            }
            for checkpoint in ("v31", "v32")
        },
        "required_checkpoint_identities": {
            checkpoint: _checkpoint_identity(checkpoint) for checkpoint in ("v31", "v32")
        },
    }
    path.write_text(json.dumps(artifact), encoding="utf-8")
    return path


def _deep_artifact(path: Path, cheap_path: Path, whitebox_path: Path) -> Path:
    reference = {
        "scores": [0.1, 0.2, 0.3, 0.4],
        "weights": [0.5, 0.5, 0.5, 0.5],
        "smoothing_mass": 1.0,
        "maps": 4,
        "independent_groups": 2,
        "weighting": "web fixture",
    }
    artifact = {
        "schema_version": DEEP_FUSION_SCHEMA,
        "model_id": "web-deep-protocol-fixture",
        "channels": ["cheap_fusion_v1", "whitebox_discriminator_v1"],
        "development_human_oof_reference": {
            "cheap_fusion_v1": dict(reference),
            "whitebox_discriminator_v1": dict(reference),
        },
        "combination": {
            "method": "weighted_sum_tail_surprisal",
            "weights": {"cheap_fusion_v1": 1.0, "whitebox_discriminator_v1": 1.0},
        },
        "base_model_binding": {
            "cheap_fusion_v1": {
                "model_id": "None",
                "sha256": hashlib.sha256(cheap_path.read_bytes()).hexdigest(),
            },
            "whitebox_discriminator_v1": {
                "model_id": "web-calibrated-whitebox-fixture",
                "sha256": hashlib.sha256(whitebox_path.read_bytes()).hexdigest(),
            },
        },
        "calibration": {
            "status": "available",
            "human_scores": [0.1, 0.2, 0.3, 0.4],
            "minimum_conformal_p": 0.2,
            "thresholds": {
                "elevated_np_fpr_1pct_delta_5pct": {
                    "supported": True, "operator": ">", "threshold": 0.3,
                },
                "high_np_fpr_0_1pct_delta_5pct": {
                    "supported": True, "operator": ">", "threshold": 0.4,
                },
            },
        },
        "limitations": ["web protocol fixture"],
    }
    path.write_text(json.dumps(artifact), encoding="utf-8")
    return path


def test_upload_returns_full_explanation(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OSU_AI_CONTENT_MODEL", str(tmp_path / "missing-content.json"))
    with TestClient(create_app()) as client:
        response = client.post(
            "/api/analyze",
            files=[("files", ("sample.osu", disclosed_chart().encode(), "text/plain"))],
            data={"detector_config": "{}", "include_features": "true"},
        )
    assert response.status_code == 200
    payload = response.json()
    report = payload["reports"][0]
    assert report["verdict"] == "high_confidence_ai"
    assert report["evidence"][0]["contribution"] == 1.0
    assert report["decision_trace"]["direct_disclosure"] is True
    assert len(report["map_identity"]["md5"]) == 32
    assert len(report["map_identity"]["sha256"]) == 64
    statistical = report["decision_trace"]["statistical_model"]
    assert statistical["available"] is True
    assert statistical["thresholds"]
    assert statistical["segments"]
    assert statistical["high"] is False
    assert statistical["segments"][0]["top_numeric"]
    assert statistical["segments"][0]["top_sequence"]
    assert report["features"]
    assert payload["feature_catalog"]
    assert payload["evidence_catalog"]["explicit_disclosure"]
    assert report["analysis_channels"]["content_v2"]["available"] is False
    assert "missing" in report["analysis_channels"]["content_v2"]["reason"]
    assert report["analysis_channels"]["whitebox"]["status"] == "not_requested"
    forensic = report["analysis_channels"]["revision_forensics_v3"]
    assert forensic["decision_usable"] is True
    assert forensic["channel_role"] == "corroboration_only"
    assert report["analysis_channels"]["public_revision_registry"]["known_exact_positive"] is False
    cheap = report["analysis_channels"]["cheap_fusion_v1"]
    assert cheap["status"] == "abstain"
    assert cheap["decision_usable"] is False
    assert report["analysis_channels"]["deprecated_exploratory_v0_2"]["used_for_final_verdict"] is False


def test_osz_batch_and_feature_omission() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("folder/one.osu", disclosed_chart())
        archive.writestr("two.osu", disclosed_chart())
        archive.writestr("audio.mp3", b"ignored")
    with TestClient(create_app()) as client:
        response = client.post(
            "/api/analyze",
            files=[("files", ("set.osz", buffer.getvalue(), "application/zip"))],
            data={"detector_config": "{}", "include_features": "false"},
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload["summary"]["analyzed_maps"] == 2
    assert all("features" not in report for report in payload["reports"])
    assert all(report["map_identity"]["sha256"] for report in payload["reports"])
    assert all(report["decision_trace"]["statistical_model"]["segments"] for report in payload["reports"])


def test_text_api_and_custom_config_marker() -> None:
    with TestClient(create_app()) as client:
        response = client.post(
            "/api/analyze-text",
            json={
                "filename": "map.osu",
                "content": disclosed_chart(),
                "detector_config": {"min_objects": 41},
                "include_features": True,
            },
        )
    assert response.status_code == 200
    assert response.json()["detector"]["is_frozen_calibrated_profile"] is False


def test_invalid_config_is_rejected() -> None:
    with TestClient(create_app()) as client:
        response = client.post(
            "/api/analyze",
            files=[("files", ("sample.osu", disclosed_chart().encode(), "text/plain"))],
            data={"detector_config": json.dumps({"unknown_threshold": 1})},
        )
    assert response.status_code == 422
    assert "unknown_threshold" in response.json()["detail"]


def test_environment_service_default(monkeypatch) -> None:
    monkeypatch.setenv("OSU_AI_DETECTOR_CONFIG", json.dumps({"min_objects": 44}))
    with TestClient(create_app()) as client:
        config = client.get("/api/config").json()
        response = client.post(
            "/api/analyze-text",
            json={"filename": "map.osu", "content": disclosed_chart(), "detector_config": {}},
        )
    assert config["detector"]["min_objects"] == 44
    assert config["service_default_is_frozen_calibrated_profile"] is False
    assert config["cheap_fusion_v1"]["channels"] == ["content_v2", "revision_forensics_v3"]
    assert config["cheap_fusion_v1"]["whitebox_included"] is False
    assert response.json()["detector"]["effective_config"]["min_objects"] == 44


def test_web_can_disable_fusion_and_reports_explicit_fallback() -> None:
    with TestClient(create_app()) as client:
        response = client.post(
            "/api/analyze",
            files=[("files", ("sample.osu", disclosed_chart().encode(), "text/plain"))],
            data={"fusion_model_enabled": "false"},
        )
    assert response.status_code == 200
    payload = response.json()
    fusion = payload["reports"][0]["analysis_channels"]["cheap_fusion_v1"]
    assert fusion["status"] == "disabled"
    assert fusion["decision_usable"] is False
    assert fusion["used_for_final_verdict"] is False
    assert payload["detector"]["fusion_model_enabled"] is False


def test_health_reports_current_version_and_scope(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OSU_AI_CONTENT_MODEL", str(tmp_path / "missing-content.json"))
    monkeypatch.setenv("OSU_AI_FUSION_MODEL", str(tmp_path / "missing-fusion.json"))
    monkeypatch.setenv("OSU_AI_DEEP_FUSION_MODEL", str(tmp_path / "missing-deep-fusion.json"))
    with TestClient(create_app()) as client:
        payload = client.get("/api/health").json()
    assert payload["status"] == "ok"
    assert payload["detector_version"] == __version__
    assert "V28-V32" in payload["detector_scope"]
    assert payload["content_v2"]["available"] is False
    assert "available" in payload["revision_forensics_v3"]
    assert payload["public_revision_registry"]["available"] is True
    assert payload["cheap_fusion_v1"]["available"] is False
    assert payload["cheap_fusion_v1"]["channels"] == ["content_v2", "revision_forensics_v3"]
    assert "available" in payload["whitebox"]
    assert payload["whitebox_discriminator"]["default_enabled"] is False
    assert payload["deep_fusion_v1"]["available"] is False
    assert payload["deep_fusion_v1"]["default_enabled"] is False
    assert payload["deep_fusion_v1"]["channels"] == ["cheap_fusion_v1", "whitebox_discriminator_v1"]
    assert payload["deep_fusion_v1"]["used_for_final_verdict"] is False


def test_config_describes_optional_audio_backed_review(monkeypatch, tmp_path) -> None:
    deep_path = tmp_path / "deep-fusion.json"
    deep_path.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("OSU_AI_DEEP_FUSION_MODEL", str(deep_path))
    with TestClient(create_app()) as client:
        payload = client.get("/api/config").json()

    review = payload["whitebox"]["audio_backed_deep_review"]
    assert review["available"] is True
    assert review["default_enabled"] is False
    assert review["used_for_final_verdict"] is False
    assert review["requires"] == ["audio", "raw whitebox", "whitebox discriminator"]
    assert payload["environment_variables"]["OSU_AI_DEEP_FUSION_MODEL"]


def test_whitebox_upload_configuration_and_temp_files(monkeypatch) -> None:
    import osu_ai_detector.web as web

    observed = {}

    class FakeWhiteboxEngine:
        def __init__(self, options):
            observed["options"] = options

        def score(self, beatmap_path, audio_path, *, candidate_interval_selection=None):
            observed["beatmap_exists_during_score"] = beatmap_path.is_file()
            observed["audio_exists_during_score"] = audio_path.is_file()
            observed["candidate_interval_selection"] = candidate_interval_selection
            return {
                "status": "ok",
                "coverage": {"token_count": 3},
                "checkpoints": [{
                    "checkpoint": "v31",
                    "status": "ok",
                    "coverage": {"token_count": 3},
                    "families": {},
                    "windows": [],
                }],
            }

        def close(self):
            observed["closed"] = True

        def availability(self):
            return {"available": True}

    monkeypatch.setattr(web, "WhiteboxEngine", FakeWhiteboxEngine)
    with TestClient(web.create_app()) as client:
        response = client.post(
            "/api/analyze",
            files=[
                ("files", ("sample.osu", disclosed_chart().encode(), "text/plain")),
                ("audio", ("song.mp3", b"fake-audio", "audio/mpeg")),
            ],
            data={
                "whitebox_enabled": "true",
                "whitebox_checkpoints": "v31,v32-mini",
                "whitebox_config": json.dumps({"temperature": 0.73, "top_p": 0.82}),
                "whitebox_start_ms": "1000",
                "whitebox_end_ms": "9000",
                "whitebox_max_windows": "2",
                "whitebox_include_token_details": "true",
                "whitebox_max_token_details_per_window": "17",
                "whitebox_device": "cpu",
                "whitebox_precision": "fp32",
                "whitebox_forward_batch_size": "3",
            },
        )
    assert response.status_code == 200
    channel = response.json()["reports"][0]["analysis_channels"]["whitebox"]
    assert channel["status"] == "ok"
    assert channel["enabled"] is True
    assert channel["audio_source"] == "uploaded"
    assert channel["used_for_final_verdict"] is False
    assert [item.config_name for item in observed["options"].checkpoints] == ["v31", "v32-mini"]
    assert observed["options"].temperature == 0.73
    assert observed["options"].top_p == 0.82
    assert observed["options"].start_ms == 1000
    assert observed["options"].end_ms == 9000
    assert observed["options"].max_windows == 2
    assert observed["options"].device == "cpu"
    assert observed["options"].precision == "fp32"
    assert observed["options"].forward_batch_size == 3
    assert observed["options"].include_token_details is True
    assert observed["options"].max_token_details_per_window == 17
    assert observed["beatmap_exists_during_score"] is True
    assert observed["audio_exists_during_score"] is True
    selection = observed["candidate_interval_selection"]
    assert selection["search_mode"] == "bounded_custom_raw_exploration"
    assert selection["calibration_eligible"] is False
    assert selection["selection_policy"]["windows_per_interval"] == 1
    assert all(1000 <= start < end <= 9000 for start, end in selection["intervals_ms"])
    assert channel["candidate_interval_selection"] == selection
    assert observed["closed"] is True


def test_whitebox_candidate_selection_binds_content_artifact_and_is_label_free(tmp_path) -> None:
    import osu_ai_detector.web as web

    path = tmp_path / "long.osu"
    path.write_text(long_human_chart(), encoding="utf-8")
    content_sha = "a" * 64
    report = {
        "analysis_channels": {
            "content_v2": {
                "available": True,
                "model_id": "content-fixture-v2",
                "calibrated": True,
                "windows": [
                    {"score": 0.95, "start_ms": 200000, "end_ms": 224000},
                    {"score": 0.75, "start_ms": 400000, "end_ms": 424000},
                ],
            }
        }
    }

    selection = web._whitebox_candidate_selection(
        path,
        report,
        web.WhiteboxRequest(enabled=True),
        content_model_sha256=content_sha,
    )

    assert selection["search_mode"] == "calibration_bound_label_free_auto_candidates"
    assert selection["calibration_eligible"] is True
    assert selection["label_free"] is True
    assert selection["content_model_id"] == "content-fixture-v2"
    assert selection["content_model_sha256"] == content_sha
    assert selection["selection_policy"]["windows_per_interval"] == 1
    assert selection["intervals_ms"]
    protocol = derive_search_protocol({
        "schema_version": WHITEBOX_RESULT_SCHEMA,
        "settings": {
            "precision": "bf16",
            "attention_implementation": "sdpa",
            "start_ms": None,
            "end_ms": None,
            "max_windows": None,
            "intervals_ms": selection["intervals_ms"],
            "windows_per_interval": 1,
            "forward_batch_size": 1,
        },
        "candidate_interval_selection": selection,
    })
    assert protocol["candidate_interval_selection"]["content_model_sha256"] == content_sha
    assert protocol["execution"]["forward_batch_size"] == 1


def test_whitebox_fallback_and_custom_search_are_bounded_not_whole_song(tmp_path) -> None:
    import osu_ai_detector.web as web

    path = tmp_path / "long.osu"
    path.write_text(long_human_chart(), encoding="utf-8")
    report = {"analysis_channels": {"content_v2": {"available": False, "reason": "missing"}}}

    fallback = web._whitebox_candidate_selection(
        path,
        report,
        web.WhiteboxRequest(enabled=True),
        content_model_sha256=None,
    )
    chart_start, chart_end = fallback["chart_object_range_ms"]
    assert fallback["search_mode"] == "safe_label_free_fallback"
    assert fallback["calibration_eligible"] is False
    assert fallback["selection_policy"]["windows_per_interval"] == 1
    assert fallback["total_selected_ms"] < chart_end - chart_start
    assert all(end - start <= 45000 for start, end in fallback["intervals_ms"])
    with pytest.raises(ValueError, match="content_model_id"):
        derive_search_protocol({
            "schema_version": WHITEBOX_RESULT_SCHEMA,
            "settings": {
                "precision": "bf16",
                "attention_implementation": "sdpa",
                "start_ms": None,
                "end_ms": None,
                "max_windows": None,
                "intervals_ms": fallback["intervals_ms"],
                "windows_per_interval": 1,
                "forward_batch_size": 1,
            },
            "candidate_interval_selection": fallback,
        })

    custom = web._whitebox_candidate_selection(
        path,
        report,
        web.WhiteboxRequest(enabled=True, start_ms=0, end_ms=20000, max_windows=2),
        content_model_sha256=None,
    )
    assert custom["search_mode"] == "bounded_custom_raw_exploration"
    assert custom["manual_search_overrides"] == {"start_ms": 0, "end_ms": 20000, "max_windows": 2}
    assert all(0 <= start < end <= 20000 for start, end in custom["intervals_ms"])
    assert "never the whole song" in custom["custom_range_filter"]["behavior_when_no_overlap"]
    with pytest.raises(ValueError, match="start_ms.*null"):
        derive_search_protocol({
            "schema_version": WHITEBOX_RESULT_SCHEMA,
            "settings": {
                "precision": "bf16",
                "attention_implementation": "sdpa",
                "start_ms": 0,
                "end_ms": 20000,
                "max_windows": 2,
                "intervals_ms": custom["intervals_ms"],
                "windows_per_interval": 1,
                "forward_batch_size": 1,
            },
            "candidate_interval_selection": custom,
        })


@pytest.mark.parametrize("batch_size", [0, 65, True])
def test_whitebox_forward_batch_size_validation(batch_size) -> None:
    import osu_ai_detector.web as web

    with pytest.raises(ValueError, match="forward_batch_size"):
        web.WhiteboxRequest.from_mapping({"forward_batch_size": batch_size})


def test_whitebox_forward_batch_size_api_rejects_out_of_range_value() -> None:
    with TestClient(create_app()) as client:
        response = client.post(
            "/api/analyze",
            files=[("files", ("sample.osu", disclosed_chart().encode(), "text/plain"))],
            data={"whitebox_forward_batch_size": "65"},
        )
    assert response.status_code == 422
    assert "forward_batch_size" in response.json()["detail"]


def test_whitebox_missing_audio_is_detailed_error_without_loading_model(monkeypatch) -> None:
    import osu_ai_detector.web as web

    class FakeWhiteboxEngine:
        def __init__(self, options):
            pass

        def score(self, *_, **__):
            raise AssertionError("score must not be called without audio")

        def close(self):
            pass

        def availability(self):
            return {"available": True}

    monkeypatch.setattr(web, "WhiteboxEngine", FakeWhiteboxEngine)
    with TestClient(web.create_app()) as client:
        response = client.post(
            "/api/analyze",
            files=[("files", ("sample.osu", disclosed_chart().encode(), "text/plain"))],
            data={"whitebox_enabled": "true", "whitebox_checkpoints": "v31"},
        )
    assert response.status_code == 200
    channel = response.json()["reports"][0]["analysis_channels"]["whitebox"]
    assert channel["status"] == "error"
    assert channel["error"]["type"] == "AudioRequired"


def test_deep_review_requires_whitebox_discriminator() -> None:
    with TestClient(create_app()) as client:
        response = client.post(
            "/api/analyze",
            files=[("files", ("sample.osu", disclosed_chart().encode(), "text/plain"))],
            data={
                "whitebox_enabled": "true",
                "whitebox_checkpoints": "v31",
                "deep_fusion_enabled": "true",
            },
        )
    assert response.status_code == 422
    assert "requires whitebox discriminator" in response.json()["detail"]


def test_deep_review_is_absent_when_audio_is_missing(monkeypatch) -> None:
    import osu_ai_detector.web as web

    class FakeWhiteboxEngine:
        def __init__(self, options):
            pass

        def score(self, *_, **__):
            raise AssertionError("score must not be called without audio")

        def close(self):
            pass

        def availability(self):
            return {"available": True}

    monkeypatch.setattr(web, "WhiteboxEngine", FakeWhiteboxEngine)
    with TestClient(web.create_app()) as client:
        response = client.post(
            "/api/analyze",
            files=[("files", ("sample.osu", disclosed_chart().encode(), "text/plain"))],
            data={
                "whitebox_enabled": "true",
                "whitebox_checkpoints": "v31",
                "whitebox_discriminator_enabled": "true",
                "deep_fusion_enabled": "true",
            },
        )
    assert response.status_code == 200
    report = response.json()["reports"][0]
    assert report["analysis_channels"]["whitebox"]["error"]["type"] == "AudioRequired"
    assert "deep_fusion_v1" not in report["analysis_channels"]
    assert response.json()["summary"]["deep_fusion_v1_status_counts"] == {}


def test_web_attaches_independent_deep_review_without_rewriting_verdict(monkeypatch, tmp_path) -> None:
    import osu_ai_detector.web as web

    observed = {}

    class FakeWhiteboxEngine:
        def __init__(self, options):
            pass

        def score(self, *_, **__):
            return {
                "status": "ok",
                "settings": {"temperature": 0.9, "top_p": 0.9},
                "checkpoints": [{
                    "checkpoint": "v31",
                    "config_name": "v31",
                    "status": "ok",
                    "checkpoint_identity": _checkpoint_identity("v31"),
                    "windows": [{
                        "window_index": 0,
                        "scored_interval_start_ms": 1000,
                        "scored_interval_end_ms": 2000,
                        "token_count": 10,
                        "families": {},
                    }],
                }],
            }

        def close(self):
            pass

        def availability(self):
            return {"available": True}

    def fake_deep_review(self, cheap_fusion, whitebox_discriminator, **kwargs):
        observed["cheap"] = cheap_fusion
        observed["whitebox"] = whitebox_discriminator
        observed["kwargs"] = kwargs
        return {
            "schema_version": "osu-ai-detector.deep-fusion-result/v1",
            "model_id": "web-deep-fixture",
            "model_path": str(tmp_path / "deep.json"),
            "status": "ok",
            "available": True,
            "decision_usable": True,
            "calibrated": True,
            "score": 1.75,
            "human_null_p_value": 0.004,
            "calibration_maps": 3000,
            "thresholds": {"elevated_np_fpr_1pct_delta_5pct": 1.1},
            "threshold_flags": {"elevated": True, "high": False},
            "threshold_guarantees": {"operator": ">"},
            "independent_deep_conclusion": "suspicious",
            "eligible_for_frozen_verdict_policy": True,
            "used_for_final_verdict": False,
            "channels": [{
                "channel": "cheap_fusion_v1",
                "raw_map_score": 0.8,
                "development_reference_maps": 100,
                "development_independent_groups": 30,
                "development_upper_tail_p": 0.02,
                "development_tail_surprisal": 1.7,
                "fusion_weight": 1.0,
                "weighted_contribution": 1.7,
                "base_calibrated": True,
            }],
            "base_model_binding": {},
            "observed_base_model_sha256": {},
            "training": {"protocol": "fixture"},
            "calibration_audit": {"protocol": "fixture"},
            "limitations": ["fixture"],
        }

    whitebox_path = _whitebox_artifact(tmp_path / "whitebox.json")
    deep_path = tmp_path / "deep.json"
    deep_path.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("OSU_AI_WHITEBOX_DISCRIMINATOR_MODEL", str(whitebox_path))
    monkeypatch.setenv("OSU_AI_DEEP_FUSION_MODEL", str(deep_path))
    monkeypatch.setenv("OSU_AI_CONTENT_MODEL", str(tmp_path / "missing-content.json"))
    monkeypatch.setenv("OSU_AI_FORENSIC_MODEL", str(tmp_path / "missing-forensic.json"))
    monkeypatch.setattr(web, "WhiteboxEngine", FakeWhiteboxEngine)
    monkeypatch.setattr(web.Detector, "analyze_deep_fusion", fake_deep_review)
    human_chart = disclosed_chart().replace("Creator:Mapperatorinator", "Creator:human")

    with TestClient(web.create_app()) as client:
        response = client.post(
            "/api/analyze",
            files=[
                ("files", ("sample.osu", human_chart.encode(), "text/plain")),
                ("audio", ("song.mp3", b"fake-audio", "audio/mpeg")),
            ],
            data={
                "whitebox_enabled": "true",
                "whitebox_checkpoints": "v31",
                "whitebox_discriminator_enabled": "true",
                "deep_fusion_enabled": "true",
            },
        )

    assert response.status_code == 200
    payload = response.json()
    report = payload["reports"][0]
    deep = report["analysis_channels"]["deep_fusion_v1"]
    assert report["verdict"] == "inconclusive"
    assert deep["independent_deep_conclusion"] == "suspicious"
    assert deep["used_for_final_verdict"] is False
    assert deep["independent_result_only"] is True
    assert deep["map_only_verdict_unchanged"] is True
    assert deep["audio_required_and_present"] is True
    assert report["analysis_channels"]["whitebox"]["deep_fusion"] == deep
    assert payload["summary"]["deep_fusion_v1_status_counts"] == {"ok": 1}
    assert payload["detector"]["deep_fusion_model_enabled"] is True
    assert observed["whitebox"]["status"] == "ok"
    assert observed["kwargs"]["whitebox_model_path"] == whitebox_path


def test_web_protocol_mismatch_abstains_whitebox_and_deep_without_rewriting_verdict(
    monkeypatch, tmp_path
) -> None:
    import osu_ai_detector.web as web

    class FakeWhiteboxEngine:
        def __init__(self, options):
            pass

        def score(self, *_, **__):
            # The calibrated artifact requires v31 + the mainstream v32 full
            # checkpoint.  Returning only v31 must fail closed.
            return {
                "schema_version": WHITEBOX_RESULT_SCHEMA,
                "status": "ok",
                "settings": {"temperature": 0.9, "top_p": 0.9},
                "checkpoints": [{
                    "checkpoint": "v31",
                    "config_name": "v31",
                    "status": "ok",
                    "checkpoint_identity": _checkpoint_identity("v31"),
                    "windows": [{
                        "window_index": 0,
                        "scored_interval_start_ms": 1000,
                        "scored_interval_end_ms": 2000,
                        "token_count": 10,
                        "families": {},
                    }],
                }],
            }

        def close(self):
            pass

        def availability(self):
            return {"available": True}

    whitebox_path = _calibrated_whitebox_artifact(tmp_path / "whitebox-calibrated.json")
    cheap_path = tmp_path / "invalid-but-hashed-cheap.json"
    cheap_path.write_text("{}", encoding="utf-8")
    deep_path = _deep_artifact(tmp_path / "deep.json", cheap_path, whitebox_path)
    monkeypatch.setenv("OSU_AI_WHITEBOX_DISCRIMINATOR_MODEL", str(whitebox_path))
    monkeypatch.setenv("OSU_AI_FUSION_MODEL", str(cheap_path))
    monkeypatch.setenv("OSU_AI_DEEP_FUSION_MODEL", str(deep_path))
    monkeypatch.setenv("OSU_AI_CONTENT_MODEL", str(tmp_path / "missing-content.json"))
    monkeypatch.setenv("OSU_AI_FORENSIC_MODEL", str(tmp_path / "missing-forensic.json"))
    monkeypatch.setattr(web, "WhiteboxEngine", FakeWhiteboxEngine)
    human_chart = disclosed_chart().replace("Creator:Mapperatorinator", "Creator:human")

    with TestClient(web.create_app()) as client:
        response = client.post(
            "/api/analyze",
            files=[
                ("files", ("sample.osu", human_chart.encode(), "text/plain")),
                ("audio", ("song.mp3", b"fake-audio", "audio/mpeg")),
            ],
            data={
                "whitebox_enabled": "true",
                "whitebox_checkpoints": "v31",
                "whitebox_discriminator_enabled": "true",
                "deep_fusion_enabled": "true",
            },
        )

    assert response.status_code == 200
    payload = response.json()
    report = payload["reports"][0]
    discriminator = report["analysis_channels"]["whitebox"]["discriminator"]
    deep = report["analysis_channels"]["deep_fusion_v1"]
    assert report["verdict"] == "inconclusive"
    assert discriminator["status"] == "abstain"
    assert discriminator["decision_usable"] is False
    assert discriminator["aggregate"]["ranking_score"] is not None
    assert discriminator["calibration"]["human_null_p_value"] is None
    assert discriminator["calibration_protocol_audit"]["missing_checkpoints"] == ["v32"]
    assert deep["status"] == "abstain"
    assert deep["independent_deep_conclusion"] == "abstain"
    assert deep["used_for_final_verdict"] is False
    assert deep["map_only_verdict_unchanged"] is True
    assert payload["summary"]["whitebox_discriminator_status_counts"] == {"abstain": 1}
    assert payload["summary"]["deep_fusion_v1_status_counts"] == {"abstain": 1}


def test_web_missing_whitebox_discriminator_is_explicit_not_numeric_zero(monkeypatch, tmp_path) -> None:
    import osu_ai_detector.web as web

    class FakeWhiteboxEngine:
        def __init__(self, options):
            pass

        def score(self, *_, **__):
            return {"status": "ok", "settings": {}, "checkpoints": []}

        def close(self):
            pass

        def availability(self):
            return {"available": True}

    missing = tmp_path / "missing-whitebox-discriminator.json"
    monkeypatch.setenv("OSU_AI_WHITEBOX_DISCRIMINATOR_MODEL", str(missing))
    monkeypatch.setattr(web, "WhiteboxEngine", FakeWhiteboxEngine)
    with TestClient(web.create_app()) as client:
        response = client.post(
            "/api/analyze",
            files=[
                ("files", ("sample.osu", disclosed_chart().encode(), "text/plain")),
                ("audio", ("song.mp3", b"fake-audio", "audio/mpeg")),
            ],
            data={
                "whitebox_enabled": "true",
                "whitebox_checkpoints": "v31",
                "whitebox_discriminator_enabled": "true",
            },
        )
    discriminator = response.json()["reports"][0]["analysis_channels"]["whitebox"]["discriminator"]
    assert response.status_code == 200
    assert discriminator["status"] == "unavailable"
    assert discriminator["available"] is False
    assert discriminator["aggregate"] is None
    assert discriminator["used_for_final_verdict"] is False
    assert str(missing) in discriminator["reason"]


def test_web_applies_whitebox_discriminator_and_returns_window_details(monkeypatch, tmp_path) -> None:
    import osu_ai_detector.web as web

    class FakeWhiteboxEngine:
        def __init__(self, options):
            pass

        def score(self, *_, **__):
            return {
                "status": "ok",
                "settings": {"temperature": 0.9, "top_p": 0.9},
                "checkpoints": [{
                    "checkpoint": "v31",
                    "config_name": "v31",
                    "status": "ok",
                    "windows": [{
                        "window_index": 0,
                        "scored_interval_start_ms": 1000,
                        "scored_interval_end_ms": 2000,
                        "token_count": 10,
                        "families": {},
                    }],
                }],
            }

        def close(self):
            pass

        def availability(self):
            return {"available": True}

    model = _whitebox_artifact(tmp_path / "whitebox.json")
    monkeypatch.setenv("OSU_AI_WHITEBOX_DISCRIMINATOR_MODEL", str(model))
    monkeypatch.setenv("OSU_AI_CONTENT_MODEL", str(tmp_path / "missing-content.json"))
    monkeypatch.setenv("OSU_AI_FORENSIC_MODEL", str(tmp_path / "missing-forensic.json"))
    monkeypatch.setattr(web, "WhiteboxEngine", FakeWhiteboxEngine)
    human_chart = disclosed_chart().replace("Creator:Mapperatorinator", "Creator:human")
    with TestClient(web.create_app()) as client:
        response = client.post(
            "/api/analyze",
            files=[
                ("files", ("sample.osu", human_chart.encode(), "text/plain")),
                ("audio", ("song.mp3", b"fake-audio", "audio/mpeg")),
            ],
            data={
                "whitebox_enabled": "true",
                "whitebox_checkpoints": "v31",
                "whitebox_discriminator_enabled": "true",
            },
        )
    payload = response.json()
    discriminator = payload["reports"][0]["analysis_channels"]["whitebox"]["discriminator"]
    assert response.status_code == 200
    assert payload["reports"][0]["verdict"] == "inconclusive"
    assert discriminator["status"] == "ok"
    assert discriminator["available"] is True
    assert discriminator["uncalibrated"] is True
    assert discriminator["aggregate"]["ranking_score"] > 0.5
    assert discriminator["calibration"]["calibrated"] is False
    assert discriminator["used_for_final_verdict"] is False
    assert discriminator["windows"][0]["raw_features"]
    assert discriminator["windows"][0]["missing_features"]
    assert discriminator["windows"][0]["top_contributions"]


def test_osz_audiofilename_is_extracted_for_whitebox(monkeypatch) -> None:
    import osu_ai_detector.web as web

    observed = {}

    class FakeWhiteboxEngine:
        def __init__(self, options):
            pass

        def score(self, beatmap_path, audio_path, *, candidate_interval_selection=None):
            observed["audio"] = audio_path.read_bytes()
            observed["candidate_interval_selection"] = candidate_interval_selection
            return {"status": "ok", "coverage": {"token_count": 0}, "checkpoints": []}

        def close(self):
            pass

        def availability(self):
            return {"available": True}

    monkeypatch.setattr(web, "WhiteboxEngine", FakeWhiteboxEngine)
    chart = disclosed_chart().replace("[General]\nMode:0", "[General]\nAudioFilename:song.mp3\nMode:0")
    archive_bytes = io.BytesIO()
    with zipfile.ZipFile(archive_bytes, "w") as archive:
        archive.writestr("map.osu", chart)
        archive.writestr("song.mp3", b"osz-audio")
    with TestClient(web.create_app()) as client:
        response = client.post(
            "/api/analyze",
            files=[("files", ("set.osz", archive_bytes.getvalue(), "application/zip"))],
            data={"whitebox_enabled": "true", "whitebox_checkpoints": "v31"},
        )
    assert response.status_code == 200
    channel = response.json()["reports"][0]["analysis_channels"]["whitebox"]
    assert channel["audio_source"] == "osz"
    assert observed["audio"] == b"osz-audio"


def test_local_audio_path_is_disabled_by_default() -> None:
    with TestClient(create_app()) as client:
        response = client.post(
            "/api/analyze",
            files=[("files", ("sample.osu", disclosed_chart().encode(), "text/plain"))],
            data={
                "whitebox_enabled": "true",
                "whitebox_checkpoints": "v31",
                "whitebox_audio_path": __file__,
            },
        )
    assert response.status_code == 422
    assert "OSU_AI_AUDIO_ROOTS" in response.json()["detail"]


@pytest.mark.skip(reason="superseded by the compact streamed UI contract")
def test_single_page_ui_has_beginner_flow_and_progressive_advanced_controls() -> None:
    with TestClient(create_app()) as client:
        page = client.get("/").text

    assert 'lang="zh-CN"' in page
    assert 'id="dropZone"' in page
    assert 'id="modePaste"' in page
    assert 'id="pasteContent"' in page
    assert "把 .osu 或 .osz 拖到这里" in page
    assert "开始检测" in page
    assert "文件只在本次请求的临时目录中处理" in page
    assert "常规分析通常较快" in page
    assert '<details id="advancedSettings"' in page
    assert "常规检测不需要音频，也不需要调整任何参数" in page
    assert "三步完成一次可靠的初筛" in page
    assert 'id="glossary"' in page
    assert "人工参照 p 值" in page
    assert "还没有检测结果" in page
    assert 'id="batchState"' in page
    assert "浏览器已取消等待" in page

    # Advanced fields keep the existing API-compatible identifiers while using
    # plain-language labels and reasonable defaults.
    assert 'id="content"' in page
    assert 'id="forensic"' in page
    assert 'id="registry"' in page
    assert 'id="fusion"' in page
    assert 'id="wb"' in page
    assert 'id="wbDisc"' in page
    assert 'id="deepFusion"' in page
    assert 'id="reviewMode"' in page
    assert 'value="quick" selected' in page
    assert 'value="strict"' in page
    assert 'id="forwardBatch"' in page
    assert 'max="64"' in page
    assert 'value="v32-mini"' in page
    assert 'value="v32"' in page
    assert 'value="v31" checked' in page
    assert "耗时深度分析（白盒）" in page
    assert "逐 token" in page
    assert "音频增强复核" in page
    assert "不会覆盖上方常规结论" in page
    assert "快速探索" in page
    assert "严格复核" in page
    assert "自动挑选片段" in page
    assert "完整协议核对会弃权" in page

    # The two plain-language presets are behavioral guarantees, not merely
    # labels in the form.  Quick review is deliberately raw V31 exploration;
    # strict review restores the exact five-checkpoint discriminator protocol.
    preset_start = page.index("function applyReviewMode(mode)")
    preset_end = page.index("function markCustomReview()", preset_start)
    preset_source = page[preset_start:preset_end]
    strict_source, quick_source = preset_source.split('} else if (mode === "quick")', 1)
    assert '$$(".ckpt").forEach(function (input) { input.checked = true; });' in strict_source
    assert '$("#wbDisc").checked = true;' in strict_source
    assert '$("#start").value = "";' in strict_source
    assert '$("#end").value = "";' in strict_source
    assert '$("#maxWindows").value = "";' in strict_source
    assert '$("#temperature").value = "0.9";' in strict_source
    assert '$("#topP").value = "0.9";' in strict_source
    assert '$("#forwardBatch").value = "1";' in strict_source
    assert '$("#precision").value = "bf16";' in strict_source
    assert 'input.checked = input.value === "v31";' in quick_source
    assert '$("#wbDisc").checked = false;' in quick_source
    assert '$("#deepFusion").checked = false;' in quick_source


@pytest.mark.skip(reason="superseded by compact cards and per-map report shards")
def test_single_page_ui_explains_verdict_provenance_and_keeps_full_details() -> None:
    with TestClient(create_app()) as client:
        page = client.get("/").text

    # The conclusion explicitly separates exact historical file identity from
    # statistical inference and states what a result cannot establish.
    assert "结论来源：精确历史文件身份命中" in page
    assert "结论来源：已校准综合统计检测" in page
    assert "历史文件精确命中与统计检测是两类不同证据" in page
    assert "不要把该标签传播到同 Beatmap ID 的新版文件" in page
    assert "没有命中不等于证明为人工制作" in page
    assert "任何分数都不是“由 AI 制作”的概率" in page
    assert "发现了什么" in page
    assert "没有发现什么" in page
    assert "这不代表什么" in page
    assert "建议下一步" in page

    # Every requested technical layer has a renderer and raw JSON remains
    # available for lossless inspection.
    for label in (
        "公开历史文件核对",
        "综合统计判断",
        "谱面内容分析",
        "生成痕迹分析",
        "耗时深度分析（白盒）",
        "本次检查了哪些片段",
        "自动选区完整记录",
        "白盒结果二次评分",
        "搜索协议逐字段差异",
        "内容模型实际文件 SHA-256",
        "音频增强复核",
        "独立复核 · 不覆盖常规结论",
        "两个证据通道如何形成复核分数",
        "模型绑定与实际文件哈希",
        "模型、tokenizer 与修订身份",
        "完整快照 SHA-256",
        "本次触发",
        "最终决策与基础证据审计",
        "最终基础证据列表",
        "限制与注意事项",
        "阈值与校准保证",
        "逐窗口结果",
        "模型绑定与哈希",
        "完整 API 响应 JSON",
        "这张谱面的完整报告 JSON",
    ):
        assert label in page


@pytest.mark.skip(reason="superseded by the new accessible streamed UI contract")
def test_single_page_ui_is_accessible_self_contained_and_not_mojibake() -> None:
    with TestClient(create_app()) as client:
        response = client.get("/")
        page = response.text

    assert 'class="skip-link"' in page
    assert 'aria-live="polite"' in page
    assert 'role="status"' in page
    assert 'role="button" tabindex="0"' in page
    assert 'role="progressbar"' in page
    assert 'aria-busy' in page
    assert "prefers-reduced-motion" in page
    assert "@media (max-width: 760px)" in page
    assert "https://" not in page
    assert "http://" not in page
    assert "localStorage" not in page
    for mojibake in ("妫€", "鐧界洅", "鍒嗘瀽", "閫氶亾", "涓嶅彲鐢"):
        assert mojibake not in page
    assert "default-src 'none'" in response.headers["content-security-policy"]
    assert response.headers["x-content-type-options"] == "nosniff"


def _wait_for_job(client: TestClient, job_id: str, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        payload = client.get(f"/api/jobs/{job_id}").json()
        if payload["progress"]["status"] in {"complete", "failed", "cancelled"}:
            return payload
        time.sleep(0.02)
    raise AssertionError("analysis job did not finish")


def test_streamed_job_returns_compact_cards_and_individual_report_shards() -> None:
    with TestClient(create_app()) as client:
        response = client.post(
            "/api/jobs",
            files=[
                ("files", ("one.osu", disclosed_chart().encode(), "text/plain")),
                (
                    "files",
                    ("two.osu", disclosed_chart().replace("Title:test", "Title:two").encode(), "text/plain"),
                ),
            ],
            data={"whitebox_config": '{"enabled":false}'},
        )
        assert response.status_code == 202
        created = response.json()
        assert created["scheduling"] == "checkpoint-major"
        final = _wait_for_job(client, created["job_id"])
        assert final["progress"]["status"] == "complete"
        assert final["result_count"] == 2
        compact = client.get(created["results_url"]).json()["results"]
        assert len(compact) == 2
        assert "reasons" in compact[0]
        assert "reports" not in final
        detail = client.get(f"{created['results_url']}/0")
        assert detail.status_code == 200
        assert detail.json()["path"] == "one.osu"
        events = client.get(created["events_url"]).text
        assert "event: result" in events
        assert "event: complete" in events


def test_streamed_job_exposes_four_independent_methods_without_overall_verdict() -> None:
    with TestClient(create_app()) as client:
        response = client.post(
            "/api/jobs",
            files=[("files", ("one.osu", disclosed_chart().encode(), "text/plain"))],
            data={"selected_methods": '["source"]', "whitebox_config": '{"enabled":false}'},
        )
        assert response.status_code == 202
        final = _wait_for_job(client, response.json()["job_id"])
        compact = client.get(response.json()["results_url"]).json()["results"][0]
        events = client.get(response.json()["events_url"]).text

    assert final["selected_methods"] == ["source"]
    assert set(compact["methods"]) == {"source"}
    assert "verdict" not in compact
    assert compact["methods"]["source"]["label"] == "Explicit match"
    assert "event: method_result" in events


def test_whitebox_requires_manual_audio_when_exact_osz_path_is_missing() -> None:
    chart = disclosed_chart().replace("Mode:0", "AudioFilename: audio.mp3\nMode:0")
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as archive:
        archive.writestr("maps/chart.osu", chart)
        # A basename match elsewhere must not be guessed.
        archive.writestr("audio.mp3", b"audio")

    with TestClient(create_app()) as client:
        response = client.post(
            "/api/jobs",
            files=[("files", ("broken.osz", payload.getvalue(), "application/zip"))],
            data={"selected_methods": '["whitebox"]'},
        )

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "manual_audio_selection_required"
    assert response.json()["detail"]["requested_audio"] == ["audio.mp3"]


def test_99th_human_reference_percentile_is_near_threshold_not_green() -> None:
    import osu_ai_detector.web as web

    report = {
        "path": "map.osu",
        "analysis_channels": {
            "content_v2": {
                "available": True,
                "decision_usable": True,
                "score": 0.4,
                "human_null_p_value": 0.01,
                "thresholds": {"elevated_np_fpr_1pct_delta_5pct": 0.5, "high_np_fpr_0_1pct_delta_5pct": 0.8},
                "threshold_flags": {"elevated": False, "high": False},
                "top_evidence": [],
            }
        },
    }
    card = web._compact_method(report, 0, "content")

    assert card["percentile"] == 99.0
    assert card["state"] == "near"
    assert card["tone"] == "yellow"
    assert card["label"] == "Near threshold"


def test_reason_details_separate_raw_values_from_model_impact() -> None:
    import osu_ai_detector.web as web

    channel = {
        "source_anchored_positive_evidence": [
            {
                "feature": "space_anchor_entropy_mod4",
                "family": "decoder_coordinate_grid",
                "value": 0.0,
                "contribution": 0.0959,
                "window_start_ms": 264000,
                "window_end_ms": 288000,
            },
            {
                "feature": "timing_sv_quantized_001",
                "family": "sv_float_postprocessor",
                "value": 0.0,
                "contribution": 0.0489,
                "window_start_ms": 272000,
                "window_end_ms": 296000,
            },
            {
                "feature": "file_trailing_colon",
                "family": "serialization_template",
                "value": 1.0,
                "contribution": 0.0430,
                "window_start_ms": 272000,
                "window_end_ms": 296000,
            },
        ]
    }

    reasons = web._positive_reasons("forensic", channel)

    assert [row["label"] for row in reasons] == [
        "Coordinate-grid trace",
        "Timing-quantization trace",
        "File-template trace",
    ]
    assert [row["value"] for row in reasons] == [0.0, 0.0, 1.0]
    assert [row["contribution"] for row in reasons] == [0.0959, 0.0489, 0.043]
    assert reasons[0]["observation"] == "Grid-residue entropy 0.0000"
    assert reasons[1]["observation"] == "0.01-step matches 0.0%"
    assert reasons[2]["observation"] == "Line-ending template matches 100.0%"
    assert all(row["impact"] == "increase" for row in reasons)
    assert "not raw value" in reasons[0]["detail"]
    assert "direction" not in reasons[0]


def test_unusable_whitebox_card_exposes_the_protocol_failure_reason() -> None:
    import osu_ai_detector.web as web

    reason = "checkpoint model/tokenizer identities do not match the calibrated artifacts"
    report = {
        "path": "map.osu",
        "analysis_channels": {
            "whitebox": {
                "discriminator": {
                    "status": "abstain",
                    "decision_usable": False,
                    "aggregate": {"ranking_score": 1.0},
                    "calibration": {"calibrated": False, "reason": reason, "human_null_size": 3000},
                    "calibration_protocol_audit": {
                        "identity_mismatches": [{"checkpoint": "v32"}],
                    },
                }
            }
        },
    }

    card = web._compact_method(report, 0, "whitebox")

    assert card["state"] == "unable"
    assert card["score"] == 1.0
    assert card["technical"]["calibration_reason"] == reason
    assert card["technical"]["protocol_mismatch_checkpoints"] == ["v32"]


def test_derived_whitebox_cache_is_bounded_and_contains_no_uploads(tmp_path) -> None:
    import osu_ai_detector.web as web

    settings = web.WebSettings(cache_root=tmp_path, cache_max_bytes=1024 * 1024)
    channel = {
        "status": "ok",
        "checkpoints": [{"checkpoint": "v29", "status": "ok"}],
        "discriminator": {"status": "ok", "decision_usable": True},
    }
    web._write_whitebox_cache(settings, "a" * 64, channel)
    restored = web._read_whitebox_cache(settings, "a" * 64)

    assert restored == channel
    with TestClient(create_app()) as client:
        # The public status contract explicitly distinguishes derived cache from source uploads.
        status = client.get("/api/cache").json()
    assert status["max_bytes"] == 20 * 1024 * 1024 * 1024
    assert status["contains_original_uploads"] is False


def test_streamed_whitebox_scheduler_is_checkpoint_major(monkeypatch) -> None:
    import osu_ai_detector.web as web

    calls: list[tuple[str, str]] = []
    initialized: list[tuple[str, ...]] = []

    class FakeWhiteboxEngine:
        def __init__(self, options):
            names = tuple(checkpoint.config_name for checkpoint in options.checkpoints)
            initialized.append(names)
            self.checkpoint = names[0]

        def score(self, beatmap_path, audio_path, *, candidate_interval_selection=None):
            calls.append((self.checkpoint, beatmap_path.name))
            return {
                "enabled": True,
                "status": "ok",
                "availability": {
                    "available": True,
                    "checkpoint_configs": {self.checkpoint: True},
                },
                "settings": {},
                "checkpoints": [
                    {
                        "checkpoint": self.checkpoint,
                        "status": "ok",
                        "coverage": {"token_count": 1},
                    }
                ],
            }

        def close(self):
            pass

        def availability(self):
            return {"available": True}

    monkeypatch.setattr(web, "WhiteboxEngine", FakeWhiteboxEngine)
    monkeypatch.setattr(
        web,
        "_whitebox_candidate_selection",
        lambda *args, **kwargs: {"status": "ok"},
    )
    with TestClient(web.create_app()) as client:
        response = client.post(
            "/api/jobs",
            files=[
                ("files", ("one.osu", disclosed_chart().encode(), "text/plain")),
                (
                    "files",
                    ("two.osu", disclosed_chart().replace("Title:test", "Title:two").encode(), "text/plain"),
                ),
                ("audio", ("audio.mp3", b"audio", "audio/mpeg")),
            ],
            data={
                "whitebox_config": json.dumps(
                    {
                        "enabled": True,
                        "checkpoints": ["v29", "v30"],
                        "discriminator_enabled": False,
                    }
                )
            },
        )
        final = _wait_for_job(client, response.json()["job_id"])
    assert final["progress"]["status"] == "complete"
    assert initialized == [("v29",), ("v30",)]
    assert calls == [
        ("v29", "map-00000.osu"),
        ("v29", "map-00001.osu"),
        ("v30", "map-00000.osu"),
        ("v30", "map-00001.osu"),
    ]


def test_single_page_ui_is_compact_streamed_and_progressive() -> None:
    with TestClient(create_app()) as client:
        response = client.get("/")
        page = response.text

    assert 'lang="en"' in page
    assert 'id="dropZone"' in page and 'id="modePaste"' in page
    for label in (
        "Source Provenance Check",
        "Mapperatorinator Model Agreement",
        "Generator Trace Check",
        "Mapping Structure Check",
    ):
        assert label in page
    assert "no overall verdict" in page
    assert "not an AI-authorship probability" in page
    assert "Decision details" in page
    assert "not by raw value" in page
    assert "The meaning of 0 and 1 differs between metrics" in page
    assert "Raises ${r.contribution" in page
    assert "function scoreNumber" in page
    assert "strictly greater than this calibrated threshold" in page
    assert "prevent values close to 1 from being misrepresented as 1.0000" in page
    assert 'data-tooltip=' in page
    assert "Download technical JSON" in page and "Download HTML report" in page
    assert '<details class="advanced"' in page
    assert "EventSource" in page
    assert "fetch('/api/jobs'" in page
    assert "/api/analyze" not in page
    assert "JSON.stringify(report, null, 2)" not in page
    assert "Results stream to the page per beatmap and per check" in page
    assert "each model is loaded once and processes the whole batch" in page
    assert "If that path is missing, select the audio manually" in page
    assert "CPU execution is supported but may be extremely slow" in page
    assert "linear-gradient" not in page
    assert "box-shadow" not in page
    for checkpoint in ("v29", "v30", "v31", "v32", "v32-mini"):
        assert f"'{checkpoint}'" in page
    assert 'class="skip-link"' in page
    assert 'aria-live="polite"' in page
    assert 'role="status"' in page
    assert 'role="progressbar"' in page
    assert 'aria-busy="false"' in page
    assert "prefers-reduced-motion" in page
    assert "@media (max-width: 680px)" in page
    assert "https://" not in page and "http://" not in page
    assert "localStorage" not in page
    assert "default-src 'none'" in response.headers["content-security-policy"]
    assert response.headers["x-content-type-options"] == "nosniff"


def test_runtime_profile_is_explicit_and_validated(monkeypatch) -> None:
    monkeypatch.setenv("OSU_AI_WEB_PROFILE", "audio-review")
    with TestClient(create_app()) as client:
        assert client.get("/api/health").json()["runtime_profile"] == "audio-review"
        assert client.get("/api/config").json()["runtime_profile"] == "audio-review"

    monkeypatch.setenv("OSU_AI_WEB_PROFILE", "unknown")
    with pytest.raises(ValueError, match="OSU_AI_WEB_PROFILE"):
        create_app()


def test_one_click_scripts_pin_the_intended_conda_profiles() -> None:
    root = Path(__file__).resolve().parents[1]
    map_only = (root / "start_web_conda.ps1").read_text(encoding="utf-8")
    audio = (root / "start_web_audio_review.ps1").read_text(encoding="utf-8")
    map_only_bat = (root / "start_web_conda.bat").read_text(encoding="utf-8")
    audio_bat = (root / "start_web_audio_review.bat").read_text(encoding="utf-8")

    assert '.conda\\python.exe' in map_only
    assert 'OSU_AI_WEB_PROFILE = "map-only"' in map_only
    assert '.conda-gen\\python.exe' in audio
    assert 'OSU_AI_WEB_PROFILE = "audio-review"' in audio
    assert "OSU_AI_WEB_PROFILE=map-only" in map_only_bat
    assert "OSU_AI_WEB_PROFILE=audio-review" in audio_bat
    for script in (map_only, audio, map_only_bat, audio_bat):
        assert "osu_ai_detector.web_cli" in script


def test_recorded_real_browser_e2e_is_synthetic_gpu_free_and_passed() -> None:
    root = Path(__file__).resolve().parents[1]
    report = json.loads((root / "artifacts" / "web_e2e_report.json").read_text(encoding="utf-8"))

    assert report["passed"] is True
    assert report["synthetic_input_only"] is True
    assert report["final_test_accessed"] is False
    assert report["gpu_visible_to_server"] is False
    assert all(report["assertions"].values())
    for relative in report["screenshots"]:
        data = (root / relative).read_bytes()
        assert data.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(data) > 10_000
