from __future__ import annotations

"""Calibrate the complete frozen cheap+white-box statistic on 3000 humans."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from calibrate_content_detector import _np_threshold, _quantile  # noqa: E402
from osu_ai_detector.deep_fusion import (  # noqa: E402
    CHANNELS,
    SCHEMA_VERSION,
    DeepFusionModel,
    combine_surprisals,
    tail_surprisal,
)
from osu_ai_detector.fusion import (  # noqa: E402
    CHANNELS as CHEAP_CHANNELS,
    combine_surprisals as combine_cheap_surprisals,
    tail_surprisal as cheap_tail_surprisal,
)
from osu_ai_detector.whitebox_model import (  # noqa: E402
    canonical_checkpoint_identity,
    canonical_checkpoint_settings,
    checkpoint_identities_sha256,
    checkpoint_settings_sha256,
)


CALIBRATION_REPORT_SCHEMA = "osu-ai-detector.deep-fusion-calibration-report/v1"
TRAINING_REPORT_SCHEMA = "osu-ai-detector.deep-fusion-training-report/v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_object(path: Path, name: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read {name} JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    return value


def _finite(value: Any, context: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{context} must be numeric") from exc
    if not math.isfinite(result):
        raise ValueError(f"{context} must be finite")
    return result


def _positive_int(value: Any, context: str) -> int:
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{context} must be an integer") from exc
    if result <= 0:
        raise ValueError(f"{context} must be positive")
    return result


def _sha(value: Any, context: str) -> str:
    result = str(value or "").strip().casefold()
    if len(result) != 64 or any(character not in "0123456789abcdef" for character in result):
        raise ValueError(f"{context} must be a SHA-256")
    return result


def _identity(set_id: Any, beatmap_id: Any, sha256: Any, context: str) -> tuple[int, int, str]:
    return (
        _positive_int(set_id, f"{context}.set_id"),
        _positive_int(beatmap_id, f"{context}.beatmap_id"),
        _sha(sha256, f"{context}.sha256"),
    )


def load_human_manifest(
    path: Path, expected_maps: int
) -> tuple[dict[tuple[int, int, str], dict[str, Any]], dict[str, Any]]:
    value = _json_object(path, "preregistered human manifest")
    if int(value.get("schema_version", 0)) != 1:
        raise ValueError("unsupported preregistered human manifest schema")
    records = value.get("records")
    if not isinstance(records, list):
        raise ValueError("human manifest has no records list")
    selected = [row for row in records if isinstance(row, Mapping) and row.get("split") == "calibration"]
    if expected_maps and len(selected) != expected_maps:
        raise ValueError(f"expected {expected_maps} calibration manifest rows, observed {len(selected)}")
    result: dict[tuple[int, int, str], dict[str, Any]] = {}
    set_ids: set[int] = set()
    for index, row in enumerate(selected):
        if row.get("status") != "verified":
            raise ValueError(f"human calibration manifest row {index} is not verified")
        identity = _identity(row.get("set_id"), row.get("beatmap_id"), row.get("sha256"), f"human row {index}")
        if identity in result or identity[0] in set_ids:
            raise ValueError(f"human calibration manifest is not one exact revision per BeatmapSetID: {identity}")
        if "final_test" in str(row.get("path") or "").replace("\\", "/").casefold():
            raise ValueError(f"final-test path appeared in calibration identity {identity}")
        set_ids.add(identity[0])
        result[identity] = dict(row)
    if not result:
        raise ValueError("human manifest has no verified calibration identities")
    return result, {
        "path": str(path.resolve()),
        "sha256": _sha256(path),
        "records": len(result),
        "independent_sets": len(set_ids),
        "split": "calibration",
    }


def load_audio_manifest(
    path: Path,
    source_manifest_sha256: str,
    expected_identities: set[tuple[int, int, str]],
) -> tuple[dict[tuple[int, int, str], dict[str, Any]], dict[str, Any]]:
    value = _json_object(path, "white-box human-audio manifest")
    if int(value.get("schema_version", 0)) != 1:
        raise ValueError("unsupported white-box human-audio manifest schema")
    if value.get("source_split") != "calibration":
        raise ValueError("white-box audio manifest is not explicitly the calibration split")
    if str(value.get("source_manifest_sha256") or "").casefold() != source_manifest_sha256:
        raise ValueError("white-box audio manifest is not bound to the supplied preregistered human manifest")
    records = value.get("records")
    if not isinstance(records, list):
        raise ValueError("white-box audio manifest has no records")
    result: dict[tuple[int, int, str], dict[str, Any]] = {}
    for index, row in enumerate(records):
        if not isinstance(row, Mapping):
            raise ValueError(f"audio manifest row {index} is not an object")
        if row.get("split") != "calibration" or row.get("status") != "verified":
            raise ValueError(f"audio manifest row {index} is not verified calibration data")
        chart = row.get("chart")
        audio = row.get("audio")
        if not isinstance(chart, Mapping) or not isinstance(audio, Mapping):
            raise ValueError(f"audio manifest row {index} lacks chart/audio audit objects")
        identity = _identity(
            row.get("set_id"), row.get("beatmap_id"), chart.get("sha256"), f"audio row {index}"
        )
        if identity in result:
            raise ValueError(f"duplicate identity in audio manifest: {identity}")
        expected_chart = str(row.get("expected_chart_sha256") or "").casefold()
        if expected_chart != identity[2]:
            raise ValueError(f"audio manifest exact chart revision mismatch: {identity}")
        _sha(audio.get("sha256"), f"audio row {index}.audio.sha256")
        result[identity] = dict(row)
    if set(result) != expected_identities:
        missing = sorted(expected_identities - set(result))
        extra = sorted(set(result) - expected_identities)
        raise ValueError(
            f"audio manifest coverage differs from human calibration identities (missing={missing[:3]}, extra={extra[:3]})"
        )
    return result, {
        "path": str(path.resolve()),
        "sha256": _sha256(path),
        "source_manifest_sha256": source_manifest_sha256,
        "records": len(result),
        "independent_sets": len({identity[0] for identity in result}),
        "status_counts": value.get("status_counts"),
    }


def load_cheap_calibration_rows(
    report: Mapping[str, Any], cheap_artifact: Mapping[str, Any]
) -> dict[tuple[int, int, str], dict[str, Any]]:
    details = report.get("details")
    if not isinstance(details, list) or not details:
        raise ValueError("cheap-fusion calibration report has no details")
    references = cheap_artifact.get("development_human_oof_reference")
    combination = cheap_artifact.get("combination")
    if not isinstance(references, Mapping) or not isinstance(combination, Mapping):
        raise ValueError("cheap-fusion artifact lacks frozen statistic fields")
    method = str(combination.get("method") or "")
    raw_weights = combination.get("weights")
    if not isinstance(raw_weights, Mapping):
        raise ValueError("cheap-fusion artifact lacks weights")
    weights = {
        channel: _finite(raw_weights.get(channel), f"cheap weight {channel}")
        for channel in CHEAP_CHANNELS
    }
    cheap_tie_break_scale = _finite(
        combination.get("tail_tie_break_scale", 0.0), "cheap tail tie-break scale"
    )
    result: dict[tuple[int, int, str], dict[str, Any]] = {}
    for index, row in enumerate(details):
        if not isinstance(row, Mapping):
            raise ValueError(f"cheap calibration detail {index} is not an object")
        identity = _identity(
            row.get("set_id"), row.get("beatmap_id"), row.get("sha256"), f"cheap detail {index}"
        )
        if identity in result:
            raise ValueError(f"duplicate cheap calibration identity: {identity}")
        raw_channels = row.get("channel_scores")
        if not isinstance(raw_channels, Mapping):
            raise ValueError(f"cheap calibration detail {index} lacks channel_scores")
        channel_scores = {
            channel: _finite(raw_channels.get(channel), f"cheap detail {index}.{channel}")
            for channel in CHEAP_CHANNELS
        }
        surprisals = {
            channel: cheap_tail_surprisal(
                references[channel],
                channel_scores[channel],
                tie_break_scale=cheap_tie_break_scale,
            )
            for channel in CHEAP_CHANNELS
        }
        recomputed, _ = combine_cheap_surprisals(surprisals, weights, method)
        score = _finite(row.get("score"), f"cheap detail {index}.score")
        if not math.isclose(score, recomputed, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"cheap calibration detail {index} does not reproduce from frozen statistic")
        result[identity] = dict(row) | {"score": score}
    return result


def load_whitebox_calibration_rows(
    report: Mapping[str, Any]
) -> dict[tuple[int, int, str], dict[str, Any]]:
    details = report.get("details")
    if not isinstance(details, list) or not details:
        raise ValueError("white-box calibration report has no details")
    required = report.get("required_checkpoints")
    if not isinstance(required, list) or not required:
        raise ValueError("white-box calibration report lacks required checkpoint coverage")
    required_checkpoints = sorted(str(value) for value in required)
    exclusions = report.get("exclusions", {})
    if exclusions not in ({}, None):
        raise ValueError(f"white-box calibration report contains excluded rows: {exclusions}")
    result: dict[tuple[int, int, str], dict[str, Any]] = {}
    for index, row in enumerate(details):
        if not isinstance(row, Mapping):
            raise ValueError(f"white-box calibration detail {index} is not an object")
        identity = _identity(
            row.get("set_id"),
            row.get("beatmap_id"),
            row.get("chart_sha256"),
            f"white-box detail {index}",
        )
        if identity in result:
            raise ValueError(f"duplicate white-box calibration identity: {identity}")
        checkpoints = row.get("checkpoints")
        if not isinstance(checkpoints, list) or sorted(str(value) for value in checkpoints) != required_checkpoints:
            raise ValueError(f"white-box checkpoint coverage mismatch for {identity}")
        signature = _sha(
            row.get("candidate_interval_signature"),
            f"white-box detail {index}.candidate_interval_signature",
        )
        if int(row.get("total_windows", 0)) <= 0:
            raise ValueError(f"white-box calibration detail {index} has no scored windows")
        result[identity] = dict(row) | {
            "score": _finite(row.get("score"), f"white-box detail {index}.score"),
            "candidate_interval_signature": signature,
        }
    return result


def audit_whitebox_calibration_protocol(
    report: Mapping[str, Any], artifact: Mapping[str, Any]
) -> dict[str, Any]:
    """Require report and artifact to bind the same exact extraction protocol."""

    calibration = artifact.get("calibration")
    if not isinstance(calibration, Mapping):
        raise ValueError("white-box artifact has no calibration object")
    raw_required = calibration.get("required_checkpoints")
    if not isinstance(raw_required, list) or not raw_required:
        raise ValueError("white-box artifact lacks required checkpoint coverage")
    required = [str(value).strip().casefold() for value in raw_required]
    if any(not value for value in required) or len(required) != len(set(required)):
        raise ValueError("white-box artifact required checkpoints are invalid or duplicated")
    required = sorted(required)
    report_required = report.get("required_checkpoints")
    if not isinstance(report_required, list) or sorted(
        str(value).strip().casefold() for value in report_required
    ) != required:
        raise ValueError("white-box report/artifact required checkpoint coverage differs")

    normalized_settings: list[dict[str, dict[str, Any]]] = []
    for source_name, source in (("artifact", calibration), ("report", report)):
        raw_settings = source.get("required_checkpoint_settings")
        if not isinstance(raw_settings, Mapping) or {
            str(name).strip().casefold() for name in raw_settings
        } != set(required):
            raise ValueError(f"white-box {source_name} checkpoint settings coverage differs")
        settings = {
            str(name).strip().casefold(): canonical_checkpoint_settings(
                value, value.get("schema_version") if isinstance(value, Mapping) else None
            )
            for name, value in raw_settings.items()
        }
        digest = checkpoint_settings_sha256(settings)
        if _sha(
            source.get("required_checkpoint_settings_sha256"),
            f"white-box {source_name}.required_checkpoint_settings_sha256",
        ) != digest:
            raise ValueError(f"white-box {source_name} checkpoint settings hash does not reconcile")
        normalized_settings.append(settings)
    if normalized_settings[0] != normalized_settings[1]:
        raise ValueError("white-box report/artifact checkpoint settings differ")

    normalized_identities: list[dict[str, dict[str, Any]]] = []
    for source_name, source in (("artifact", calibration), ("report", report)):
        raw_identities = source.get("required_checkpoint_identities")
        if not isinstance(raw_identities, Mapping) or {
            str(name).strip().casefold() for name in raw_identities
        } != set(required):
            raise ValueError(f"white-box {source_name} checkpoint identity coverage differs")
        identities = {
            str(name).strip().casefold(): canonical_checkpoint_identity(
                value, str(name).strip().casefold()
            )
            for name, value in raw_identities.items()
        }
        digest = checkpoint_identities_sha256(identities)
        if _sha(
            source.get("required_checkpoint_identities_sha256"),
            f"white-box {source_name}.required_checkpoint_identities_sha256",
        ) != digest:
            raise ValueError(f"white-box {source_name} checkpoint identities hash does not reconcile")
        normalized_identities.append(identities)
    if {
        name: identity["identity_sha256"] for name, identity in normalized_identities[0].items()
    } != {
        name: identity["identity_sha256"] for name, identity in normalized_identities[1].items()
    }:
        raise ValueError("white-box report/artifact checkpoint identities differ")

    return {
        "required_checkpoints": required,
        "required_checkpoint_settings_sha256": checkpoint_settings_sha256(normalized_settings[0]),
        "required_checkpoint_identities_sha256": checkpoint_identities_sha256(
            normalized_identities[0]
        ),
        "report_artifact_exact": True,
    }


def _same_scores(expected: Any, actual: Sequence[float], context: str) -> None:
    if not isinstance(expected, list) or len(expected) != len(actual):
        raise ValueError(f"{context} embedded human-score coverage differs from its report")
    ordered = sorted(float(value) for value in expected)
    actual_ordered = sorted(float(value) for value in actual)
    if any(
        not math.isclose(first, second, rel_tol=1e-12, abs_tol=1e-12)
        for first, second in zip(ordered, actual_ordered, strict=True)
    ):
        raise ValueError(f"{context} embedded human scores differ from its report")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Independently calibrate the complete frozen cheap+white-box deep statistic."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=ROOT / "src" / "osu_ai_detector" / "models" / "deep_fusion_v1.json",
    )
    parser.add_argument(
        "--training-report",
        type=Path,
        default=ROOT / "artifacts" / "deep_fusion_training_report.json",
    )
    parser.add_argument(
        "--cheap-model",
        type=Path,
        default=ROOT / "src" / "osu_ai_detector" / "models" / "cheap_fusion_v1.json",
    )
    parser.add_argument(
        "--whitebox-model",
        type=Path,
        default=ROOT / "src" / "osu_ai_detector" / "models" / "whitebox_logistic_v1.json",
    )
    parser.add_argument(
        "--cheap-calibration-report",
        type=Path,
        default=ROOT / "artifacts" / "fusion_calibration_report.json",
    )
    parser.add_argument(
        "--whitebox-calibration-report",
        type=Path,
        default=ROOT / "artifacts" / "whitebox_calibration_report.json",
    )
    parser.add_argument(
        "--human-manifest",
        type=Path,
        default=ROOT / "data" / "manifests" / "human_v2_preregistered.json",
    )
    parser.add_argument(
        "--human-audio-manifest",
        type=Path,
        default=ROOT / "data" / "whitebox_human_calibration" / "manifest.json",
    )
    parser.add_argument("--expected-maps", type=int, default=3000)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts" / "deep_fusion_calibration_report.json",
    )
    args = parser.parse_args(argv)
    if args.expected_maps < 1000:
        parser.error("--expected-maps must be at least 1000 for a publishable deep calibration")

    try:
        artifact = _json_object(args.model, "deep-fusion model")
        if artifact.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("supplied model is not a deep-fusion v1 artifact")
        if (artifact.get("calibration") or {}).get("human_scores"):
            raise ValueError("deep-fusion model is already calibrated; restore the frozen pre-calibration artifact")
        # Constructor validates references, weights, binding syntax, and empty calibration.
        DeepFusionModel(artifact)
        pre_calibration_hash = _sha256(args.model)
        training_report = _json_object(args.training_report, "deep-fusion training report")
        if training_report.get("schema_version") != TRAINING_REPORT_SCHEMA:
            raise ValueError("unsupported deep-fusion training report schema")
        if str(training_report.get("model_sha256") or "").casefold() != pre_calibration_hash:
            raise ValueError("deep-fusion training report is not bound to the supplied frozen model")

        cheap_artifact = _json_object(args.cheap_model, "cheap-fusion model")
        whitebox_artifact = _json_object(args.whitebox_model, "white-box model")
        base_hashes = {
            "cheap_fusion_v1": _sha256(args.cheap_model),
            "whitebox_discriminator_v1": _sha256(args.whitebox_model),
        }
        for channel, base_artifact in (
            ("cheap_fusion_v1", cheap_artifact),
            ("whitebox_discriminator_v1", whitebox_artifact),
        ):
            binding = (artifact.get("base_model_binding") or {}).get(channel, {})
            if str(binding.get("sha256") or "").casefold() != base_hashes[channel]:
                raise ValueError(f"deep artifact base hash mismatch for {channel}")
            if str(binding.get("model_id") or "") != str(base_artifact.get("model_id") or ""):
                raise ValueError(f"deep artifact base model_id mismatch for {channel}")
            if str((training_report.get("base_model_sha256") or {}).get(channel) or "").casefold() != base_hashes[channel]:
                raise ValueError(f"deep training report base hash mismatch for {channel}")

        cheap_report = _json_object(args.cheap_calibration_report, "cheap-fusion calibration report")
        whitebox_report = _json_object(args.whitebox_calibration_report, "white-box calibration report")
        if str(cheap_report.get("calibrated_model_sha256") or "").casefold() != base_hashes["cheap_fusion_v1"]:
            raise ValueError("cheap calibration report is not bound to the supplied calibrated artifact")
        if str(whitebox_report.get("calibrated_model_sha256") or "").casefold() != base_hashes["whitebox_discriminator_v1"]:
            raise ValueError("white-box calibration report is not bound to the supplied calibrated artifact")
        whitebox_protocol_audit = audit_whitebox_calibration_protocol(
            whitebox_report, whitebox_artifact
        )

        manifest_rows, manifest_audit = load_human_manifest(args.human_manifest, args.expected_maps)
        audio_rows, audio_audit = load_audio_manifest(
            args.human_audio_manifest,
            manifest_audit["sha256"],
            set(manifest_rows),
        )
        if str(cheap_report.get("human_manifest_sha256") or "").casefold() != manifest_audit["sha256"]:
            raise ValueError("cheap calibration report used a different preregistered human manifest")
        if str(whitebox_report.get("human_audio_manifest_sha256") or "").casefold() != audio_audit["sha256"]:
            raise ValueError("white-box calibration report used a different audited audio manifest")
        if str((cheap_artifact.get("calibration") or {}).get("human_manifest_sha256") or "").casefold() != manifest_audit["sha256"]:
            raise ValueError("cheap calibrated artifact used a different human manifest")
        if str((whitebox_artifact.get("calibration") or {}).get("human_audio_manifest_sha256") or "").casefold() != audio_audit["sha256"]:
            raise ValueError("white-box calibrated artifact used a different audio manifest")

        cheap_rows = load_cheap_calibration_rows(cheap_report, cheap_artifact)
        whitebox_rows = load_whitebox_calibration_rows(whitebox_report)
        identities = set(manifest_rows)
        for name, observed in (("cheap", set(cheap_rows)), ("white-box", set(whitebox_rows))):
            if observed != identities:
                missing, extra = sorted(identities - observed), sorted(observed - identities)
                raise ValueError(
                    f"{name} calibration coverage mismatch (missing={missing[:3]}, extra={extra[:3]})"
                )
        if int(cheap_report.get("maps", -1)) != len(identities) or int(cheap_report.get("independent_sets", -1)) != len(identities):
            raise ValueError("cheap calibration report map/independent-set count mismatch")
        if int(whitebox_report.get("maps", -1)) != len(identities) or int(whitebox_report.get("independent_sets", -1)) != len(identities):
            raise ValueError("white-box calibration report map/independent-set count mismatch")
        _same_scores(
            (cheap_artifact.get("calibration") or {}).get("human_scores"),
            [float(row["score"]) for row in cheap_rows.values()],
            "cheap-fusion artifact",
        )
        _same_scores(
            (whitebox_artifact.get("calibration") or {}).get("human_scores"),
            [float(row["score"]) for row in whitebox_rows.values()],
            "white-box artifact",
        )
    except ValueError as exc:
        raise SystemExit(f"deep-fusion calibration audit failed closed: {exc}") from exc

    references = artifact["development_human_oof_reference"]
    method = artifact["combination"]["method"]
    weights = {
        channel: float(artifact["combination"]["weights"][channel]) for channel in CHANNELS
    }
    scores: list[float] = []
    details = []
    for identity in sorted(manifest_rows):
        raw_scores = {
            "cheap_fusion_v1": float(cheap_rows[identity]["score"]),
            "whitebox_discriminator_v1": float(whitebox_rows[identity]["score"]),
        }
        p_values, surprisals = {}, {}
        for channel in CHANNELS:
            reference = references[channel]
            surprisal = tail_surprisal(
                reference["scores"],
                reference["weights"],
                raw_scores[channel],
                smoothing_mass=float(reference["smoothing_mass"]),
            )
            surprisals[channel] = surprisal
            p_values[channel] = 10 ** -surprisal
        score, contributions = combine_surprisals(surprisals, weights, method)
        scores.append(score)
        audio = audio_rows[identity].get("audio") or {}
        details.append(
            {
                "set_id": identity[0],
                "beatmap_id": identity[1],
                "chart_sha256": identity[2],
                "audio_sha256": str(audio.get("sha256") or "").casefold(),
                "candidate_interval_signature": whitebox_rows[identity][
                    "candidate_interval_signature"
                ],
                "whitebox_checkpoints": whitebox_rows[identity]["checkpoints"],
                "whitebox_total_windows": whitebox_rows[identity]["total_windows"],
                "channel_scores": raw_scores,
                "development_upper_tail_p": p_values,
                "development_tail_surprisal": surprisals,
                "weighted_contributions": contributions,
                "score": score,
            }
        )

    thresholds = {
        "elevated_np_fpr_1pct_delta_5pct": _np_threshold(scores, 0.01, 0.05),
        "high_np_fpr_0_1pct_delta_5pct": _np_threshold(scores, 0.001, 0.05),
    }
    artifact["calibration"] = {
        "status": "available",
        "protocol": (
            "independent upper-tail split-conformal human null plus NP umbrella on the complete frozen "
            "cheap+white-box statistic; content/forensic windows, label-free white-box interval proposals, "
            "checkpoint windows, white-box top-k aggregation, development rank transforms, and channel fusion "
            "are all included before this one calibration"
        ),
        "pre_calibration_model_sha256": pre_calibration_hash,
        "human_manifest": str(args.human_manifest.resolve()),
        "human_manifest_sha256": manifest_audit["sha256"],
        "human_audio_manifest": str(args.human_audio_manifest.resolve()),
        "human_audio_manifest_sha256": audio_audit["sha256"],
        "human_audio_manifest_source_sha256": audio_audit["source_manifest_sha256"],
        "cheap_calibration_report_sha256": _sha256(args.cheap_calibration_report),
        "whitebox_calibration_report_sha256": _sha256(args.whitebox_calibration_report),
        "deep_training_report_sha256": _sha256(args.training_report),
        "base_model_sha256": base_hashes,
        "whitebox_checkpoint_protocol": whitebox_protocol_audit,
        "independence_unit": "exactly one revision from each unique BeatmapSetID",
        "maps": len(scores),
        "human_scores": sorted(scores),
        "minimum_conformal_p": 1 / (len(scores) + 1),
        "thresholds": thresholds,
        "score_summary": {
            "min": min(scores),
            "median": _quantile(scores, 0.5),
            "q99": _quantile(scores, 0.99),
            "q999": _quantile(scores, 0.999),
            "max": max(scores),
        },
    }
    # Validate the complete calibrated artifact before replacing the frozen
    # file.  This catches malformed NP metadata/reference reconciliation in
    # addition to the explicit report/manifest audits above.
    DeepFusionModel(artifact)
    args.model.write_text(
        json.dumps(artifact, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
        encoding="utf-8",
    )
    report = {
        "schema_version": CALIBRATION_REPORT_SCHEMA,
        "model": str(args.model.resolve()),
        "pre_calibration_model_sha256": pre_calibration_hash,
        "calibrated_model_sha256": _sha256(args.model),
        "base_model_sha256": base_hashes,
        "whitebox_checkpoint_protocol": whitebox_protocol_audit,
        "human_manifest": manifest_audit,
        "human_audio_manifest": audio_audit,
        "coverage_audit": {
            "expected_maps": args.expected_maps,
            "manifest_identities": len(manifest_rows),
            "audio_identities": len(audio_rows),
            "cheap_report_identities": len(cheap_rows),
            "whitebox_report_identities": len(whitebox_rows),
            "exact_identity_sets_equal": True,
            "identity": "BeatmapSetID + BeatmapID + exact chart SHA-256",
            "independent_sets": len({identity[0] for identity in manifest_rows}),
            "final_test_rows": 0,
            "skipped_or_substituted_rows": 0,
        },
        "maps": len(scores),
        "independent_sets": len({identity[0] for identity in manifest_rows}),
        "minimum_conformal_p": 1 / (len(scores) + 1),
        "thresholds": thresholds,
        "details": details,
        "audit_outcome": "passed; complete statistic calibrated once after exact four-way identity alignment",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "model": str(args.model),
                "report": str(args.output),
                "maps": len(scores),
                "minimum_conformal_p": 1 / (len(scores) + 1),
                "thresholds": thresholds,
                "audit": "passed",
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
