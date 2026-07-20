from __future__ import annotations

"""Calibrate the complete cheap-channel fusion statistic on human null maps."""

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from calibrate_content_detector import _np_threshold, _quantile  # noqa: E402
from osu_ai_detector.fusion import (  # noqa: E402
    CHANNELS,
    combine_surprisals,
    tail_surprisal,
    upper_tail_p,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _rows(report: dict[str, Any], name: str) -> dict[tuple[int, int, str], dict[str, Any]]:
    values = report.get("details")
    if not isinstance(values, list) or not values:
        raise SystemExit(f"{name} calibration report has no details")
    result = {}
    for index, row in enumerate(values):
        if not isinstance(row, dict):
            raise SystemExit(f"{name} calibration detail {index} is not an object")
        if (
            isinstance(row.get("set_id"), bool)
            or not isinstance(row.get("set_id"), int)
            or isinstance(row.get("beatmap_id"), bool)
            or not isinstance(row.get("beatmap_id"), int)
        ):
            raise SystemExit(f"invalid integer identity in {name}: detail {index}")
        digest = str(row.get("sha256") or "").casefold()
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise SystemExit(f"invalid SHA-256 in {name}: detail {index}")
        key = (row["set_id"], row["beatmap_id"], digest)
        if key in result:
            raise SystemExit(f"duplicate calibration identity in {name}: {key}")
        score = float(row["score"])
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise SystemExit(f"non-finite calibration score in {name}: {key}")
        result[key] = row
    return result


def _same_scores(expected: Any, observed: list[float], name: str) -> None:
    if not isinstance(expected, list) or len(expected) != len(observed):
        raise SystemExit(f"{name} report coverage differs from embedded calibrated human scores")
    first = sorted(float(value) for value in expected)
    second = sorted(observed)
    if any(
        not math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-12)
        for left, right in zip(first, second, strict=True)
    ):
        raise SystemExit(f"{name} report scores differ from embedded calibrated human scores")


def _human_calibration_identities(path: Path, expected_maps: int) -> set[tuple[int, int, str]]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    records = [row for row in manifest.get("records", []) if row.get("split") == "calibration"]
    if len(records) != expected_maps:
        raise SystemExit(
            f"Expected {expected_maps} preregistered calibration maps, observed {len(records)}"
        )
    identities: set[tuple[int, int, str]] = set()
    for index, row in enumerate(records):
        context = f"human calibration manifest record {index}"
        if row.get("status") != "verified":
            raise SystemExit(f"{context} is not status=verified")
        if (
            isinstance(row.get("set_id"), bool)
            or not isinstance(row.get("set_id"), int)
            or isinstance(row.get("beatmap_id"), bool)
            or not isinstance(row.get("beatmap_id"), int)
        ):
            raise SystemExit(f"{context} has an invalid identity")
        digest = str(row.get("sha256") or "").casefold()
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise SystemExit(f"{context} has an invalid SHA-256")
        chart = Path(str(row.get("path") or "").replace("\\", "/"))
        chart = chart if chart.is_absolute() else ROOT / chart
        if "final_test" in str(chart).casefold():
            raise SystemExit("Final-test paths are forbidden during fusion calibration")
        if not chart.is_file() or _sha256(chart) != digest:
            raise SystemExit(f"{context} is missing or revision-mismatched: {chart}")
        identity = (row["set_id"], row["beatmap_id"], digest)
        if identity in identities:
            raise SystemExit(f"{context} duplicates an exact calibration identity")
        identities.add(identity)
    if len({identity[0] for identity in identities}) != len(identities):
        raise SystemExit("Calibration requires exactly one map per independent BeatmapSetID")
    return identities


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Calibrate a frozen content+forensic fusion on independent human-null scores."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=ROOT / "src" / "osu_ai_detector" / "models" / "cheap_fusion_v1.json",
    )
    parser.add_argument(
        "--human-manifest",
        type=Path,
        default=ROOT / "data" / "manifests" / "human_v2_preregistered.json",
    )
    parser.add_argument("--expected-maps", type=int, default=3000)
    parser.add_argument(
        "--content-model",
        type=Path,
        default=ROOT / "src" / "osu_ai_detector" / "models" / "content_v2.json",
    )
    parser.add_argument(
        "--forensic-model",
        type=Path,
        default=ROOT / "src" / "osu_ai_detector" / "models" / "forensic_v3.json",
    )
    parser.add_argument(
        "--content-calibration-report",
        type=Path,
        default=ROOT / "artifacts" / "content_calibration_report.json",
    )
    parser.add_argument(
        "--forensic-calibration-report",
        type=Path,
        default=ROOT / "artifacts" / "forensic_calibration_report.json",
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts" / "fusion_calibration_report.json"
    )
    args = parser.parse_args()

    artifact = json.loads(args.model.read_text(encoding="utf-8"))
    if artifact.get("calibration", {}).get("human_scores"):
        raise SystemExit("Fusion model is already calibrated; restore the frozen pre-calibration artifact")
    frozen_hash = _sha256(args.model)
    content_report = json.loads(args.content_calibration_report.read_text(encoding="utf-8"))
    forensic_report = json.loads(args.forensic_calibration_report.read_text(encoding="utf-8"))
    content_hash = _sha256(args.content_model)
    forensic_hash = _sha256(args.forensic_model)
    content_artifact = json.loads(args.content_model.read_text(encoding="utf-8"))
    forensic_artifact = json.loads(args.forensic_model.read_text(encoding="utf-8"))
    if content_report.get("calibrated_model_sha256") != content_hash:
        raise SystemExit("Content calibration report is not bound to the supplied calibrated content model")
    if forensic_report.get("calibrated_model_sha256") != forensic_hash:
        raise SystemExit("Forensic calibration report is not bound to the supplied calibrated forensic model")
    if content_report.get("human_manifest_sha256") != forensic_report.get("human_manifest_sha256"):
        raise SystemExit("Base channels were not calibrated on the same preregistered human manifest")
    human_manifest_hash = _sha256(args.human_manifest)
    if str(content_report.get("human_manifest_sha256") or "").casefold() != human_manifest_hash:
        raise SystemExit("Calibration reports are not bound to the supplied preregistered human manifest")

    binding = artifact.get("base_model_binding", {})
    expected = {
        "content_v2": content_hash,
        "revision_forensics_v3": forensic_hash,
    }
    for channel, actual in expected.items():
        if str(binding.get(channel, {}).get("sha256") or "").casefold() != actual.casefold():
            raise SystemExit(f"Fusion base-model binding mismatch for {channel}")

    references = artifact["development_human_oof_reference"]
    method = artifact["combination"]["method"]
    weights = {channel: float(artifact["combination"]["weights"][channel]) for channel in CHANNELS}
    tie_break_scale = float(artifact["combination"].get("tail_tie_break_scale", 0.0))
    content_rows = _rows(content_report, "content")
    forensic_rows = _rows(forensic_report, "forensic")
    if set(content_rows) != set(forensic_rows):
        only_content = len(set(content_rows) - set(forensic_rows))
        only_forensic = len(set(forensic_rows) - set(content_rows))
        raise SystemExit(
            f"Calibration revision sets differ (content-only={only_content}, forensic-only={only_forensic})"
        )
    manifest_identities = _human_calibration_identities(args.human_manifest, args.expected_maps)
    if set(content_rows) != manifest_identities:
        raise SystemExit("Base calibration details do not exactly cover the preregistered calibration split")
    for name, report, base_artifact, rows in (
        ("content", content_report, content_artifact, content_rows),
        ("forensic", forensic_report, forensic_artifact, forensic_rows),
    ):
        calibration = base_artifact.get("calibration") or {}
        if str(calibration.get("human_manifest_sha256") or "").casefold() != human_manifest_hash:
            raise SystemExit(f"{name} artifact was calibrated on a different human manifest")
        _same_scores(
            calibration.get("human_scores"),
            [float(row["score"]) for row in rows.values()],
            name,
        )
        if calibration.get("thresholds") != report.get("thresholds"):
            raise SystemExit(f"{name} report thresholds differ from the calibrated artifact")

    scores = []
    details = []
    for key in sorted(content_rows):
        channel_scores = {
            "content_v2": float(content_rows[key]["score"]),
            "revision_forensics_v3": float(forensic_rows[key]["score"]),
        }
        p_values = {
            channel: upper_tail_p(references[channel], channel_scores[channel])
            for channel in CHANNELS
        }
        surprisals = {
            channel: tail_surprisal(
                references[channel],
                channel_scores[channel],
                tie_break_scale=tie_break_scale,
            )
            for channel in CHANNELS
        }
        score, contributions = combine_surprisals(surprisals, weights, method)
        scores.append(score)
        details.append(
            {
                "set_id": key[0],
                "beatmap_id": key[1],
                "sha256": key[2],
                "channel_scores": channel_scores,
                "development_upper_tail_p": p_values,
                "tail_surprisals": surprisals,
                "weighted_contributions": contributions,
                "score": score,
            }
        )

    thresholds = {
        "elevated_np_fpr_1pct_delta_5pct": _np_threshold(scores, 0.01, 0.05),
        "high_np_fpr_0_1pct_delta_5pct": _np_threshold(scores, 0.001, 0.05),
    }
    maximum_channel_surprisals = {
        channel: tail_surprisal(
            references[channel], 1.0, tie_break_scale=tie_break_scale
        )
        for channel in CHANNELS
    }
    maximum_attainable_score, _ = combine_surprisals(
        maximum_channel_surprisals, weights, method
    )
    high_threshold = thresholds["high_np_fpr_0_1pct_delta_5pct"]
    if (
        not high_threshold.get("supported")
        or not maximum_attainable_score > float(high_threshold["threshold"])
    ):
        raise SystemExit(
            "The independently calibrated high fusion threshold is unreachable under the frozen score range"
        )
    artifact["calibration"] = {
        "protocol": (
            "Independent split-conformal human null plus NP umbrella on the complete frozen content+forensic "
            "fusion statistic; channel/window/multiplicity searches are included in each map score."
        ),
        "pre_calibration_model_sha256": frozen_hash,
        "calibrator_source_sha256": _sha256(Path(__file__)),
        "base_model_sha256": expected,
        "human_manifest_sha256": human_manifest_hash,
        "content_calibration_report_sha256": _sha256(args.content_calibration_report),
        "forensic_calibration_report_sha256": _sha256(args.forensic_calibration_report),
        "independence_unit": "unique BeatmapSetID",
        "human_scores": sorted(scores),
        "minimum_conformal_p": 1 / (len(scores) + 1),
        "maximum_attainable_score": maximum_attainable_score,
        "high_threshold_attainable": True,
        "thresholds": thresholds,
        "score_summary": {
            "min": min(scores),
            "median": _quantile(scores, 0.5),
            "q99": _quantile(scores, 0.99),
            "q999": _quantile(scores, 0.999),
            "max": max(scores),
        },
    }
    args.model.write_text(json.dumps(artifact, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    report = {
        "schema_version": 1,
        "model": str(args.model),
        "pre_calibration_model_sha256": frozen_hash,
        "calibrated_model_sha256": _sha256(args.model),
        "base_model_sha256": expected,
        "human_manifest_sha256": human_manifest_hash,
        "human_manifest": str(args.human_manifest),
        "expected_maps": args.expected_maps,
        "maps": len(scores),
        "independent_sets": len({row["set_id"] for row in details}),
        "minimum_conformal_p": 1 / (len(scores) + 1),
        "maximum_attainable_score": maximum_attainable_score,
        "high_threshold_attainable": True,
        "thresholds": thresholds,
        "details": details,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(args.model)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
