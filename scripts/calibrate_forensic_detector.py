from __future__ import annotations

"""Calibrate a frozen forensic ensemble on independent human revisions."""

import argparse
import concurrent.futures
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from calibrate_content_detector import _np_threshold, _quantile  # noqa: E402
from osu_ai_detector.advanced_features import extract_windows  # noqa: E402
from osu_ai_detector.forensic import forensic_values  # noqa: E402
from osu_ai_detector.parser import parse_beatmap  # noqa: E402
from train_content_detector import MapSpec  # noqa: E402
from train_forensic_detector import _extract_all  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _extract(path: str, window_ms: int, stride_ms: int, min_objects: int) -> dict[str, Any]:
    chart = Path(path)
    beatmap = parse_beatmap(chart)
    windows = []
    for window in extract_windows(
        beatmap, window_ms=window_ms, stride_ms=stride_ms, min_objects=min_objects
    ):
        windows.append(
            {
                "start_ms": window.start_ms,
                "end_ms": window.end_ms,
                "values": forensic_values(window),
            }
        )
    return {"path": path, "sha256": _sha256(chart), "windows": windows}


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate frozen forensic model on human-null maps.")
    parser.add_argument("--model", type=Path, default=ROOT / "src" / "osu_ai_detector" / "models" / "forensic_v3.json")
    parser.add_argument("--sklearn-artifact", type=Path, default=ROOT / "artifacts" / "forensic_v3_sklearn.joblib")
    parser.add_argument("--human-manifest", type=Path, default=ROOT / "data" / "manifests" / "human_v2_preregistered.json")
    parser.add_argument(
        "--expected-maps",
        type=int,
        default=3000,
        help="Fail closed unless the frozen calibration split has exactly this many verified unique sets.",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--cache", type=Path,
        default=ROOT / "artifacts" / "forensic_features_calibration.jsonl",
        help="Model-independent sealed feature cache reusable across retraining iterations.",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "forensic_calibration_report.json")
    args = parser.parse_args()

    import joblib
    import numpy as np

    artifact = json.loads(args.model.read_text(encoding="utf-8"))
    if artifact.get("calibration", {}).get("human_scores"):
        raise SystemExit("Model is already calibrated; restore the frozen pre-calibration artifact")
    frozen_hash = _sha256(args.model)
    bundle = joblib.load(args.sklearn_artifact)
    if bundle.get("json_model_sha256") != frozen_hash:
        raise SystemExit("JSON and sklearn artifacts do not describe the same frozen model")
    model = bundle["model"]
    feature_names = list(bundle["feature_names"])
    lookup = {name: index for index, name in enumerate(feature_names)}

    manifest = json.loads(args.human_manifest.read_text(encoding="utf-8"))
    records = [record for record in manifest.get("records", []) if record.get("split") == "calibration"]
    if args.expected_maps and len(records) != args.expected_maps:
        raise SystemExit(f"Expected {args.expected_maps} calibration records, observed {len(records)}")
    if any(record.get("status") != "verified" for record in records):
        raise SystemExit("Every frozen calibration record must have status=verified; rows may not be skipped")
    if not records or len({int(record["set_id"]) for record in records}) != len(records):
        raise SystemExit("Calibration must contain one chart per unique BeatmapSetID")
    if any("final_test" in str(record.get("path", "")).lower() for record in records):
        raise SystemExit("Final-test paths are forbidden during calibration")
    for record in records:
        path = ROOT / Path(str(record["path"]).replace("\\", "/"))
        if not path.is_file() or _sha256(path) != record["sha256"]:
            raise SystemExit(f"Missing or revision-mismatched calibration chart: {path}")

    settings = {
        "window_ms": int(bundle["window_ms"]),
        "stride_ms": int(bundle["stride_ms"]),
        "min_objects": int(bundle["min_objects"]),
    }
    scores: list[float] = []
    details = []
    specs = [
        MapSpec(
            str(ROOT / Path(str(record["path"]).replace("\\", "/"))),
            0,
            f"set:{int(record['set_id'])}",
            "human_calibration", None, "preregistered calibration split",
        )
        for record in records
    ]
    items, insufficient = _extract_all(
        specs,
        args.workers,
        args.cache,
        return_insufficient=True,
    )
    if insufficient or len(items) != len(records):
        raise RuntimeError(
            f"Forensic calibration feature coverage is incomplete: scorable={len(items)} "
            f"expected={len(records)} insufficient={len(insufficient)}"
        )
    for index, (record, item) in enumerate(zip(records, items, strict=True), 1):
        x = np.zeros((len(item["windows"]), len(feature_names)), dtype=np.float32)
        for row_index, window in enumerate(item["windows"]):
            for name, value in window["values"].items():
                feature_index = lookup.get(name)
                if feature_index is not None:
                    x[row_index, feature_index] = float(value)
        window_scores = model.predict_proba(x)[:, 1]
        take = min(int(bundle["aggregation_top_windows"]), len(window_scores))
        score = float(np.sort(window_scores)[-take:].mean())
        scores.append(score)
        details.append(
            {
                "set_id": int(record["set_id"]),
                "beatmap_id": int(record["beatmap_id"]),
                "sha256": item["sha256"],
                "windows": len(item["windows"]),
                "score": score,
            }
        )
        if index % 100 == 0 or index == len(items):
            print(f"forensic calibration {index}/{len(items)}", flush=True)

    thresholds = {
        "elevated_np_fpr_1pct_delta_5pct": _np_threshold(scores, 0.01, 0.05),
        "high_np_fpr_0_1pct_delta_5pct": _np_threshold(scores, 0.001, 0.05),
    }
    artifact["calibration"] = {
        "protocol": "split-conformal human-null plus NP umbrella; top-window search included in map score",
        "pre_calibration_model_sha256": frozen_hash,
        "calibrator_source_sha256": _sha256(Path(__file__)),
        "sklearn_artifact_sha256": _sha256(args.sklearn_artifact),
        "human_manifest": str(args.human_manifest),
        "human_manifest_sha256": _sha256(args.human_manifest),
        "feature_cache": str(args.cache),
        "feature_cache_sha256": _sha256(args.cache),
        "independence_unit": "unique BeatmapSetID",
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
    args.model.write_text(json.dumps(artifact, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    report = {
        "schema_version": 1,
        "model": str(args.model),
        "pre_calibration_model_sha256": frozen_hash,
        "calibrated_model_sha256": _sha256(args.model),
        "human_manifest_sha256": _sha256(args.human_manifest),
        "feature_cache": str(args.cache),
        "feature_cache_sha256": _sha256(args.cache),
        "maps": len(scores),
        "expected_maps": args.expected_maps,
        "independent_sets": len({item["set_id"] for item in details}),
        "thresholds": thresholds,
        "minimum_conformal_p": 1 / (len(scores) + 1),
        "details": details,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(args.model)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
