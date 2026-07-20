from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from osu_ai_detector.canonical import extract_content_windows, hash_canonical_ngrams  # noqa: E402
from osu_ai_detector.parser import parse_beatmap  # noqa: E402
from osu_ai_detector.corpus_integrity import (  # noqa: E402
    verify_generation_manifests,
    verify_stress_manifests,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve(path: str | Path) -> Path:
    result = Path(path)
    return result if result.is_absolute() else ROOT / result


def _extract(path: str, dimensions: int) -> dict[str, Any]:
    chart = Path(path)
    beatmap = parse_beatmap(chart)
    windows = []
    for window in extract_content_windows(beatmap):
        values = dict(window.semantic)
        values.update(
            {f"ngram::{index}": value for index, value in hash_canonical_ngrams(window.sequence_tokens, dimensions).items()}
        )
        windows.append({"start_ms": window.start_ms, "end_ms": window.end_ms, "values": values})
    return {"path": path, "sha256": _sha256(chart), "windows": windows}


def _score_specs(specs: list[dict[str, Any]], bundle, artifact, workers: int) -> list[dict[str, Any]]:
    import numpy as np

    model = bundle["model"]
    names = list(bundle["feature_names"])
    lookup = {name: index for index, name in enumerate(names)}
    dimensions = int(bundle["ngram_dimensions"])
    top_windows = int(bundle["aggregation_top_windows"])
    median = np.asarray(artifact["ood_reference"]["median"], dtype=np.float64)
    scale = np.asarray(artifact["ood_reference"]["robust_scale"], dtype=np.float64)
    calibration_scores = sorted(float(x) for x in artifact["calibration"]["human_scores"])
    ood_limit = artifact.get("ood_reference", {}).get("abstain_distance")
    result = []
    if workers <= 1:
        futures = [
            (spec, _extract(str(_resolve(spec["path"])), dimensions))
            for spec in specs
        ]
        future_values = True
        executor_context = None
    else:
        executor_context = concurrent.futures.ProcessPoolExecutor(max_workers=workers)
        futures = [
            (spec, executor_context.submit(_extract, str(_resolve(spec["path"])), dimensions))
            for spec in specs
        ]
        future_values = False
    try:
        for index, (spec, future) in enumerate(futures, 1):
            item = future if future_values else future.result()
            expected = spec.get("sha256")
            if expected and expected != item["sha256"]:
                raise RuntimeError(f"revision mismatch for {item['path']}")
            if not item["windows"]:
                result.append(spec | {"status": "insufficient", "score": None})
                continue
            x = np.zeros((len(item["windows"]), len(names)), dtype=np.float32)
            for row_index, window in enumerate(item["windows"]):
                for name, value in window["values"].items():
                    feature_index = lookup.get(name)
                    if feature_index is not None:
                        x[row_index, feature_index] = float(value)
            window_scores = model.predict_proba(x)[:, 1]
            take = min(top_windows, len(window_scores))
            score = float(np.sort(window_scores)[-take:].mean())
            z = np.minimum(np.abs(x - median) / scale, 20.0)
            distances = np.sqrt(np.mean(z * z, axis=1))
            max_ood_distance = float(distances.max())
            p_value = (1 + sum(reference >= score for reference in calibration_scores)) / (len(calibration_scores) + 1)
            ranked = np.argsort(window_scores)[::-1]
            result.append(
                spec
                | {
                    "status": (
                        "abstained_ood"
                        if ood_limit is not None and max_ood_distance > float(ood_limit)
                        else "scored"
                    ),
                    "actual_sha256": item["sha256"],
                    "windows": len(window_scores),
                    "score": score,
                    "human_null_p_value": p_value,
                    "max_ood_distance": max_ood_distance,
                    "ood_abstain_distance": ood_limit,
                    "top_windows": [
                        {
                            "start_ms": int(item["windows"][row]["start_ms"]),
                            "end_ms": int(item["windows"][row]["end_ms"]),
                            "score": float(window_scores[row]),
                            "ood_distance": float(distances[row]),
                        }
                        for row in ranked[:5]
                    ],
                }
            )
            if index % 100 == 0 or index == len(futures):
                print(f"evaluation {index}/{len(futures)}", flush=True)
    finally:
        if executor_context is not None:
            executor_context.shutdown()
    return result


def _exact_interval(successes: int, total: int, confidence: float = 0.95) -> dict[str, float | int]:
    from scipy.stats import beta

    alpha = 1 - confidence
    lower = 0.0 if successes == 0 else float(beta.ppf(alpha / 2, successes, total - successes + 1))
    upper = 1.0 if successes == total else float(beta.ppf(1 - alpha / 2, successes + 1, total - successes))
    one_sided_upper = 1.0 if successes == total else float(beta.ppf(confidence, successes + 1, total - successes))
    one_sided_lower = 0.0 if successes == 0 else float(beta.ppf(1 - confidence, successes, total - successes + 1))
    return {
        "successes": successes,
        "total": total,
        "rate": successes / total if total else math.nan,
        "two_sided_lower": lower,
        "two_sided_upper": upper,
        "one_sided_95pct_lower": one_sided_lower,
        "one_sided_95pct_upper": one_sided_upper,
    }


def _thresholds(artifact: dict[str, Any]) -> dict[str, float]:
    source = artifact["calibration"]["thresholds"]
    result = {}
    for label, entry in source.items():
        if entry.get("supported") and entry.get("threshold") is not None:
            result[label] = float(entry["threshold"])
    return result


def _threshold_metrics(rows: list[dict[str, Any]], thresholds: dict[str, float], *, positive: bool) -> dict[str, Any]:
    scored = [row for row in rows if row.get("status") == "scored"]
    result = {
        "total": len(rows),
        "scored": len(scored),
        "coverage": len(scored) / len(rows) if rows else math.nan,
        "insufficient": sum(row.get("status") == "insufficient" for row in rows),
        "abstained_ood": sum(row.get("status") == "abstained_ood" for row in rows),
    }
    for label, threshold in thresholds.items():
        detections = sum(float(row["score"]) > threshold for row in scored)
        result[label] = {
            "conditional_on_scored": _exact_interval(detections, len(scored)),
            "operational_all_inputs": _exact_interval(detections, len(rows)),
            "interpretation": (
                "conditional and conservative all-input sensitivity; abstentions are misses"
                if positive
                else "conditional and operational all-input false-positive rate; abstentions are not positives"
            ),
        }
    return result


def _generated_specs(paths: list[Path], heldout_ids: set[int]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records = verify_generation_manifests(paths, project_root=ROOT)
    selected = [record for record in records if int(record["set_id"]) in heldout_ids]
    if {int(record["set_id"]) for record in selected} != heldout_ids:
        raise ValueError("generated manifests do not cover every preregistered heldout source set")
    specs = [
        {
            "cohort": "generated_holdout",
            "generator": str(record["_generator"]),
            "variant": "clean",
            "set_id": int(record["set_id"]),
            "seed": int(record["seed"]),
            "path": str(record["_output_path"]),
            "sha256": str(record["output_sha256"]),
            "manifest": str(record["_manifest_path"]),
            "generation_lineage_sha256": str(record["_generation_lineage_sha256"]),
        }
        for record in selected
    ]
    return specs, records


def _stress_specs(
    paths: list[Path], heldout_ids: set[int], generation_records: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    records = verify_stress_manifests(
        paths, project_root=ROOT, generation_records=generation_records
    )
    selected = [record for record in records if int(record["set_id"]) in heldout_ids]
    return [
        {
            "cohort": "generated_stress_holdout",
            "generator": str(record["generator"]),
            "variant": str(record["variant"]),
            "set_id": int(record["set_id"]),
            "seed": int(record["seed"]),
            "path": str(record["_output_path"]),
            "sha256": str(record["output_sha256"]),
            "manifest": str(record["_manifest_path"]),
            "stress_lineage_sha256": str(record["_stress_lineage_sha256"]),
        }
        for record in selected
    ]


def _public_specs(audit_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    exact, bags = [], []
    for row in audit.get("rows", []):
        local = row.get("local")
        if not local:
            continue
        common = {
            "cohort": "public_incident",
            "set_id": int(row["beatmapset_id"]),
            "beatmap_id": int(row["beatmap_id"]),
            "label": row["label"],
            "confidence": row["confidence"],
            "event_date": row["event_date"],
            "revision_verdict": row["revision_verdict"],
            "path": str(_resolve(local["path"])),
            "sha256": local["sha256"],
        }
        if row["label"] == "verified_positive" and row["revision_verdict"] in {
            "checksum_matched_pre_incident_revision",
            "local_revision_pinned_but_upstream_missing",
        }:
            exact.append(common)
        elif row["label"] == "set_level_candidate" and row["revision_verdict"] in {
            "checksum_matched_pre_incident_revision",
            "local_revision_pinned_but_upstream_missing",
        }:
            bags.append(common)
    return exact, bags


def _hard_negative_specs(path: Path) -> list[dict[str, Any]]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    result = []
    for case in manifest.get("cases", []):
        for revision in case.get("revisions", []):
            if revision.get("label") == "verified_human_hard_negative":
                result.append(
                    {
                        "cohort": "hard_negative",
                        "case_id": case["case_id"],
                        "set_id": int(case["beatmapset_id"]),
                        "beatmap_id": int(revision["beatmap_id"]),
                        "path": str(_resolve(revision["path"])),
                        "sha256": revision["sha256"],
                    }
                )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="One-shot evaluation of a frozen/calibrated v0.3 content model.")
    parser.add_argument("--model", type=Path, default=ROOT / "src" / "osu_ai_detector" / "models" / "content_v2.json")
    parser.add_argument("--sklearn-artifact", type=Path, default=ROOT / "artifacts" / "content_v2_sklearn.joblib")
    parser.add_argument("--training-report", type=Path, default=ROOT / "artifacts" / "content_training_report.json")
    parser.add_argument("--calibration-report", type=Path, default=ROOT / "artifacts" / "content_calibration_report.json")
    parser.add_argument("--human-manifest", type=Path, default=ROOT / "data" / "manifests" / "human_v2_preregistered.json")
    parser.add_argument("--incident-audit", type=Path, default=ROOT / "data" / "manifests" / "incident_revision_audit.json")
    parser.add_argument("--hard-negatives", type=Path, default=ROOT / "data" / "manifests" / "hard_negatives.json")
    parser.add_argument("--generation-manifest", type=Path, action="append", default=[])
    parser.add_argument("--stress-manifest", type=Path, action="append", default=[])
    parser.add_argument(
        "--heldout-split-manifest", type=Path,
        default=ROOT / "data/manifests/paired_v3_preregistered_split.json",
    )
    parser.add_argument("--freeze", type=Path, default=ROOT / "artifacts" / "v03_evaluation_freeze.json")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "evaluation_v03_frozen.json")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    import joblib

    artifact = json.loads(args.model.read_text(encoding="utf-8"))
    if not artifact.get("calibration", {}).get("human_scores"):
        raise SystemExit("Model must be frozen and independently calibrated before final evaluation")
    model_hash = _sha256(args.model)
    bundle = joblib.load(args.sklearn_artifact)
    pre_hash = artifact["calibration"].get("pre_calibration_model_sha256")
    if bundle.get("json_model_sha256") != pre_hash:
        raise SystemExit("Frozen sklearn model does not match the calibrated JSON artifact")

    freeze = {
        "schema_version": 1,
        "created_before_reading_final_test": True,
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_sha256": model_hash,
        "pre_calibration_model_sha256": pre_hash,
        "sklearn_artifact_sha256": _sha256(args.sklearn_artifact),
        "training_report_sha256": _sha256(args.training_report),
        "calibration_report_sha256": _sha256(args.calibration_report),
        "human_manifest_sha256": _sha256(args.human_manifest),
        "incident_audit_sha256": _sha256(args.incident_audit),
        "hard_negatives_sha256": _sha256(args.hard_negatives),
        "generation_manifest_sha256": {str(path): _sha256(path) for path in args.generation_manifest},
        "stress_manifest_sha256": {str(path): _sha256(path) for path in args.stress_manifest},
        "heldout_split_manifest_sha256": _sha256(args.heldout_split_manifest),
        "evaluator_sha256": _sha256(Path(__file__)),
        "decision_rule": artifact["calibration"]["thresholds"],
    }
    if args.freeze.is_file():
        existing = json.loads(args.freeze.read_text(encoding="utf-8"))
        for key in freeze.keys() - {"created_at_utc"}:
            if existing.get(key) != freeze.get(key):
                raise SystemExit(f"Frozen evaluation protocol mismatch: {key}")
        freeze = existing
    else:
        args.freeze.parent.mkdir(parents=True, exist_ok=True)
        args.freeze.write_text(json.dumps(freeze, ensure_ascii=False, indent=2), encoding="utf-8")

    # Only after the complete model/protocol hash has been persisted do we read
    # the preregistered final-test records.
    human_manifest = json.loads(args.human_manifest.read_text(encoding="utf-8"))
    final_records = [record for record in human_manifest.get("records", []) if record.get("split") == "final_test"]
    if len(final_records) != 3000 or any(record.get("status") != "verified" for record in final_records):
        raise SystemExit("Final human corpus must contain exactly 3000 verified rows")
    human_specs = [
        {
            "cohort": "human_final_test",
            "set_id": int(record["set_id"]),
            "beatmap_id": int(record["beatmap_id"]),
            "stars": float(record["stars"]),
            "creator": record["creator"],
            "path": str(_resolve(record["path"])),
            "sha256": record["sha256"],
        }
        for record in final_records
    ]
    if len({spec["set_id"] for spec in human_specs}) != len(human_specs):
        raise SystemExit("Final human corpus is not independent by BeatmapSetID")

    training = json.loads(args.training_report.read_text(encoding="utf-8"))
    training_groups = {row["group"] for row in training["data"]}
    if any(f"set:{spec['set_id']}" in training_groups for spec in human_specs):
        raise SystemExit("Final-test source-set leakage into training")
    split_value = json.loads(args.heldout_split_manifest.read_text(encoding="utf-8"))
    heldout_ids = {
        int(value) for value in split_value.get("heldout_generated_test_set_ids", [])
    }
    if len(heldout_ids) != 10:
        raise SystemExit("Preregistered generated heldout split must contain exactly 10 source sets")
    generated_specs, generation_records = _generated_specs(
        args.generation_manifest, heldout_ids
    )
    generated_specs.extend(
        _stress_specs(args.stress_manifest, heldout_ids, generation_records)
    )
    overlap = sorted({f"set:{spec['set_id']}" for spec in generated_specs} & training_groups)
    if overlap:
        raise SystemExit(f"Generated holdout source leakage into training: {overlap[:10]}")
    exact_public, bag_public = _public_specs(args.incident_audit)
    hard_specs = _hard_negative_specs(args.hard_negatives)

    human_rows = _score_specs(human_specs, bundle, artifact, args.workers)
    generated_rows = _score_specs(generated_specs, bundle, artifact, args.workers) if generated_specs else []
    exact_rows = _score_specs(exact_public, bundle, artifact, args.workers)
    bag_rows = _score_specs(bag_public, bundle, artifact, args.workers)
    hard_rows = _score_specs(hard_specs, bundle, artifact, args.workers)
    thresholds = _thresholds(artifact)

    bag_groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in bag_rows:
        bag_groups[int(row["set_id"])].append(row)
    bag_outcomes = []
    for set_id, rows in sorted(bag_groups.items()):
        scored = [row for row in rows if row.get("score") is not None]
        bag_outcomes.append(
            {
                "set_id": set_id,
                "candidates": len(rows),
                "score": max((float(row["score"]) for row in scored), default=None),
                "members": rows,
            }
        )

    generated_groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in generated_rows:
        generated_groups[int(row["set_id"])].append(row)
    grouped_generated = []
    for set_id, rows in sorted(generated_groups.items()):
        values = sorted(float(row["score"]) for row in rows if row.get("score") is not None)
        grouped_generated.append(
            {
                "set_id": set_id,
                "maps": len(values),
                "min_score": min(values) if values else None,
                "median_score": values[len(values) // 2] if values else None,
                "max_score": max(values) if values else None,
            }
        )

    domain_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in generated_rows:
        domain_key = f"{row['generator']}::{row.get('variant', 'clean')}"
        domain_rows[domain_key].append(row)
    domain_metrics = {
        domain: _threshold_metrics(rows, thresholds, positive=True)
        for domain, rows in sorted(domain_rows.items())
    }
    worst_domains = {}
    for threshold_label in thresholds:
        candidates = [
            (
                metrics[threshold_label]["operational_all_inputs"]["rate"],
                domain,
            )
            for domain, metrics in domain_metrics.items()
            if metrics[threshold_label]["operational_all_inputs"]["total"] > 0
        ]
        if candidates:
            rate, domain = min(candidates)
            worst_domains[threshold_label] = {"domain": domain, "sensitivity": rate}

    report = {
        "schema_version": 1,
        "freeze": freeze,
        "thresholds": thresholds,
        "human_final_test": {
            "metrics": _threshold_metrics(human_rows, thresholds, positive=False),
            "independence_unit": "BeatmapSetID; exactly one difficulty per set",
            "rows": human_rows,
        },
        "generated_holdout": {
            "map_metrics_descriptive_only": _threshold_metrics(generated_rows, thresholds, positive=True),
            "independence_unit": "source song/BeatmapSetID",
            "groups": grouped_generated,
            "per_version_transform": domain_metrics,
            "worst_version_transform": worst_domains,
            "worst_domain_policy": (
                "For every threshold, report the minimum operational_all_inputs sensitivity "
                "across version/transform domains; no micro-average may replace it."
            ),
            "rows": generated_rows,
        },
        "public_exact_revision_positives": {
            "metrics": _threshold_metrics(exact_rows, thresholds, positive=True),
            "independence_unit": "incident BeatmapSetID",
            "rows": exact_rows,
        },
        "public_set_level_bags": {
            "interpretation": "one actioned set is one multiple-instance bag; members are not individual positive labels",
            "bags": bag_outcomes,
        },
        "verified_human_hard_negatives": {
            "metrics_descriptive_only": _threshold_metrics(hard_rows, thresholds, positive=False),
            "independence_unit": "one investigated BeatmapSetID",
            "rows": hard_rows,
        },
        "cautions": [
            "Public incident maps were visible during method research and are external case studies, not a blind test.",
            "A public label applies only to the exact checksum recorded here; replacements and missing revisions are excluded.",
            "Generated variants and windows from one song are dependent and are never counted as independent confidence units.",
            "The content score is not an authorship probability; white-box/revision evidence is evaluated separately.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
