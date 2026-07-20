from __future__ import annotations

"""Freeze a cheap-channel fusion rule using development OOF predictions only."""

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from osu_ai_detector.fusion import (  # noqa: E402
    CHANNELS,
    SCHEMA_VERSION,
    TAIL_TIE_BREAK_SCALE,
    combine_surprisals,
    tail_surprisal,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _key(row: dict[str, Any]) -> tuple[str, int, str, tuple[int, int] | None, str | None]:
    interval = row.get("interval_ms")
    normalized_interval = tuple(map(int, interval)) if interval else None
    return (
        str(row["sha256"]).casefold(),
        int(row["label"]),
        str(row["group"]),
        normalized_interval,
        str(row.get("lineage_sha256")) if row.get("lineage_sha256") else None,
    )


def _sorted_oof_keys(keys: set[tuple]) -> list[tuple]:
    """Sort mixed full-map/window identities without comparing None to tuples.

    A development revision may legitimately occur both as a full-map row
    (``interval_ms=None``) and as one or more fixed windows.  Native tuple
    sorting reaches that field for otherwise identical identities and raises
    on Python 3 because ``None`` and ``tuple`` are not orderable.  Keep the
    original identity untouched and normalize only its deterministic sort key.
    """

    def sortable(key: tuple) -> tuple:
        digest, label, group, interval, lineage = key
        interval_key = (-1, -1) if interval is None else tuple(map(int, interval))
        return (
            str(digest),
            int(label),
            str(group),
            interval is not None,
            interval_key,
            lineage is not None,
            str(lineage or ""),
        )

    return sorted(keys, key=sortable)


def _load_oof(path: Path) -> tuple[dict[tuple, dict[str, Any]], dict[str, Any]]:
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("schema_version") != 1:
        raise SystemExit(f"Unsupported training-report schema: {path}")
    rows = report.get("data")
    selected = report.get("selected")
    scores = selected.get("oof_scores") if isinstance(selected, dict) else None
    if not isinstance(rows, list) or not isinstance(scores, dict):
        raise SystemExit(f"Training report lacks selected OOF rows: {path}")
    expected_score_keys = {str(index) for index in range(len(rows))}
    if set(scores) != expected_score_keys:
        raise SystemExit(f"OOF score coverage is not exact in {path}")
    result: dict[tuple, dict[str, Any]] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise SystemExit(f"Training report row {index} is not an object in {path}")
        if str(index) not in scores:
            raise SystemExit(f"OOF score missing for row {index} in {path}")
        score = float(scores[str(index)])
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise SystemExit(f"Non-finite OOF score in {path}: row {index}")
        digest = str(row.get("sha256") or "").strip().casefold()
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise SystemExit(f"Invalid exact-revision SHA-256 in {path}: row {index}")
        try:
            label = int(row.get("label"))
        except (TypeError, ValueError) as exc:
            raise SystemExit(f"Invalid label in {path}: row {index}") from exc
        if label not in {0, 1} or not str(row.get("group") or "").strip():
            raise SystemExit(f"Invalid label/group identity in {path}: row {index}")
        lineage = row.get("lineage_sha256")
        if label == 1 and not re.fullmatch(r"[0-9a-f]{64}", str(lineage or "").casefold()):
            raise SystemExit(f"Generated OOF row lacks canonical lineage in {path}: row {index}")
        if lineage is not None and not re.fullmatch(
            r"[0-9a-f]{64}", str(lineage).casefold()
        ):
            raise SystemExit(f"Invalid corpus lineage in {path}: row {index}")
        row_path = Path(str(row.get("path") or ""))
        row_path = row_path if row_path.is_absolute() else ROOT / row_path
        if any(token in str(row_path).casefold() for token in ("final_test", "calibration")):
            raise SystemExit(f"Non-development row is forbidden in fusion selection: {row_path}")
        if not row_path.is_file() or _sha256(row_path) != digest:
            raise SystemExit(f"Missing or revision-mismatched OOF source row: {row_path}")
        key = _key(row)
        if key in result:
            raise SystemExit(f"Duplicate fusion identity in {path}: {key}")
        result[key] = dict(row) | {"oof_score": score, "report_index": index}
    return result, report


def _audit_model_report_binding(
    report: dict[str, Any],
    report_path: Path,
    model: dict[str, Any],
    model_path: Path,
) -> dict[str, str]:
    """Bind development OOF scores to the exact fitted base model.

    Calibration appends a human-null block without refitting the estimator, so
    a calibrated artifact legitimately differs from the pre-calibration hash
    in its training report.  In that case the embedded pre-calibration hash is
    the required bridge; every other mismatch is fatal.
    """

    report_hash = str(report.get("model_sha256") or "").strip().casefold()
    if not re.fullmatch(r"[0-9a-f]{64}", report_hash):
        raise SystemExit(f"Training report has no valid model SHA-256: {report_path}")
    current_hash = _sha256(model_path)
    pre_calibration_hash = str(
        (model.get("calibration") or {}).get("pre_calibration_model_sha256") or ""
    ).strip().casefold()
    if report_hash not in {current_hash, pre_calibration_hash}:
        raise SystemExit(
            f"Training report is not bound to the supplied base model: {report_path} -> {model_path}"
        )
    if str(report.get("model") or "") and Path(str(report["model"])).name != model_path.name:
        raise SystemExit(f"Training report names a different base artifact: {report_path}")
    parity = (model.get("training") or {}).get("runtime_parity") or {}
    if parity.get("status") != "verified":
        raise SystemExit(f"Base artifact lacks verified JSON runtime parity: {model_path}")
    return {
        "training_report_sha256": _sha256(report_path),
        "training_report_model_sha256": report_hash,
        "current_model_sha256": current_hash,
        "binding": "current" if report_hash == current_hash else "pre_calibration_hash_bridge",
    }


def _category(generator: str) -> str:
    value = generator.casefold()
    if "splice" in value:
        return "partial_splice"
    if any(token in value for token in ("editor", "reserialize", "strip", "identity")):
        return "serialization_cleanup"
    if any(token in value for token in ("coord", "time", "hitsound", "edit")):
        return "manual_edit"
    if any(token in value for token in ("reflect", "rotate")):
        return "global_transform"
    return "raw_generated"


def _strict_empirical_threshold(values: list[float], alpha: float) -> float:
    ordered = sorted(values)
    # Small development OOF sets do not support a formal guarantee.  This is
    # solely a sensitivity-selection operating point; calibration is separate.
    exceedances = max(int(math.floor(alpha * len(ordered))), 0)
    index = max(0, len(ordered) - exceedances - 1)
    return ordered[index]


def _evaluate(
    rows: list[dict[str, Any]],
    references: dict[str, list[float]],
    method: str,
    weights: dict[str, float],
) -> dict[str, Any]:
    from sklearn.metrics import roc_auc_score

    scores = []
    labels = []
    enriched = []
    for row in rows:
        surprisals = {
            channel: tail_surprisal(
                references[channel],
                float(row[channel]),
                tie_break_scale=TAIL_TIE_BREAK_SCALE,
            )
            for channel in CHANNELS
        }
        score, contributions = combine_surprisals(surprisals, weights, method)
        labels.append(int(row["label"]))
        scores.append(score)
        enriched.append(row | {"fusion_score": score, "contributions": contributions})
    human_scores = [score for score, label in zip(scores, labels) if label == 0]
    threshold = _strict_empirical_threshold(human_scores, 0.01)
    label_group_counts = Counter((int(row["label"]), str(row["group"])) for row in rows)
    metric_weights = [
        1.0 / label_group_counts[(int(row["label"]), str(row["group"]))]
        for row in rows
    ]
    categories: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for row in enriched:
        if int(row["label"]) != 1:
            continue
        categories[_category(str(row.get("generator", "")))][str(row["group"])].append(
            float(row["fusion_score"]) > threshold
        )
    category_sensitivity: dict[str, Any] = {}
    robust_values = []
    for name, groups in sorted(categories.items()):
        group_rates = [sum(values) / len(values) for values in groups.values()]
        sensitivity = sum(group_rates) / len(group_rates)
        category_sensitivity[name] = {
            "independent_groups": len(groups),
            "group_balanced_sensitivity_at_development_1pct_fpr": sensitivity,
        }
        if len(groups) >= 3:
            robust_values.append(sensitivity)
    auc = float(roc_auc_score(labels, scores, sample_weight=metric_weights))
    partial_auc = float(
        roc_auc_score(labels, scores, max_fpr=0.01, sample_weight=metric_weights)
    )
    worst = min(robust_values) if robust_values else 0.0
    objective = 0.45 * worst + 0.45 * partial_auc + 0.10 * auc
    return {
        "method": method,
        "weights": weights,
        "auc": auc,
        "partial_auc_fpr_1pct": partial_auc,
        "development_empirical_1pct_threshold": threshold,
        "category_sensitivity": category_sensitivity,
        "worst_supported_category_sensitivity": worst,
        "selection_objective": objective,
        "oof_scores": scores,
    }


def _candidate_specs() -> list[tuple[str, dict[str, float]]]:
    result = []
    ratios = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0)
    for method in ("weighted_sum_tail_surprisal", "max_weighted_tail_surprisal"):
        for ratio in ratios:
            result.append((method, {"content_v2": 1.0, "revision_forensics_v3": ratio}))
        result.append((method, {"content_v2": 0.0, "revision_forensics_v3": 1.0}))
    return result


def _nested_fusion_audit(
    rows: list[dict[str, Any]], candidate_specs: list[tuple[str, dict[str, float]]],
    *, folds: int = 5, seed: int = 20260713,
) -> dict[str, Any]:
    """Estimate fusion selection honestly with source-group outer folds."""

    import numpy as np
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold

    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int8)
    groups = np.asarray([str(row["group"]) for row in rows])
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    oof_scores: dict[int, float] = {}
    oof_decisions: dict[int, bool] = {}
    fold_reports = []
    for fold, (train_indices, valid_indices) in enumerate(
        splitter.split(np.zeros(len(rows)), labels, groups), 1
    ):
        training_rows = [rows[int(index)] for index in train_indices]
        validation_rows = [rows[int(index)] for index in valid_indices]
        references = {
            channel: sorted(
                float(row[channel]) for row in training_rows if int(row["label"]) == 0
            )
            for channel in CHANNELS
        }
        trials = [
            _evaluate(training_rows, references, method, weights)
            for method, weights in candidate_specs
        ]
        selected = max(
            trials,
            key=lambda item: (
                item["selection_objective"],
                item["worst_supported_category_sensitivity"],
                item["partial_auc_fpr_1pct"],
                item["auc"],
            ),
        )
        validation_scores = []
        validation_labels = []
        for local_index, row in zip(valid_indices, validation_rows, strict=True):
            surprisals = {
                channel: tail_surprisal(
                    references[channel],
                    float(row[channel]),
                    tie_break_scale=TAIL_TIE_BREAK_SCALE,
                )
                for channel in CHANNELS
            }
            score, _contributions = combine_surprisals(
                surprisals, selected["weights"], selected["method"]
            )
            index = int(local_index)
            oof_scores[index] = score
            oof_decisions[index] = score > selected["development_empirical_1pct_threshold"]
            validation_scores.append(score)
            validation_labels.append(int(row["label"]))
        counts = Counter(
            (int(row["label"]), str(row["group"])) for row in validation_rows
        )
        weights = [
            1.0 / counts[(int(row["label"]), str(row["group"]))]
            for row in validation_rows
        ]
        fold_reports.append({
            "fold": fold,
            "training_groups": len({rows[int(index)]["group"] for index in train_indices}),
            "validation_groups": len({row["group"] for row in validation_rows}),
            "selected_method": selected["method"],
            "selected_weights": selected["weights"],
            "auc": float(roc_auc_score(validation_labels, validation_scores, sample_weight=weights)),
            "partial_auc_fpr_1pct": float(roc_auc_score(
                validation_labels, validation_scores, max_fpr=0.01, sample_weight=weights
            )),
        })

    if set(oof_scores) != set(range(len(rows))):
        raise RuntimeError("nested fusion audit did not cover every development row")
    all_scores = [oof_scores[index] for index in range(len(rows))]
    group_counts = Counter((int(row["label"]), str(row["group"])) for row in rows)
    metric_weights = [
        1.0 / group_counts[(int(row["label"]), str(row["group"]))] for row in rows
    ]
    category_groups: dict[str, dict[str, list[bool]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for index, row in enumerate(rows):
        if int(row["label"]) == 1:
            category_groups[_category(str(row.get("generator", "")))][str(row["group"])].append(
                oof_decisions[index]
            )
    category_sensitivity = {}
    for category, grouped in sorted(category_groups.items()):
        rates = [sum(decisions) / len(decisions) for decisions in grouped.values()]
        category_sensitivity[category] = {
            "independent_groups": len(grouped),
            "group_balanced_operational_sensitivity": sum(rates) / len(rates),
        }
    return {
        "protocol": "nested source-BeatmapSetID grouped fusion selection",
        "folds": fold_reports,
        "auc": float(roc_auc_score(labels, all_scores, sample_weight=metric_weights)),
        "partial_auc_fpr_1pct": float(roc_auc_score(
            labels, all_scores, max_fpr=0.01, sample_weight=metric_weights
        )),
        "category_sensitivity": category_sensitivity,
        "warning": "Thresholds are fold-local development operating points, not deployment guarantees.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Select and freeze content+forensic fusion from development OOF predictions."
    )
    parser.add_argument(
        "--content-training-report",
        type=Path,
        default=ROOT / "artifacts" / "content_training_report.json",
    )
    parser.add_argument(
        "--forensic-training-report",
        type=Path,
        default=ROOT / "artifacts" / "forensic_training_report.json",
    )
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
        "--output",
        type=Path,
        default=ROOT / "src" / "osu_ai_detector" / "models" / "cheap_fusion_v1.json",
    )
    parser.add_argument(
        "--report", type=Path, default=ROOT / "artifacts" / "fusion_training_report.json"
    )
    args = parser.parse_args()

    content_rows, content_report = _load_oof(args.content_training_report)
    forensic_rows, forensic_report = _load_oof(args.forensic_training_report)
    common = _sorted_oof_keys(set(content_rows) & set(forensic_rows))
    if not common:
        raise SystemExit("Content and forensic OOF reports contain no common exact revisions")
    missing_content = _sorted_oof_keys(set(forensic_rows) - set(content_rows))
    missing_forensic = _sorted_oof_keys(set(content_rows) - set(forensic_rows))
    if missing_content or missing_forensic:
        raise SystemExit(
            "Content and forensic OOF populations differ; fusion may not select on their intersection "
            f"(content-only={len(missing_forensic)}, forensic-only={len(missing_content)})"
        )
    rows = []
    for key in common:
        first, second = content_rows[key], forensic_rows[key]
        for field in ("label", "group", "sha256"):
            if first[field] != second[field]:
                raise SystemExit(f"OOF report identity disagreement for {key}: {field}")
        rows.append(
            {
                "sha256": first["sha256"],
                "label": int(first["label"]),
                "group": str(first["group"]),
                "generator": str(first.get("generator") or second.get("generator") or "unknown"),
                "path": str(first.get("path") or ""),
                "interval_ms": first.get("interval_ms"),
                "generation_lineage_sha256": first.get("lineage_sha256"),
                "content_v2": float(first["oof_score"]),
                "revision_forensics_v3": float(second["oof_score"]),
            }
        )
    counts = Counter(row["label"] for row in rows)
    if not counts[0] or not counts[1]:
        raise SystemExit("Fusion development rows must contain both human and generated maps")
    references = {
        channel: sorted(float(row[channel]) for row in rows if int(row["label"]) == 0)
        for channel in CHANNELS
    }

    candidate_specs = _candidate_specs()
    candidates = [
        _evaluate(rows, references, method, weights)
        for method, weights in candidate_specs
    ]
    selected = max(
        candidates,
        key=lambda item: (
            item["selection_objective"],
            item["worst_supported_category_sensitivity"],
            item["partial_auc_fpr_1pct"],
            item["auc"],
        ),
    )
    nested_audit = _nested_fusion_audit(rows, candidate_specs)

    content_model = json.loads(args.content_model.read_text(encoding="utf-8"))
    forensic_model = json.loads(args.forensic_model.read_text(encoding="utf-8"))
    report_model_bindings = {
        "content_v2": _audit_model_report_binding(
            content_report, args.content_training_report, content_model, args.content_model
        ),
        "revision_forensics_v3": _audit_model_report_binding(
            forensic_report, args.forensic_training_report, forensic_model, args.forensic_model
        ),
    }
    artifact = {
        "schema_version": SCHEMA_VERSION,
        "model_id": "mapperatorinator-cheap-fusion-v1",
        "scope": "osu!standard Mapperatorinator-family; complete content+revision-forensic map statistic",
        "channels": list(CHANNELS),
        "development_human_oof_reference": references,
        "combination": {
            "method": selected["method"],
            "weights": selected["weights"],
            "scale_transform": (
                "negative_log10_smoothed_upper_tail_rank_against_development_human_oof_"
                "plus_frozen_within_rank_raw_score_tie_break"
            ),
            "tail_tie_break_scale": TAIL_TIE_BREAK_SCALE,
        },
        "base_model_binding": {
            "content_v2": {
                "model_id": content_model.get("model_id"),
                "sha256": _sha256(args.content_model),
            },
            "revision_forensics_v3": {
                "model_id": forensic_model.get("model_id"),
                "sha256": _sha256(args.forensic_model),
            },
        },
        "calibration": {"human_scores": [], "thresholds": {}},
        "training": {
            "protocol": "development-only fusion selection from grouped base-model OOF predictions",
            "independence_unit": "BeatmapSetID/source song",
            "rows": len(rows),
            "human_rows": counts[0],
            "generated_rows": counts[1],
            "groups": len({row["group"] for row in rows}),
            "content_training_report_sha256": _sha256(args.content_training_report),
            "forensic_training_report_sha256": _sha256(args.forensic_training_report),
            "training_report_model_bindings": report_model_bindings,
            "unmatched_content_rows": len(missing_forensic),
            "unmatched_forensic_rows": len(missing_content),
            "selection_metrics": {key: value for key, value in selected.items() if key != "oof_scores"},
            "nested_selection_audit": nested_audit,
        },
        "limitations": [
            "The fused score is a ranking statistic, not P(AI | map).",
            "The forensic contribution can be erased by editor reserialization or deliberate cleanup.",
            "The content contribution may miss heavily edited, mixed, short, or future-generator maps.",
            "A high-confidence verdict requires calibration of this complete fusion statistic on an independent human-null split.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    report = {
        "schema_version": 1,
        "model": str(args.output),
        "model_sha256": _sha256(args.output),
        "data_alignment": {
            "common_rows": len(common),
            "content_only_rows": len(missing_forensic),
            "forensic_only_rows": len(missing_content),
        },
        "selected": selected,
        "nested_selection_audit": nested_audit,
        "candidates": candidates,
        "rows": rows,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in selected.items() if key != "oof_scores"}, indent=2))
    print(args.output)
    print(args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
