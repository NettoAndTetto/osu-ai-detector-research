from __future__ import annotations

"""Train the explicitly separated Mapperatorinator revision-forensic model."""

import argparse
import concurrent.futures
import dataclasses
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from osu_ai_detector.advanced_features import extract_windows  # noqa: E402
from osu_ai_detector.corpus_integrity import verify_generation_manifests  # noqa: E402
from osu_ai_detector.forensic import (  # noqa: E402
    forensic_feature_family,
    forensic_representation_audit,
    forensic_values,
)
from osu_ai_detector.parser import parse_beatmap  # noqa: E402
from train_content_detector import (  # noqa: E402
    MapSpec,
    _aggregate_map_predictions,
    _export_tree,
    _generation_specs,
    _group_balanced_map_weights,
    _hard_negative_specs,
    _human_stress_specs,
    _nested_candidate_metrics,
    _paired_window_specs,
    _parse_path_prefix_maps,
    _registered_human_specs,
    _paired_reference_specs,
    _preregistered_heldout_ids,
    _sample_weights,
    _stress_specs,
)


EXTRACTOR_SCHEMA = "forensic-v3-allowlist-1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _extractor_fingerprint() -> str:
    payload = {
        "schema": EXTRACTOR_SCHEMA,
        "advanced_features_sha256": _sha256(ROOT / "src" / "osu_ai_detector" / "advanced_features.py"),
        "forensic_sha256": _sha256(ROOT / "src" / "osu_ai_detector" / "forensic.py"),
        "parser_sha256": _sha256(ROOT / "src" / "osu_ai_detector" / "parser.py"),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _feature_payload_sha256(item: dict[str, Any]) -> str:
    payload = {
        "extractor_fingerprint": item.get("extractor_fingerprint"),
        "sha256": item.get("sha256"),
        "windows": item.get("windows"),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _extract_one(spec: MapSpec, fingerprint: str) -> dict[str, Any]:
    path = Path(spec.path)
    digest = _sha256(path)
    beatmap = parse_beatmap(path)
    rows: list[dict[str, Any]] = []
    for window in extract_windows(beatmap, window_ms=24_000, stride_ms=8_000, min_objects=12):
        if spec.interval_ms is not None:
            overlap = max(
                0,
                min(window.end_ms, spec.interval_ms[1]) - max(window.start_ms, spec.interval_ms[0]),
            )
            if overlap < 8_000:
                continue
        rows.append(
            {
                "start_ms": window.start_ms,
                "end_ms": window.end_ms,
                "object_count": window.object_count,
                "values": forensic_values(window),
            }
        )
    item = {
        "schema": EXTRACTOR_SCHEMA,
        "extractor_fingerprint": fingerprint,
        "spec": dataclasses.asdict(spec),
        "sha256": digest,
        "windows": rows,
    }
    item["feature_payload_sha256"] = _feature_payload_sha256(item)
    return item


def _extract_all(
    specs: list[MapSpec],
    workers: int,
    cache: Path,
    *,
    return_insufficient: bool = False,
) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    fingerprint = _extractor_fingerprint()
    cached: dict[tuple[str, str, tuple[int, int] | None], dict[str, Any]] = {}
    cached_by_content: dict[
        tuple[str, tuple[int, int] | None], dict[str, Any] | None
    ] = {}
    if cache.is_file():
        for line in cache.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("spec"), dict)
                or not isinstance(item.get("windows"), list)
            ):
                continue
            try:
                payload_hash = _feature_payload_sha256(item)
            except (TypeError, ValueError):
                continue
            if (
                item.get("schema") != EXTRACTOR_SCHEMA
                or item.get("extractor_fingerprint") != fingerprint
                or item.get("feature_payload_sha256") != payload_hash
            ):
                continue
            spec = item["spec"]
            interval = tuple(spec["interval_ms"]) if spec.get("interval_ms") else None
            digest = str(item.get("sha256") or "")
            cached[(spec["path"], digest, interval)] = item
            content_key = (digest, interval)
            previous = cached_by_content.get(content_key)
            if previous is None and content_key not in cached_by_content:
                cached_by_content[content_key] = item
            elif previous is not None and previous.get("feature_payload_sha256") != item.get(
                "feature_payload_sha256"
            ):
                cached_by_content[content_key] = None

    resolved: dict[int, dict[str, Any]] = {}
    pending: list[tuple[int, MapSpec, str]] = []
    cache_metadata_changed = False
    for index, spec in enumerate(specs):
        digest = _sha256(Path(spec.path))
        key = (spec.path, digest, spec.interval_ms)
        item = cached.get(key)
        if item is None:
            item = cached_by_content.get((digest, spec.interval_ms))
        if item is not None:
            current_spec = dataclasses.asdict(spec)
            cached_item = dict(item)
            if cached_item.get("spec") != current_spec:
                cache_metadata_changed = True
            cached_item["spec"] = current_spec
            resolved[index] = cached_item
        else:
            pending.append((index, spec, digest))

    if pending:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(_extract_one, spec, fingerprint): index
                for index, spec, _ in pending
            }
            for completed, future in enumerate(concurrent.futures.as_completed(futures), 1):
                resolved[futures[future]] = future.result()
                if completed % 100 == 0 or completed == len(pending):
                    print(f"forensic features {completed}/{len(pending)}", flush=True)

    if pending or cache_metadata_changed:
        cache.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache.with_suffix(cache.suffix + ".tmp")
        temporary.write_text(
            "".join(
                json.dumps(resolved[index], ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
                for index in sorted(resolved)
            ),
            encoding="utf-8",
        )
        temporary.replace(cache)
    result = [resolved[index] for index in range(len(specs)) if resolved[index]["windows"]]
    insufficient = [
        {
            "spec": resolved[index]["spec"],
            "sha256": resolved[index]["sha256"],
            "reason": "no 24-second window with >=12 objects satisfying the registered interval gate",
        }
        for index in range(len(specs))
        if not resolved[index]["windows"]
    ]
    return (result, insufficient) if return_insufficient else result


def _matrix(items: list[dict[str, Any]]):
    import numpy as np

    names = sorted({name for item in items for row in item["windows"] for name in row["values"]})
    lookup = {name: index for index, name in enumerate(names)}
    rows: list[list[float]] = []
    labels: list[int] = []
    map_indices: list[int] = []
    for map_index, item in enumerate(items):
        for row in item["windows"]:
            vector = [0.0] * len(names)
            for name, value in row["values"].items():
                vector[lookup[name]] = float(value)
            rows.append(vector)
            labels.append(int(item["spec"]["label"]))
            map_indices.append(map_index)
    return (
        np.asarray(rows, dtype=np.float32),
        np.asarray(labels, dtype=np.int8),
        np.asarray(map_indices, dtype=np.int32),
        names,
    )


def _candidate_metrics(items, x, y, map_indices, candidate, folds: int, seed: int):
    import numpy as np
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold

    map_y = np.asarray([int(item["spec"]["label"]) for item in items])
    groups = np.asarray([item["spec"]["group"] for item in items])
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    oof: dict[int, float] = {}
    fold_results = []
    for fold, (train_maps, valid_maps) in enumerate(splitter.split(np.zeros(len(items)), map_y, groups), 1):
        train_set = set(map(int, train_maps))
        valid_set = set(map(int, valid_maps))
        train_mask = np.asarray([int(index) in train_set for index in map_indices])
        valid_mask = np.asarray([int(index) in valid_set for index in map_indices])
        model = ExtraTreesClassifier(
            n_estimators=int(candidate["n_estimators"]),
            max_depth=candidate["max_depth"],
            min_samples_leaf=int(candidate["min_samples_leaf"]),
            max_features=candidate["max_features"],
            bootstrap=False,
            n_jobs=-1,
            random_state=seed + fold,
        )
        weights = _sample_weights(items, map_indices, train_set)
        model.fit(x[train_mask], y[train_mask], sample_weight=weights[train_mask])
        raw = model.predict_proba(x[valid_mask])[:, 1]
        scores = _aggregate_map_predictions(
            items,
            map_indices[valid_mask],
            raw,
            valid_set,
            int(candidate.get("aggregation_top_windows", 2)),
        )
        oof.update(scores)
        indices = list(scores)
        labels = [int(items[index]["spec"]["label"]) for index in indices]
        values = [scores[index] for index in indices]
        metric_weights = _group_balanced_map_weights(items, indices)
        fold_results.append(
            {
                "fold": fold,
                "maps": len(scores),
                "independent_groups": len({items[index]["spec"]["group"] for index in scores}),
                "auc": float(roc_auc_score(labels, values, sample_weight=metric_weights)),
                "partial_auc_fpr_1pct": float(
                    roc_auc_score(labels, values, max_fpr=0.01, sample_weight=metric_weights)
                ),
            }
        )
    indices = sorted(oof)
    labels = [int(items[index]["spec"]["label"]) for index in indices]
    values = [oof[index] for index in indices]
    metric_weights = _group_balanced_map_weights(items, indices)
    return {
        "candidate": candidate,
        "auc": float(roc_auc_score(labels, values, sample_weight=metric_weights)),
        "partial_auc_fpr_1pct": float(
            roc_auc_score(labels, values, max_fpr=0.01, sample_weight=metric_weights)
        ),
        "folds": fold_results,
        "oof_scores": {str(index): oof[index] for index in indices},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the v3 source-anchored revision-forensic ensemble.")
    parser.add_argument("--human-root", type=Path, default=ROOT / "data" / "human_v2" / "development")
    parser.add_argument(
        "--human-manifest",
        type=Path,
        default=ROOT / "data" / "manifests" / "human_v2_preregistered.json",
        help="Frozen manifest whose exact development rows are the only ordinary human negatives.",
    )
    parser.add_argument("--expected-human-maps", type=int, default=1000)
    parser.add_argument("--paired-human-root", type=Path, action="append", default=[])
    parser.add_argument("--generation-manifest", type=Path, action="append", required=True)
    parser.add_argument(
        "--path-prefix-map",
        action="append",
        default=[],
        metavar="LOCAL=REMOTE",
        help="Rebase paths embedded in immutable manifests without changing their bytes.",
    )
    parser.add_argument("--stress-manifest", type=Path, action="append", default=[])
    parser.add_argument(
        "--human-stress-manifest", type=Path, action="append", default=None,
        help="Byte-verified symmetric human transforms (frozen paired-v3 manifest by default).",
    )
    parser.add_argument("--hard-negatives", type=Path, default=ROOT / "data" / "manifests" / "hard_negatives.json")
    parser.add_argument(
        "--exclude-heldout-split-manifest",
        type=Path,
        default=ROOT / "data" / "manifests" / "paired_v3_preregistered_split.json",
        help="Preregistered paired-v3 split whose heldout source SetIDs are forbidden in training.",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=4)
    parser.add_argument(
        "--selection-trees", type=int, default=64,
        help="Trees used for inner ranking only; outer OOF and deployment use the full candidate forest.",
    )
    parser.add_argument("--seed", type=int, default=20260713)
    parser.add_argument("--cache", type=Path, default=ROOT / "artifacts" / "forensic_features_development.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "src" / "osu_ai_detector" / "models" / "forensic_v3.json")
    parser.add_argument("--sklearn-artifact", type=Path, default=ROOT / "artifacts" / "forensic_v3_sklearn.joblib")
    parser.add_argument("--report", type=Path, default=ROOT / "artifacts" / "forensic_training_report.json")
    args = parser.parse_args()
    try:
        path_prefix_maps = _parse_path_prefix_maps(args.path_prefix_map)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if args.selection_trees < 16:
        raise SystemExit("--selection-trees must be at least 16")
    human_stress_manifests = args.human_stress_manifest or [
        ROOT / "data" / "manifests" / "paired_v3_human_stress.json"
    ]

    forbidden = str(args.human_root).lower()
    if "final_test" in forbidden or "calibration" in forbidden:
        raise SystemExit("Training is restricted to the preregistered development split")

    try:
        specs, human_manifest_audit = _registered_human_specs(
            args.human_manifest,
            expected_maps=args.expected_human_maps,
            allowed_root=args.human_root,
        )
    except (FileNotFoundError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Preregistered human development audit failed closed: {exc}") from exc
    for root in args.paired_human_root:
        specs.extend(_paired_reference_specs(root))
    specs.extend(_hard_negative_specs(args.hard_negatives))
    try:
        verified_generation_records = verify_generation_manifests(
            args.generation_manifest,
            project_root=ROOT,
            path_prefix_maps=path_prefix_maps,
        )
        specs.extend(_paired_window_specs(verified_generation_records))
        specs.extend(
            _generation_specs(
                args.generation_manifest,
                verified_records=verified_generation_records,
            )
        )
        specs.extend(
            _stress_specs(
                args.stress_manifest,
                generation_records=verified_generation_records,
                path_prefix_maps=path_prefix_maps,
            )
        )
        specs.extend(
            _human_stress_specs(
                human_stress_manifests,
                path_prefix_maps=path_prefix_maps,
            )
        )
    except (FileNotFoundError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Generated/stress corpus audit failed closed: {exc}") from exc
    excluded_set_ids: set[int] = set()
    heldout_split_audit: dict[str, Any] = {"enabled": False}
    if args.exclude_heldout_split_manifest:
        try:
            excluded_set_ids, heldout_split_audit = _preregistered_heldout_ids(
                args.exclude_heldout_split_manifest
            )
            heldout_split_audit["enabled"] = True
        except (FileNotFoundError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise SystemExit(f"Preregistered heldout split audit failed closed: {exc}") from exc
        specs = [spec for spec in specs if spec.group not in {f"set:{value}" for value in excluded_set_ids}]
    unique: dict[tuple[int, str, tuple[int, int] | None], MapSpec] = {
        (spec.label, _sha256(Path(spec.path)), spec.interval_ms): spec for spec in specs
    }
    specs = list(unique.values())
    leaked = sorted(
        set_id for set_id in excluded_set_ids if any(spec.group == f"set:{set_id}" for spec in specs)
    )
    if leaked:
        raise SystemExit(f"Preregistered heldout source groups leaked into training: {leaked}")
    ai_groups = {spec.group for spec in specs if spec.label == 1}
    if len(ai_groups) < args.folds:
        raise SystemExit("Not enough independent AI source-song groups for grouped cross-validation")
    print(
        json.dumps(
            {
                "maps": len(specs),
                "labels": dict(Counter(spec.label for spec in specs)),
                "independent_groups": len({spec.group for spec in specs}),
                "ai_source_groups": len(ai_groups),
                "generators": dict(Counter(spec.generator for spec in specs if spec.label == 1)),
            }
        ),
        flush=True,
    )

    items, insufficient = _extract_all(
        specs,
        args.workers,
        args.cache,
        return_insufficient=True,
    )
    print(
        json.dumps(
            {
                "scorable_maps": len(items),
                "insufficient_maps": len(insufficient),
                "insufficient_labels": dict(Counter(
                    item["spec"]["label"] for item in insufficient
                )),
            }
        ),
        flush=True,
    )
    x, y, map_indices, feature_names = _matrix(items)
    tree_candidates = [
        {"n_estimators": 220, "max_depth": 10, "min_samples_leaf": 4, "max_features": 0.55},
        {"n_estimators": 220, "max_depth": 16, "min_samples_leaf": 3, "max_features": 0.70},
        {"n_estimators": 220, "max_depth": None, "min_samples_leaf": 5, "max_features": "sqrt"},
    ]
    candidates = [
        candidate | {"aggregation_top_windows": top_windows}
        for candidate in tree_candidates
        for top_windows in (1, 2, 3)
    ]
    best = _nested_candidate_metrics(
        items,
        x,
        y,
        map_indices,
        candidates,
        outer_folds=args.folds,
        inner_folds=args.inner_folds,
        seed=args.seed,
        selection_n_estimators=args.selection_trees,
    )
    trials = best["selection_trials"]
    print(
        json.dumps(
            {key: value for key, value in best.items() if key not in {"oof_scores", "selection_trials"}},
            ensure_ascii=False,
        ),
        flush=True,
    )

    import joblib
    import numpy as np
    import sklearn
    from sklearn.ensemble import ExtraTreesClassifier

    aggregation_top_windows = int(best["candidate"]["aggregation_top_windows"])
    final_parameters = {
        key: value
        for key, value in best["candidate"].items()
        if key != "aggregation_top_windows"
    }
    model = ExtraTreesClassifier(
        **final_parameters,
        bootstrap=False,
        n_jobs=-1,
        random_state=args.seed,
    )
    all_maps = set(range(len(items)))
    weights = _sample_weights(items, map_indices, all_maps)
    model.fit(x, y, sample_weight=weights)
    human_x = x[y == 0]
    minimum = np.min(human_x, axis=0)
    maximum = np.max(human_x, axis=0)
    importance = np.argsort(model.feature_importances_)[::-1][:60]

    manifest_paths = args.generation_manifest + args.stress_manifest + human_stress_manifests
    artifact = {
        "schema_version": 1,
        "model_id": "mapperatorinator-forensic-v3",
        "scope": "osu!standard Mapperatorinator revision/export provenance; source-derived mechanical features",
        "window_ms": 24_000,
        "stride_ms": 8_000,
        "min_objects": 12,
        "aggregation_top_windows": aggregation_top_windows,
        "feature_names": feature_names,
        "trees": [_export_tree(estimator) for estimator in model.estimators_],
        "human_development_range": {"minimum": minimum.tolist(), "maximum": maximum.tolist()},
        "calibration": {"human_scores": [], "thresholds": {}},
        "representation_audit": forensic_representation_audit(feature_names),
        "training": {
            "independence_unit": "BeatmapSetID/source song",
            "maps": len(items),
            "windows": int(len(x)),
            "human_maps": sum(int(item["spec"]["label"]) == 0 for item in items),
            "ai_maps": sum(int(item["spec"]["label"]) == 1 for item in items),
            "ai_groups": len({item["spec"]["group"] for item in items if int(item["spec"]["label"]) == 1}),
            "generators": dict(Counter(item["spec"]["generator"] for item in items if int(item["spec"]["label"]) == 1)),
            "human_sources": dict(Counter(item["spec"]["generator"] for item in items if int(item["spec"]["label"]) == 0)),
            "insufficient_maps": insufficient,
            "manifest_sha256": {str(path): _sha256(path) for path in manifest_paths},
            "human_development_manifest": human_manifest_audit,
            "excluded_preregistered_heldout_set_ids": sorted(excluded_set_ids),
            "heldout_split_audit": heldout_split_audit,
            "exclude_heldout_split_manifest_sha256": (
                _sha256(args.exclude_heldout_split_manifest) if args.exclude_heldout_split_manifest else None
            ),
            "extractor_fingerprint": _extractor_fingerprint(),
            "trainer_source_sha256": _sha256(Path(__file__)),
            "corpus_integrity_source_sha256": _sha256(
                ROOT / "src" / "osu_ai_detector" / "corpus_integrity.py"
            ),
            "runtime_versions": {
                "python": sys.version,
                "numpy": np.__version__,
                "scikit_learn": sklearn.__version__,
            },
            "random_seed": args.seed,
            "grouped_cv_folds": args.folds,
            "nested_inner_grouped_cv_folds": args.inner_folds,
            "inner_selection_trees": args.selection_trees,
            "model_selection_protocol": "nested_stratified_group_cv",
            "selected_hyperparameters": final_parameters | {
                "aggregation_top_windows": aggregation_top_windows
            },
            "grouped_oof_auc": best["auc"],
            "grouped_oof_partial_auc_fpr_1pct": best["partial_auc_fpr_1pct"],
        },
        "top_global_features": [
            {
                "feature": feature_names[int(index)],
                "family": forensic_feature_family(feature_names[int(index)]),
                "importance": float(model.feature_importances_[index]),
            }
            for index in importance
        ],
        "source_basis": [
            "Mapperatorinator/osuT5 tokenizers quantize time/position/SV before decoding.",
            "Mapperatorinator postprocessor rounds decoded coordinates/times and serializes SV/timing fields.",
            "Mapperatorinator beatmap templates and writer defaults create revision-level serialization traces.",
        ],
        "limitations": [
            "The score is revision-forensic evidence, not P(AI | map) and not proof of authorship.",
            "Editor saves and manual cleanup can erase these fingerprints; a negative result cannot exclude AI use.",
            "Human maps can independently share defaults or grids; high-confidence use requires independent human-null calibration.",
            "This channel must be reported separately from serialization-independent content and white-box likelihood evidence.",
        ],
    }
    from osu_ai_detector.forensic import ForensicEnsemble

    parity_indices = np.unique(
        np.linspace(0, len(x) - 1, num=min(len(x), 257), dtype=np.int64)
    )
    sklearn_parity = model.predict_proba(x[parity_indices])[:, 1]
    runtime = ForensicEnsemble(artifact)
    runtime_parity = np.asarray(
        [runtime.score_vector(x[int(index)].astype(float).tolist())[0] for index in parity_indices],
        dtype=np.float64,
    )
    max_parity_error = float(np.max(np.abs(sklearn_parity - runtime_parity)))
    if max_parity_error > 1e-12:
        raise RuntimeError(
            f"forensic JSON runtime parity failure: max absolute error {max_parity_error:.3g}"
        )
    artifact["training"]["runtime_parity"] = {
        "sampled_windows": int(len(parity_indices)),
        "max_absolute_probability_error": max_parity_error,
        "required_tolerance": 1e-12,
        "status": "verified",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    args.sklearn_artifact.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "feature_names": feature_names,
            "window_ms": 24_000,
            "stride_ms": 8_000,
            "min_objects": 12,
            "aggregation_top_windows": aggregation_top_windows,
            "json_model_sha256": _sha256(args.output),
        },
        args.sklearn_artifact,
        compress=3,
    )
    report = {
        "schema_version": 1,
        "model": str(args.output),
        "model_sha256": _sha256(args.output),
        "sklearn_artifact": str(args.sklearn_artifact),
        "sklearn_artifact_sha256": _sha256(args.sklearn_artifact),
        "trials": trials,
        "selected": best,
        "insufficient": insufficient,
        "data": [item["spec"] | {"sha256": item["sha256"], "windows": len(item["windows"])} for item in items],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(args.output)
    print(args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
