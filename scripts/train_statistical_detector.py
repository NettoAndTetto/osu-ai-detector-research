from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from osu_ai_detector.advanced_features import extract_windows, hash_ngrams  # noqa: E402
from osu_ai_detector.parser import Beatmap, parse_beatmap  # noqa: E402


@dataclasses.dataclass(frozen=True)
class WindowRow:
    split: str
    label: int
    group: str
    map_key: str
    generator: str
    path: str
    start_ms: int
    end_ms: int
    numeric: dict[str, float]
    hashed: dict[int, float]


def _set_id(beatmap: Beatmap, path: Path) -> str:
    raw = beatmap.metadata.get("BeatmapSetID", "")
    if raw and raw != "-1":
        return raw
    for parent in path.parents:
        if parent.name.isdigit():
            return parent.name
    return hashlib.sha256(str(path).encode()).hexdigest()[:12]


def _map_key(path: Path, beatmap: Beatmap) -> str:
    beatmap_id = beatmap.metadata.get("BeatmapID", "")
    return f"b:{beatmap_id}" if beatmap_id and beatmap_id != "-1" else f"p:{path.resolve()}"


def _iter_human(root: Path, split: str, dimensions: int) -> Iterable[WindowRow]:
    for path in sorted(root.rglob("*.osu")):
        try:
            beatmap = parse_beatmap(path)
        except Exception as exc:
            print(f"skip {path}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        if beatmap.mode != 0:
            continue
        group = "set:" + _set_id(beatmap, path)
        key = _map_key(path, beatmap)
        for window in extract_windows(beatmap):
            yield WindowRow(
                split=split, label=0, group=group, map_key=key, generator="human",
                path=str(path), start_ms=window.start_ms, end_ms=window.end_ms,
                numeric=window.values, hashed=hash_ngrams(window.sequence_tokens, dimensions),
            )


def _generation_manifests(split: str) -> list[Path]:
    return sorted((ROOT / "data" / "manifests").glob(f"paired_{split}_*_generation.json"))


def _iter_generated(split: str, dimensions: int) -> Iterable[WindowRow]:
    for manifest_path in _generation_manifests(split):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        config = str(manifest.get("corpus_variant", manifest.get("config", manifest_path.stem)))
        for record in manifest.get("records", []):
            if record.get("status") not in {"generated", "cached"}:
                continue
            path = Path(record["output"])
            if not path.is_absolute():
                path = ROOT / path
            if not path.is_file():
                continue
            beatmap = parse_beatmap(path)
            group = f"set:{record['set_id']}"
            key = f"generated:{config}:{record['set_id']}:{record['seed']}"
            for window in extract_windows(beatmap):
                yield WindowRow(
                    split=split, label=1, group=group, map_key=key, generator=config,
                    path=str(path), start_ms=window.start_ms, end_ms=window.end_ms,
                    numeric=window.values, hashed=hash_ngrams(window.sequence_tokens, dimensions),
                )


def _iter_stress(split: str, dimensions: int) -> Iterable[WindowRow]:
    manifest_path = ROOT / "data" / "manifests" / f"paired_{split}_stress.json"
    if not manifest_path.is_file():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for record in manifest.get("records", []):
        path = Path(record["output"])
        if not path.is_absolute():
            path = ROOT / path
        if not path.is_file():
            continue
        beatmap = parse_beatmap(path)
        interval = record.get("interval_ms")
        group = f"set:{record['set_id']}"
        key = f"stress:{record['generator']}:{record['variant']}:{record['set_id']}:{record['seed']}"
        for window in extract_windows(beatmap):
            if interval is not None:
                overlap = max(0, min(window.end_ms, int(interval[1])) - max(window.start_ms, int(interval[0])))
                if overlap < 8000:
                    continue
            yield WindowRow(
                split=split, label=1, group=group, map_key=key,
                generator=f"{record['generator']}:{record['variant']}", path=str(path),
                start_ms=window.start_ms, end_ms=window.end_ms, numeric=window.values,
                hashed=hash_ngrams(window.sequence_tokens, dimensions),
            )


def _load_rows(dimensions: int) -> tuple[list[WindowRow], list[WindowRow]]:
    train = list(_iter_human(ROOT / "data" / "raw" / "human_ranked", "train", dimensions))
    train.extend(_iter_generated("train", dimensions))
    train.extend(_iter_stress("train", dimensions))
    test = list(_iter_human(ROOT / "data" / "raw" / "human_blind_holdout", "test", dimensions))
    test.extend(_iter_generated("test", dimensions))
    return train, test


def _matrices(rows: list[WindowRow], names: list[str], dimensions: int):
    import numpy as np
    from scipy.sparse import csr_matrix

    numeric = np.asarray([[row.numeric.get(name, 0.0) for name in names] for row in rows], dtype=np.float64)
    indices: list[int] = []
    values: list[float] = []
    indptr = [0]
    for row in rows:
        for index, value in sorted(row.hashed.items()):
            indices.append(index)
            values.append(value)
        indptr.append(len(indices))
    hashed = csr_matrix((values, indices, indptr), shape=(len(rows), dimensions), dtype=np.float64)
    labels = np.asarray([row.label for row in rows], dtype=np.int8)
    groups = np.asarray([row.group for row in rows])
    return numeric, hashed, labels, groups


def _fit_pair(x_numeric, x_hashed, labels, c: float):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    numeric = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=c, class_weight="balanced", max_iter=3000, solver="liblinear", random_state=1337),
    )
    sequence = LogisticRegression(
        C=c, class_weight="balanced", max_iter=3000, solver="liblinear", random_state=1337,
    )
    numeric.fit(x_numeric, labels)
    sequence.fit(x_hashed, labels)
    return numeric, sequence


def _aggregate(rows: list[WindowRow], numeric, sequence) -> dict[str, dict[str, object]]:
    buckets: dict[str, dict[str, object]] = {}
    for row, num, seq in zip(rows, numeric, sequence):
        bucket = buckets.setdefault(row.map_key, {
            "label": row.label, "group": row.group, "generator": row.generator,
            "path": row.path, "numeric_windows": [], "sequence_windows": [],
            "combined_windows": [], "concordance_windows": [],
        })
        bucket["numeric_windows"].append(float(num))
        bucket["sequence_windows"].append(float(seq))
        bucket["combined_windows"].append((float(num) + float(seq)) / 2)
        bucket["concordance_windows"].append(min(float(num), float(seq)))
    for bucket in buckets.values():
        nums = sorted(bucket.pop("numeric_windows"), reverse=True)
        seqs = sorted(bucket.pop("sequence_windows"), reverse=True)
        combined = sorted(bucket.pop("combined_windows"), reverse=True)
        concordance = sorted(bucket.pop("concordance_windows"), reverse=True)
        # Overlapping 16 s windows mean a genuine local segment normally appears twice.
        count_n = min(2, len(nums))
        count_s = min(2, len(seqs))
        bucket["numeric"] = sum(nums[:count_n]) / count_n
        bucket["sequence"] = sum(seqs[:count_s]) / count_s
        count_c = min(2, len(combined))
        count_k = min(2, len(concordance))
        bucket["combined"] = sum(combined[:count_c]) / count_c
        bucket["concordance"] = sum(concordance[:count_k]) / count_k
        bucket["windows"] = max(len(nums), len(seqs))
    return buckets


def _quantile(values: list[float], q: float) -> float:
    if not values:
        return 1.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] * (high - position) + ordered[high] * (position - low)


def _calibrate(maps: dict[str, dict[str, object]]) -> dict[str, float]:
    human_combined = [float(x["combined"]) for x in maps.values() if x["label"] == 0]
    human_concordance = [float(x["concordance"]) for x in maps.values() if x["label"] == 0]
    return {
        "suspicious_combined": min(0.999999, _quantile(human_combined, 0.99) + 1e-6),
        "high_combined": min(0.999999, max(human_combined, default=0.999998) + 1e-6),
        "high_concordance": min(0.999999, max(human_concordance, default=0.999998) + 1e-6),
    }


def _metrics(maps: dict[str, dict[str, object]], thresholds: dict[str, float]) -> dict[str, object]:
    by_generator: dict[str, dict[str, int]] = defaultdict(lambda: {"maps": 0, "suspicious": 0, "high": 0})
    details = []
    for key, item in sorted(maps.items()):
        high = (
            int(item["windows"]) >= 2
            and item["combined"] >= thresholds["high_combined"]
            and item["concordance"] >= thresholds["high_concordance"]
        )
        suspicious = high or item["combined"] >= thresholds["suspicious_combined"]
        bucket = by_generator[str(item["generator"])]
        bucket["maps"] += 1
        bucket["suspicious"] += int(suspicious)
        bucket["high"] += int(high)
        details.append({"map_key": key, **item, "suspicious": suspicious, "high": high})
    return {"by_generator": dict(by_generator), "maps": details}


def _oof_predictions(rows: list[WindowRow], x_numeric, x_hashed, labels, groups, c: float):
    import numpy as np
    from sklearn.model_selection import StratifiedGroupKFold

    numeric = np.zeros(len(rows), dtype=float)
    sequence = np.zeros(len(rows), dtype=float)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=1337)
    for train_index, valid_index in splitter.split(x_numeric, labels, groups):
        num_model, seq_model = _fit_pair(x_numeric[train_index], x_hashed[train_index], labels[train_index], c)
        numeric[valid_index] = num_model.predict_proba(x_numeric[valid_index])[:, 1]
        sequence[valid_index] = seq_model.predict_proba(x_hashed[valid_index])[:, 1]
    return numeric, sequence


def _select_c(rows, x_numeric, x_hashed, labels, groups, candidates: list[float]):
    from sklearn.metrics import roc_auc_score

    trials = []
    for c in candidates:
        num, seq = _oof_predictions(rows, x_numeric, x_hashed, labels, groups, c)
        maps = _aggregate(rows, num, seq)
        thresholds = _calibrate(maps)
        metrics = _metrics(maps, thresholds)
        map_items = list(maps.values())
        auc = roc_auc_score(
            [x["label"] for x in map_items], [x["combined"] for x in map_items]
        )
        ai = [x for x in metrics["maps"] if x["label"] == 1]
        high_tpr = sum(x["high"] for x in ai) / len(ai) if ai else 0.0
        suspicious_tpr = sum(x["suspicious"] for x in ai) / len(ai) if ai else 0.0
        trials.append({
            "c": c, "auc": auc, "high_tpr_at_oof_human_fpr_0": high_tpr,
            "suspicious_tpr": suspicious_tpr, "thresholds": thresholds,
        })
        print(json.dumps(trials[-1]))
    best = max(trials, key=lambda x: (x["high_tpr_at_oof_human_fpr_0"], x["auc"], -x["c"]))
    return float(best["c"]), trials


def _export_model(numeric_model, sequence_model, feature_names, dimensions, thresholds, metadata):
    scaler = numeric_model.named_steps["standardscaler"]
    classifier = numeric_model.named_steps["logisticregression"]
    artifact = {
        "schema_version": 1,
        "model_id": "mapperatorinator-statistical-v1",
        "scope": "Mapperatorinator V28-V32 osu!standard; 16-second local windows",
        "window_ms": 16_000,
        "stride_ms": 8_000,
        "min_objects": 12,
        "min_high_windows": 2,
        "aggregation": "mean of top two window scores per channel",
        "numeric": {
            "feature_names": feature_names,
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
            "weights": classifier.coef_[0].tolist(),
            "intercept": float(classifier.intercept_[0]),
        },
        "sequence": {
            "dimensions": dimensions,
            "hash": "signed blake2b-64, person=osu-ai-v1, log1p counts, L2 normalized",
            "weights": sequence_model.coef_[0].tolist(),
            "intercept": float(sequence_model.intercept_[0]),
        },
        "thresholds": thresholds,
        "metadata": metadata,
        "limitations": [
            "Scores are discriminative model outputs, not calibrated authorship probabilities.",
            "Public incident maps were excluded from fitting and threshold selection.",
            "A negative result cannot rule out edited, mixed, or future-generator AI mapping.",
        ],
    }
    path = ROOT / "src" / "osu_ai_detector" / "models" / "statistical_v1.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(artifact, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the grouped, paired lightweight statistical detector.")
    parser.add_argument("--dimensions", type=int, default=4096)
    parser.add_argument("--candidates", default="0.03,0.1,0.3,1.0")
    args = parser.parse_args()

    train, test = _load_rows(args.dimensions)
    if not any(row.label for row in train):
        raise SystemExit("No generated training rows. Run generate_paired_corpus.py first.")
    feature_names = sorted({name for row in train for name in row.numeric})
    train_numeric, train_hashed, labels, groups = _matrices(train, feature_names, args.dimensions)
    candidates = [float(item) for item in args.candidates.split(",")]
    selected_c, trials = _select_c(train, train_numeric, train_hashed, labels, groups, candidates)
    oof_num, oof_seq = _oof_predictions(train, train_numeric, train_hashed, labels, groups, selected_c)
    oof_maps = _aggregate(train, oof_num, oof_seq)
    thresholds = _calibrate(oof_maps)
    num_model, seq_model = _fit_pair(train_numeric, train_hashed, labels, selected_c)

    test_metrics: dict[str, object] | None = None
    if test:
        test_numeric, test_hashed, _, _ = _matrices(test, feature_names, args.dimensions)
        test_maps = _aggregate(
            test,
            num_model.predict_proba(test_numeric)[:, 1],
            seq_model.predict_proba(test_hashed)[:, 1],
        )
        test_metrics = _metrics(test_maps, thresholds)

    metadata = {
        "random_seed": 1337,
        "selected_c": selected_c,
        "cv": "5-fold StratifiedGroupKFold; group is source BeatmapSetID",
        "threshold_calibration": "high thresholds exceed every out-of-fold human map; suspicious is OOF human p99",
        "train_windows": len(train),
        "train_maps": len({x.map_key for x in train}),
        "train_groups": len({x.group for x in train}),
        "train_human_maps": len({x.map_key for x in train if x.label == 0}),
        "train_ai_maps": len({x.map_key for x in train if x.label == 1}),
        "test_windows": len(test),
        "test_human_maps": len({x.map_key for x in test if x.label == 0}),
        "test_ai_maps": len({x.map_key for x in test if x.label == 1}),
        "generator_manifests": [str(x.relative_to(ROOT)) for split in ("train", "test") for x in _generation_manifests(split)],
    }
    model_path = _export_model(num_model, seq_model, feature_names, args.dimensions, thresholds, metadata)
    report = {
        "schema_version": 1,
        "model": str(model_path.relative_to(ROOT)),
        "selection_trials": trials,
        "selected_c": selected_c,
        "thresholds": thresholds,
        "metadata": metadata,
        "oof_train": _metrics(oof_maps, thresholds),
        "frozen_test": test_metrics,
    }
    report_path = ROOT / "artifacts" / "statistical_training_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(model_path)
    print(report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
