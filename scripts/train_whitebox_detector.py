"""Train the CPU-only white-box logistic ranking head.

Inputs are one or more JSONL/JSONL.GZ files produced by
``extract_whitebox_corpus.py``.  The same chart SHA + requested interval is
merged across checkpoint files before splitting.  Cross-validation groups are
the source BeatmapSetID, so an AI continuation and its paired human reference
cannot leak across train/test folds.

This script never imports PyTorch and never loads a Mapperatorinator
checkpoint.  NumPy and scikit-learn are imported only from :func:`main`, which
keeps the deployed detector environment dependency-free.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import gzip
import hashlib
import json
import math
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from osu_ai_detector.whitebox_model import (  # noqa: E402
    BASE_FEATURE_NAMES,
    EXPANDED_FEATURE_NAMES,
    MODEL_SCHEMA_VERSION,
    WhiteboxFeatureWindow,
    candidate_map_key,
    canonical_checkpoint_identity,
    checkpoint_identities_sha256,
    checkpoint_settings_sha256,
    flatten_whitebox_result,
    representation_audit,
)
from osu_ai_detector.generation_provenance import (  # noqa: E402
    GenerationProvenanceError,
    SampleProvenanceVerifier,
    validate_extractor_row_binding,
)


PINNED_POSITIVE_REVISIONS = {
    "checksum_matched_pre_incident_revision",
    "local_revision_pinned_but_upstream_missing",
}


@dataclass
class CandidateMap:
    key: str
    label: int
    label_name: str
    group: str
    chart_sha256: str
    start_ms: int | None
    end_ms: int | None
    windows: dict[tuple[str, int | None, int | None, int], WhiteboxFeatureWindow] = field(default_factory=dict)
    sample_ids: set[str] = field(default_factory=set)
    source_files: set[str] = field(default_factory=set)
    generation_lineages: dict[str, dict[str, Any]] = field(default_factory=dict)
    generation_provenance_roles: set[str] = field(default_factory=set)

    @property
    def ordered_windows(self) -> list[WhiteboxFeatureWindow]:
        return sorted(
            self.windows.values(),
            key=lambda item: (
                item.checkpoint,
                item.start_ms if item.start_ms is not None else -1,
                item.end_ms if item.end_ms is not None else -1,
                item.window_index,
            ),
        )


def _record_verified_generation_lineage(
    candidate: CandidateMap,
    provenance_info: Mapping[str, Any],
    lineage_candidate_keys: dict[str, set[str]],
) -> None:
    """Attach every byte-valid provenance alias without reweighting the map.

    Two deterministic stress variants can occasionally serialize to identical
    chart bytes (for example a reflection of a symmetric pattern).  Candidate
    identity is the chart hash plus interval, so those rows are one training
    example with multiple locked provenance aliases, not a lineage conflict.
    """

    lineage_sha = str(provenance_info["lineage_sha256"])
    lineage = dict(provenance_info["lineage"])
    previous_lineage = candidate.generation_lineages.get(lineage_sha)
    if previous_lineage is not None and previous_lineage != lineage:
        raise ValueError("canonical generation lineage collision")
    candidate.generation_lineages[lineage_sha] = lineage
    candidate.generation_provenance_roles.add(str(provenance_info["role"]))
    lineage_candidate_keys.setdefault(lineage_sha, set()).add(candidate.key)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _open_jsonl(path: Path):
    return gzip.open(path, "rt", encoding="utf-8") if path.suffix.casefold() == ".gz" else path.open(
        "r", encoding="utf-8"
    )


def _read_jsonl(path: Path) -> Iterable[tuple[int, Mapping[str, Any]]]:
    with _open_jsonl(path) as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, Mapping):
                raise ValueError(f"{path}:{line_number}: each JSONL row must be an object")
            yield line_number, row


def _training_label(sample: Mapping[str, Any]) -> tuple[int, str] | None:
    label = str(sample.get("label") or "").strip().casefold()
    if label == "generated":
        return 1, label
    if label == "verified_positive":
        # Public allegations are not accepted without a locally pinned, audited
        # pre-incident revision.  This directly guards against post-report remaps.
        if sample.get("revision_verdict") in PINNED_POSITIVE_REVISIONS:
            return 1, label
        return None
    if label in {"human_paired", "human_development"}:
        return 0, label
    # Independent human_calibration rows are deliberately unsupported here;
    # they may only enter the post-fit calibrator.
    # In particular, set_level_candidate is deliberately not a positive label.
    return None


def _window_key(window: WhiteboxFeatureWindow) -> tuple[str, int | None, int | None, int]:
    fallback_index = window.window_index if window.start_ms is None or window.end_ms is None else -1
    return window.checkpoint, window.start_ms, window.end_ms, fallback_index


def load_corpus(
    paths: Sequence[Path],
    corpus_lock_path: Path | None = None,
    path_prefix_maps: Sequence[tuple[str, str]] = (),
) -> tuple[list[CandidateMap], dict[str, Any]]:
    """Read, revision-filter and cross-checkpoint-deduplicate extractor rows."""

    candidates: dict[str, CandidateMap] = {}
    exclusion_counts: Counter[str] = Counter()
    input_audit = []
    checkpoint_settings: dict[str, set[str]] = {}
    checkpoint_identities: dict[str, set[str]] = {}
    provenance_verifier = (
        SampleProvenanceVerifier(
            project_root=ROOT,
            corpus_lock_path=corpus_lock_path,
            path_prefix_maps=path_prefix_maps,
        )
        if corpus_lock_path is not None
        else None
    )
    lineage_candidate_keys: dict[str, set[str]] = {}
    for path_value in paths:
        path = path_value.resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        rows_seen = 0
        rows_used = 0
        for line_number, row in _read_jsonl(path):
            rows_seen += 1
            sample_value = row.get("sample")
            result_value = row.get("result")
            if not isinstance(sample_value, Mapping) or not isinstance(result_value, Mapping):
                exclusion_counts["malformed_row"] += 1
                continue
            if (
                str(sample_value.get("source_split") or "").strip().casefold() == "final_test"
                or str(sample_value.get("label") or "").strip().casefold() == "human_final_test"
                or sample_value.get("evaluation_only") is True
            ):
                raise ValueError(
                    f"{path}:{line_number}: one-shot final_test extractor rows are evaluation-only "
                    "and may never enter white-box training"
                )
            labelled = _training_label(sample_value)
            if labelled is None:
                label_name = str(sample_value.get("label") or "unknown")
                if label_name.casefold() == "verified_positive":
                    exclusion_counts["verified_positive_without_pinned_revision"] += 1
                else:
                    exclusion_counts[f"unsupported_label:{label_name}"] += 1
                continue
            if result_value.get("status") not in {"ok", "partial"}:
                exclusion_counts[f"whitebox_status:{result_value.get('status')}"] += 1
                continue
            settings_value = result_value.get("settings")
            if (
                not isinstance(settings_value, Mapping)
                or settings_value.get("condition_view") != "symmetric_stripped_v1"
                or result_value.get("schema_version") != "osu-ai-detector.whitebox/v4"
            ):
                raise ValueError(
                    f"{path}:{line_number}: training requires whitebox/v4 with the "
                    "label-symmetric stripped condition view"
                )
            sample_label = str(sample_value.get("label") or "").strip().casefold()
            provenance_info = None
            if sample_label in {"generated", "human_paired"}:
                if provenance_verifier is None:
                    raise ValueError(
                        f"{path}:{line_number}: generated/paired extractor rows require an explicit "
                        "--corpus-lock"
                    )
                try:
                    validate_extractor_row_binding(row, sample_value)
                    provenance_info = provenance_verifier.verify_sample(sample_value)
                except (GenerationProvenanceError, FileNotFoundError, TypeError, ValueError) as exc:
                    raise ValueError(
                        f"{path}:{line_number}: generated provenance audit failed: {exc}"
                    ) from exc
            chart_sha = str(sample_value.get("chart_sha256") or "").strip().casefold()
            set_id = sample_value.get("set_id")
            if not chart_sha or set_id is None:
                exclusion_counts["missing_chart_sha_or_set_id"] += 1
                continue
            start = sample_value.get("start_ms")
            end = sample_value.get("end_ms")
            try:
                start_ms = int(start) if start is not None else None
                end_ms = int(end) if end is not None else None
                key = candidate_map_key(chart_sha, start_ms, end_ms)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: invalid chart interval: {exc}") from exc
            label, label_name = labelled
            group = str(set_id)
            candidate = candidates.get(key)
            if candidate is None:
                candidate = CandidateMap(
                    key=key,
                    label=label,
                    label_name=label_name,
                    group=group,
                    chart_sha256=chart_sha,
                    start_ms=start_ms,
                    end_ms=end_ms,
                )
                candidates[key] = candidate
            elif candidate.label != label or candidate.group != group:
                raise ValueError(
                    f"{path}:{line_number}: candidate {key} has conflicting labels or source BeatmapSetIDs"
                )

            flattened = flatten_whitebox_result(result_value)
            if not flattened:
                exclusion_counts["no_successful_windows"] += 1
                continue
            candidate.sample_ids.add(str(sample_value.get("sample_id") or f"{path.name}:{line_number}"))
            candidate.source_files.add(str(path))
            if provenance_info is not None:
                try:
                    _record_verified_generation_lineage(
                        candidate, provenance_info, lineage_candidate_keys
                    )
                except ValueError as exc:
                    raise ValueError(f"{path}:{line_number}: {exc}") from exc
            checkpoint_entries_value = result_value.get("checkpoints")
            checkpoint_entries = (
                checkpoint_entries_value
                if isinstance(checkpoint_entries_value, Sequence)
                and not isinstance(checkpoint_entries_value, (str, bytes))
                else []
            )
            row_identities: dict[str, dict[str, Any]] = {}
            for checkpoint_entry in checkpoint_entries:
                if not isinstance(checkpoint_entry, Mapping) or checkpoint_entry.get("status") != "ok":
                    continue
                condition_audit = checkpoint_entry.get("condition_view")
                if (
                    not isinstance(condition_audit, Mapping)
                    or condition_audit.get("name") != "symmetric_stripped_v1"
                    or condition_audit.get("label_symmetric") is not True
                    or condition_audit.get("deployment_allowed") is not True
                ):
                    raise ValueError(
                        f"{path}:{line_number}: successful checkpoint lacks the symmetric condition audit"
                    )
                checkpoint_name = str(
                    checkpoint_entry.get("checkpoint") or checkpoint_entry.get("config_name") or ""
                ).strip().casefold()
                if not checkpoint_name or checkpoint_name in row_identities:
                    raise ValueError(f"{path}:{line_number}: duplicate/missing successful checkpoint identity")
                identity = canonical_checkpoint_identity(
                    checkpoint_entry.get("checkpoint_identity"), checkpoint_name
                )
                row_identities[checkpoint_name] = identity
                checkpoint_identities.setdefault(checkpoint_name, set()).add(
                    json.dumps(identity, sort_keys=True, separators=(",", ":"))
                )
            for window in flattened:
                if window.checkpoint not in row_identities:
                    raise ValueError(
                        f"{path}:{line_number}: successful window lacks immutable checkpoint identity: "
                        f"{window.checkpoint}"
                    )
                window_identity = _window_key(window)
                previous = candidate.windows.get(window_identity)
                if previous is None or window.token_count > previous.token_count:
                    candidate.windows[window_identity] = window
                settings = result_value.get("settings")
                if isinstance(settings, Mapping):
                    signature = json.dumps(
                        {
                            "temperature": settings.get("temperature"),
                            "top_p": settings.get("top_p"),
                            "condition_view": settings.get("condition_view"),
                            "schema_version": result_value.get("schema_version"),
                        },
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                    checkpoint_settings.setdefault(window.checkpoint, set()).add(signature)
            rows_used += 1
        input_audit.append(
            {
                "path": str(path),
                "sha256": _sha256(path),
                "rows_seen": rows_seen,
                "rows_used": rows_used,
            }
        )

    inconsistent = {name: sorted(values) for name, values in checkpoint_settings.items() if len(values) > 1}
    if inconsistent:
        raise ValueError(
            "A checkpoint was extracted with inconsistent temperature/top_p/schema settings: "
            + json.dumps(inconsistent, ensure_ascii=False)
        )
    inconsistent_identities = {
        name: sorted(values) for name, values in checkpoint_identities.items() if len(values) > 1
    }
    if inconsistent_identities:
        raise ValueError(
            "A checkpoint name resolved to inconsistent model/tokenizer identities: "
            + json.dumps(inconsistent_identities, ensure_ascii=False)
        )
    usable = sorted((item for item in candidates.values() if item.windows), key=lambda item: item.key)
    removed_empty = len(candidates) - len(usable)
    if removed_empty:
        exclusion_counts["candidate_without_windows"] += removed_empty
    for candidate in usable:
        if candidate.label_name == "generated" and not candidate.generation_lineages:
            raise ValueError(
                f"generated candidate {candidate.key} must have at least one canonical generation lineage"
            )
    checkpoint_window_counts: Counter[str] = Counter()
    checkpoint_map_counts: Counter[str] = Counter()
    for candidate in usable:
        present = set()
        for window in candidate.windows.values():
            checkpoint_window_counts[window.checkpoint] += 1
            present.add(window.checkpoint)
        checkpoint_map_counts.update(present)
    normalized_settings = {
        name: json.loads(next(iter(signatures))) for name, signatures in sorted(checkpoint_settings.items())
    }
    normalized_identities = {
        name: json.loads(next(iter(signatures))) for name, signatures in sorted(checkpoint_identities.items())
    }
    audit = {
        "inputs": input_audit,
        "exclusion_counts": dict(sorted(exclusion_counts.items())),
        "revision_policy": {
            "generated": "local generation manifest output",
            "verified_positive": "accepted only with an audited, revision-pinned pre-incident checksum",
            "accepted_positive_revision_verdicts": sorted(PINNED_POSITIVE_REVISIONS),
            "human_development": "preregistered unique-BeatmapSetID training-negative split",
            "human_calibration": "always excluded from model fitting; reserved for post-fit calibration",
            "set_level_candidate": "always excluded",
        },
        "deduplication_key": "lowercase chart_sha256 + requested [start_ms,end_ms), independent of checkpoint",
        "checkpoint_settings": normalized_settings,
        "checkpoint_settings_sha256": checkpoint_settings_sha256(normalized_settings),
        "checkpoint_identities": normalized_identities,
        "checkpoint_identities_sha256": checkpoint_identities_sha256(normalized_identities),
        "checkpoint_window_counts": dict(sorted(checkpoint_window_counts.items())),
        "checkpoint_map_counts": dict(sorted(checkpoint_map_counts.items())),
        "generation_corpus_lock": (
            provenance_verifier.lock_audit if provenance_verifier is not None else None
        ),
        "generation_lineage_ledger": {
            digest: provenance_verifier.lock["lineages"][digest]
            for digest in sorted(lineage_candidate_keys)
        }
        if provenance_verifier is not None
        else {},
        "generation_lineage_candidate_keys": {
            digest: sorted(keys) for digest, keys in sorted(lineage_candidate_keys.items())
        },
    }
    return usable, audit


def exclude_preregistered_heldout(
    candidates: Sequence[CandidateMap], split_manifest_path: Path | None
) -> tuple[list[CandidateMap], dict[str, Any]]:
    """Remove every candidate whose source BeatmapSetID is preregistered heldout.

    The check runs on the already cross-checkpoint-deduplicated candidate maps
    and before any preprocessing, CV, feature selection or estimator fitting.
    A supplied but malformed manifest fails closed; a valid manifest excludes
    both generated variants and paired human charts because they share the
    same source-song group.
    """

    if split_manifest_path is None:
        return list(candidates), {
            "enabled": False,
            "split_manifest_path": None,
            "split_manifest_sha256": None,
            "heldout_set_ids": [],
            "candidate_maps_before": len(candidates),
            "candidate_maps_after": len(candidates),
            "excluded_candidate_maps": 0,
            "excluded_windows": 0,
            "excluded_source_groups": 0,
            "excluded_label_counts": {},
            "policy": "No heldout split manifest was requested.",
        }

    path = split_manifest_path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"heldout split manifest does not exist: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid heldout split manifest JSON: {path}: {exc}") from exc
    if not isinstance(value, Mapping):
        raise ValueError("heldout split manifest must be a JSON object")
    if int(value.get("schema_version", 0)) != 1:
        raise ValueError("unsupported heldout split manifest schema")
    heldout_value = value.get("heldout_generated_test_set_ids", value.get("heldout_set_ids"))
    if not isinstance(heldout_value, Sequence) or isinstance(heldout_value, (str, bytes)) or not heldout_value:
        raise ValueError(
            "heldout split manifest must contain a non-empty heldout_generated_test_set_ids list"
        )
    try:
        heldout_ids = [int(item) for item in heldout_value]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("heldout set IDs must be integers") from exc
    if any(set_id < 0 for set_id in heldout_ids) or len(set(heldout_ids)) != len(heldout_ids):
        raise ValueError("heldout set IDs must be unique non-negative integers")
    heldout = set(heldout_ids)
    development_value = value.get("development_set_ids", [])
    if development_value:
        if not isinstance(development_value, Sequence) or isinstance(development_value, (str, bytes)):
            raise ValueError("development_set_ids must be a list when present")
        try:
            development = {int(item) for item in development_value}
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("development set IDs must be integers") from exc
        overlap = sorted(development & heldout)
        if overlap:
            raise ValueError(f"development and heldout source sets overlap: {overlap}")

    kept: list[CandidateMap] = []
    excluded: list[CandidateMap] = []
    for candidate in candidates:
        try:
            group_id = int(candidate.group)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"candidate {candidate.key} has non-integer source BeatmapSetID group {candidate.group!r}"
            ) from exc
        (excluded if group_id in heldout else kept).append(candidate)
    excluded_labels = Counter(candidate.label_name for candidate in excluded)
    excluded_groups = sorted({int(candidate.group) for candidate in excluded})
    audit = {
        "enabled": True,
        "split_manifest_path": str(path),
        "split_manifest_sha256": _sha256(path),
        "split_manifest_id": value.get("split_id") or value.get("registry_id"),
        "created_before_any_v3_detector_score_review": value.get(
            "created_before_any_v3_detector_score_review"
        ),
        "independence_unit": value.get("independence_unit", "BeatmapSetID/source song"),
        "heldout_set_ids": sorted(heldout),
        "candidate_maps_before": len(candidates),
        "candidate_maps_after": len(kept),
        "excluded_candidate_maps": len(excluded),
        "excluded_windows": sum(len(candidate.windows) for candidate in excluded),
        "excluded_source_groups": len(excluded_groups),
        "excluded_source_group_ids_present": excluded_groups,
        "excluded_label_counts": dict(sorted(excluded_labels.items())),
        "excluded_candidate_keys": sorted(candidate.key for candidate in excluded),
        "policy": (
            "All candidates in a heldout source BeatmapSetID group are removed before preprocessing, CV, "
            "hyperparameter selection and fitting; generated variants and paired humans inherit the same split."
        ),
    }
    return kept, audit


def _parse_c_grid(value: str) -> list[float]:
    result = []
    for item in value.split(","):
        try:
            number = float(item.strip())
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"invalid C value: {item!r}") from exc
        if not math.isfinite(number) or number <= 0:
            raise argparse.ArgumentTypeError("all C values must be finite and positive")
        result.append(number)
    if not result:
        raise argparse.ArgumentTypeError("C grid cannot be empty")
    return sorted(set(result))


def _row_data(np: Any, candidates: Sequence[CandidateMap], map_indices: Sequence[int]):
    rows = []
    labels = []
    row_maps = []
    raw_weights = []
    class_groups: dict[int, set[str]] = {0: set(), 1: set()}
    class_group_map_counts: Counter[tuple[int, str]] = Counter()
    for index in map_indices:
        candidate = candidates[index]
        class_groups[candidate.label].add(candidate.group)
        class_group_map_counts[(candidate.label, candidate.group)] += 1
    if any(not values for values in class_groups.values()):
        raise ValueError("each training split must contain both human and generated maps")
    for index in map_indices:
        candidate = candidates[index]
        windows = candidate.ordered_windows
        # Every class receives half the mass.  Inside a class, source songs are
        # equal; maps/variants inside a song are equal; and a map's checkpoints
        # and windows split that map's mass.  This prevents a song with more AI
        # seeds, difficulties or extracted windows from dominating training.
        per_window = 0.5 / (
            len(class_groups[candidate.label])
            * class_group_map_counts[(candidate.label, candidate.group)]
            * len(windows)
        )
        for window in windows:
            rows.append(window.values)
            labels.append(candidate.label)
            row_maps.append(index)
            raw_weights.append(per_window)
    matrix = np.asarray(rows, dtype=np.float64)
    weights = np.asarray(raw_weights, dtype=np.float64)
    # Preserve class/map balance while keeping mean weight 1, so C has the
    # familiar scikit-learn regularization scale.
    weights *= len(weights) / float(weights.sum())
    return matrix, np.asarray(labels, dtype=np.int64), np.asarray(row_maps, dtype=np.int64), weights


def _weighted_median(np: Any, values: Any, weights: Any) -> float:
    finite = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(finite):
        return 0.0
    ordered = np.argsort(values[finite], kind="mergesort")
    sorted_values = values[finite][ordered]
    sorted_weights = weights[finite][ordered]
    cutoff = 0.5 * float(sorted_weights.sum())
    index = int(np.searchsorted(np.cumsum(sorted_weights), cutoff, side="left"))
    return float(sorted_values[min(index, len(sorted_values) - 1)])


def _fit_preprocessor(np: Any, matrix: Any, weights: Any):
    medians = np.empty(matrix.shape[1], dtype=np.float64)
    for column in range(matrix.shape[1]):
        medians[column] = _weighted_median(np, matrix[:, column], weights)
    missing = ~np.isfinite(matrix)
    imputed = np.where(missing, medians, matrix)
    expanded = np.concatenate((imputed, missing.astype(np.float64)), axis=1)
    center = np.average(expanded, axis=0, weights=weights)
    variance = np.average((expanded - center) ** 2, axis=0, weights=weights)
    scale = np.sqrt(np.maximum(variance, 0.0))
    scale[scale < 1e-12] = 1.0
    return medians, center, scale, (expanded - center) / scale


def _transform(np: Any, matrix: Any, medians: Any, center: Any, scale: Any):
    missing = ~np.isfinite(matrix)
    imputed = np.where(missing, medians, matrix)
    expanded = np.concatenate((imputed, missing.astype(np.float64)), axis=1)
    return (expanded - center) / scale


def _aggregate_rows(
    candidates: Sequence[CandidateMap], row_maps: Any, row_scores: Any, map_indices: Sequence[int], top_k: int
) -> dict[int, float]:
    scores: dict[int, list[float]] = {int(index): [] for index in map_indices}
    for map_index, score in zip(row_maps.tolist(), row_scores.tolist(), strict=True):
        scores[int(map_index)].append(float(score))
    result = {}
    for index in map_indices:
        ordered = sorted(scores[int(index)], reverse=True)
        selected = ordered[: min(top_k, len(ordered))]
        if not selected:
            raise ValueError(f"candidate {candidates[index].key} has no scored windows")
        result[int(index)] = math.fsum(selected) / len(selected)
    return result


def _map_evaluation_weights(
    np: Any, candidates: Sequence[CandidateMap], map_indices: Sequence[int]
):
    """Return class/source-song/map-balanced weights for map-level metrics."""

    class_groups: dict[int, set[str]] = {0: set(), 1: set()}
    class_group_map_counts: Counter[tuple[int, str]] = Counter()
    for index in map_indices:
        candidate = candidates[index]
        class_groups[candidate.label].add(candidate.group)
        class_group_map_counts[(candidate.label, candidate.group)] += 1
    if any(not values for values in class_groups.values()):
        raise ValueError("map-level evaluation requires both classes")
    weights = []
    for index in map_indices:
        candidate = candidates[index]
        weights.append(
            0.5
            / len(class_groups[candidate.label])
            / class_group_map_counts[(candidate.label, candidate.group)]
        )
    result = np.asarray(weights, dtype=np.float64)
    result *= len(result) / float(result.sum())
    return result


def _classification_metrics(
    np: Any,
    roc_auc_score: Any,
    roc_curve: Any,
    candidates: Sequence[CandidateMap],
    labels: Any,
    scores: Any,
    max_fpr: float,
):
    if len(set(int(value) for value in labels.tolist())) != 2:
        raise ValueError("OOF evaluation requires both classes")
    map_weights = _map_evaluation_weights(np, candidates, list(range(len(candidates))))
    fpr, tpr, _ = roc_curve(labels, scores, sample_weight=map_weights)

    def tpr_at(limit: float) -> float:
        allowed = tpr[fpr <= limit]
        return float(allowed.max()) if allowed.size else 0.0

    return {
        "roc_auc": float(roc_auc_score(labels, scores, sample_weight=map_weights)),
        "standardized_partial_roc_auc": float(
            roc_auc_score(labels, scores, max_fpr=max_fpr, sample_weight=map_weights)
        ),
        "partial_auc_max_fpr": max_fpr,
        "tpr_at_fpr_0_001": tpr_at(0.001),
        "tpr_at_fpr_0_01": tpr_at(0.01),
        "evaluation_weighting": (
            "equal class mass; equal source BeatmapSetID mass inside each class; "
            "equal map/variant mass inside each class/source group"
        ),
        "human_maps": int((labels == 0).sum()),
        "positive_maps": int((labels == 1).sum()),
        "human_source_groups": len({candidate.group for candidate in candidates if candidate.label == 0}),
        "positive_source_groups": len({candidate.group for candidate in candidates if candidate.label == 1}),
        "human_empirical_fpr_resolution": 1.0 / int((labels == 0).sum()),
    }


def _make_splits(
    np: Any,
    candidates: Sequence[CandidateMap],
    cv_mode: str,
    folds: int,
    seed: int,
    LeaveOneGroupOut: Any,
    StratifiedGroupKFold: Any,
):
    labels = np.asarray([candidate.label for candidate in candidates], dtype=np.int64)
    groups = np.asarray([candidate.group for candidate in candidates], dtype=object)
    unique_groups = sorted(set(groups.tolist()))
    selected_mode = "logo" if cv_mode == "auto" and len(unique_groups) <= 30 else cv_mode
    if selected_mode == "auto":
        selected_mode = "sgkf"
    if selected_mode == "logo":
        splitter = LeaveOneGroupOut()
        splits = list(splitter.split(np.zeros(len(candidates)), labels, groups))
    else:
        split_count = min(folds, len(unique_groups))
        if split_count < 2:
            raise ValueError("StratifiedGroupKFold needs at least two source BeatmapSetID groups")
        splitter = StratifiedGroupKFold(n_splits=split_count, shuffle=True, random_state=seed)
        splits = list(splitter.split(np.zeros(len(candidates)), labels, groups))
    if len(splits) < 2:
        raise ValueError("group cross-validation needs at least two folds")
    for fold_index, (train, test) in enumerate(splits):
        if len(set(labels[train].tolist())) != 2:
            raise ValueError(f"fold {fold_index} training partition does not contain both classes")
        if set(groups[train].tolist()) & set(groups[test].tolist()):
            raise AssertionError("source BeatmapSetID leaked across a CV fold")
    return selected_mode, labels, groups, splits


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train a map/group-balanced CPU logistic head from white-box JSONL(.gz) corpora."
    )
    parser.add_argument("--input", type=Path, action="append", required=True, help="Repeat for each checkpoint corpus.")
    parser.add_argument(
        "--corpus-lock",
        type=Path,
        required=True,
        help=(
            "Pre-created generation corpus lock. Production fitting revalidates every generated/paired "
            "row against this immutable manifest and lineage allowlist."
        ),
    )
    parser.add_argument(
        "--path-prefix-map",
        action="append",
        default=[],
        metavar="LOCAL=REMOTE",
        help="Rebase paths embedded in frozen manifests while preserving project:// lineage identities.",
    )
    parser.add_argument(
        "--exclude-heldout-split-manifest",
        type=Path,
        help=(
            "Preregistered split JSON; every candidate whose source BeatmapSetID is listed in "
            "heldout_generated_test_set_ids is excluded before any training operation."
        ),
    )
    parser.add_argument("--output", type=Path, required=True, help="Pure JSON runtime artifact.")
    parser.add_argument("--report", type=Path, help="Optional standalone copy of the OOF development report.")
    parser.add_argument("--cv", choices=("auto", "logo", "sgkf"), default="auto")
    parser.add_argument("--folds", type=int, default=5, help="Maximum SGKF folds; ignored by LOGO.")
    parser.add_argument("--top-k", type=int, default=2, help="Mean of the top K checkpoint/window scores per map.")
    parser.add_argument("--max-fpr", type=float, default=0.01, help="FPR range used to select C by partial ROC AUC.")
    parser.add_argument("--c-grid", type=_parse_c_grid, default=_parse_c_grid("0.01,0.03,0.1,0.3,1,3,10"))
    parser.add_argument(
        "--cv-workers",
        type=int,
        default=1,
        help=(
            "Global number of concurrent single-threaded liblinear fits. Threads share parsed "
            "corpus and prepared fold matrices instead of copying them per process."
        ),
    )
    parser.add_argument(
        "--fold-workers",
        type=int,
        default=1,
        help=(
            "Maximum prepared CV folds resident at once. Values above 1 allow fits from "
            "different folds to share the global worker pool at the cost of additional RAM."
        ),
    )
    parser.add_argument("--seed", type=int, default=20260713)
    parser.add_argument(
        "--allow-public-positive-development",
        action="store_true",
        help=(
            "Explicit research-only override. Production fitting leaves every public incident out and "
            "uses it only as a visible external case study."
        ),
    )
    args = parser.parse_args(argv)
    path_prefix_maps: list[tuple[str, str]] = []
    for value in args.path_prefix_map:
        if "=" not in value:
            parser.error(f"--path-prefix-map requires LOCAL=REMOTE, got {value!r}")
        source, destination = value.split("=", 1)
        source = source.strip().replace("\\", "/").rstrip("/")
        destination = destination.strip().replace("\\", "/").rstrip("/")
        if not source or not destination:
            parser.error(f"invalid --path-prefix-map: {value!r}")
        path_prefix_maps.append((source, destination))
    if len({source.casefold() for source, _ in path_prefix_maps}) != len(path_prefix_maps):
        parser.error("--path-prefix-map source prefixes must be unique")
    path_prefix_maps.sort(key=lambda item: len(item[0]), reverse=True)
    if args.folds < 2:
        parser.error("--folds must be at least 2")
    if args.top_k <= 0:
        parser.error("--top-k must be positive")
    if not 0 < args.max_fpr <= 1:
        parser.error("--max-fpr must be in (0, 1]")
    if args.cv_workers <= 0:
        parser.error("--cv-workers must be positive")
    if args.fold_workers <= 0:
        parser.error("--fold-workers must be positive")

    try:
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score, roc_curve
        from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
    except ImportError as exc:
        parser.error(
            "training needs NumPy and scikit-learn. Use the project's generation Conda environment "
            "(`conda activate osu-ai-generation`); the deployed detector environment intentionally omits them. "
            f"Original import error: {exc}"
        )

    candidates, corpus_audit = load_corpus(
        args.input,
        args.corpus_lock,
        path_prefix_maps,
    )
    candidates, heldout_exclusion = exclude_preregistered_heldout(
        candidates, args.exclude_heldout_split_manifest
    )
    corpus_audit["heldout_split_exclusion"] = heldout_exclusion
    public_candidates = [candidate for candidate in candidates if candidate.label_name == "verified_positive"]
    if public_candidates and not args.allow_public_positive_development:
        raise SystemExit(
            "Public incident positives are forbidden in production white-box fitting; "
            "remove the incident corpus (or use the explicit research-only override)."
        )
    corpus_audit["public_positive_policy"] = {
        "production_default": "forbidden; external descriptive evaluation only",
        "override_enabled": bool(args.allow_public_positive_development),
        "observed_revision_pinned_public_candidates": len(public_candidates),
    }
    if len(candidates) < 4:
        raise SystemExit("Need at least four usable, deduplicated candidate maps.")
    label_counts = Counter(candidate.label for candidate in candidates)
    groups = {candidate.group for candidate in candidates}
    if set(label_counts) != {0, 1}:
        raise SystemExit(
            "Need both human_paired/human_development and generated/revision-pinned positive maps."
        )
    if len(groups) < 2:
        raise SystemExit("Need at least two distinct source BeatmapSetIDs for group cross-validation.")

    cv_mode, labels, group_values, splits = _make_splits(
        np,
        candidates,
        args.cv,
        args.folds,
        args.seed,
        LeaveOneGroupOut,
        StratifiedGroupKFold,
    )
    c_values = [float(value) for value in args.c_grid]
    oof_by_c: dict[float, Any] = {
        c_value: np.full(len(candidates), np.nan, dtype=np.float64)
        for c_value in c_values
    }
    folds_by_c: dict[float, list[dict[str, Any]]] = {c_value: [] for c_value in c_values}
    fold_batch_size = min(args.fold_workers, len(splits), args.cv_workers)
    cv_workers = min(args.cv_workers, fold_batch_size * len(c_values))
    print(
        f"Evaluating {len(c_values)} C values across {len(splits)} folds with "
        f"{cv_workers} global fit worker(s), {fold_batch_size} resident fold(s); "
        "fold preprocessing is shared",
        file=sys.stderr,
        flush=True,
    )

    executor = (
        concurrent.futures.ThreadPoolExecutor(
            max_workers=cv_workers,
            thread_name_prefix="whitebox-cv",
        )
        if cv_workers > 1
        else None
    )
    try:
        # The train/test rows and weighted preprocessor depend on the fold, not
        # on C. Prepare a bounded batch of folds, then submit every fold/C pair
        # to one global pool. This keeps CPUs busy when high-C fits outlive the
        # small-C fits, while the fold batch explicitly bounds matrix memory.
        for batch_start in range(0, len(splits), fold_batch_size):
            fold_payloads = []
            for fold_index in range(
                batch_start,
                min(batch_start + fold_batch_size, len(splits)),
            ):
                train_indices, test_indices = splits[fold_index]
                preprocessing_started = time.monotonic()
                train_index_list = train_indices.tolist()
                test_index_list = test_indices.tolist()
                train_x, train_y, _, train_weights = _row_data(
                    np, candidates, train_index_list
                )
                medians, center, scale, transformed_train = _fit_preprocessor(
                    np, train_x, train_weights
                )
                test_x, _, test_row_maps, _ = _row_data_for_evaluation(
                    np, candidates, test_index_list
                )
                transformed_test = _transform(np, test_x, medians, center, scale)
                preprocessing_seconds = time.monotonic() - preprocessing_started
                fold_payloads.append(
                    {
                        "fold_index": fold_index,
                        "train_indices": train_indices,
                        "test_indices": test_indices,
                        "test_index_list": test_index_list,
                        "train_y": train_y,
                        "train_weights": train_weights,
                        "test_row_maps": test_row_maps,
                        "transformed_train": transformed_train,
                        "transformed_test": transformed_test,
                        "preprocessing_seconds": preprocessing_seconds,
                    }
                )
                print(
                    f"CV fold={fold_index + 1}/{len(splits)} prepared "
                    f"in {preprocessing_seconds:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )
                del train_x, test_x, medians, center, scale

            def evaluate_fold_c(payload: Mapping[str, Any], c_value: float):
                fit_started = time.monotonic()
                estimator = LogisticRegression(
                    C=c_value,
                    penalty="l2",
                    solver="liblinear",
                    max_iter=5000,
                    random_state=args.seed,
                )
                estimator.fit(
                    payload["transformed_train"],
                    payload["train_y"],
                    sample_weight=payload["train_weights"],
                )
                row_scores = estimator.predict_proba(payload["transformed_test"])[:, 1]
                map_scores = _aggregate_rows(
                    candidates,
                    payload["test_row_maps"],
                    row_scores,
                    payload["test_index_list"],
                    args.top_k,
                )
                return (
                    int(payload["fold_index"]),
                    c_value,
                    map_scores,
                    int(len(row_scores)),
                    time.monotonic() - fit_started,
                    int(estimator.n_iter_[0]),
                    float(payload["preprocessing_seconds"]),
                )

            if executor is None:
                fold_results = (
                    evaluate_fold_c(payload, c_value)
                    for payload in fold_payloads
                    for c_value in c_values
                )
            else:
                futures = [
                    executor.submit(evaluate_fold_c, payload, c_value)
                    for payload in fold_payloads
                    for c_value in c_values
                ]
                fold_results = (
                    future.result()
                    for future in concurrent.futures.as_completed(futures)
                )
            for (
                fold_index,
                c_value,
                map_scores,
                test_windows,
                fit_seconds,
                iterations,
                preprocessing_seconds,
            ) in fold_results:
                train_indices, test_indices = splits[fold_index]
                oof = oof_by_c[c_value]
                for map_index, score in map_scores.items():
                    if math.isfinite(float(oof[map_index])):
                        raise AssertionError(
                            "a candidate map appeared in more than one OOF test fold"
                        )
                    oof[map_index] = score
                folds_by_c[c_value].append(
                    {
                        "fold": fold_index,
                        "train_maps": len(train_indices),
                        "test_maps": len(test_indices),
                        "train_groups": sorted(set(group_values[train_indices].tolist())),
                        "test_groups": sorted(set(group_values[test_indices].tolist())),
                        "train_windows": int(len(train_y)),
                        "test_windows": test_windows,
                    }
                )
                print(
                    f"CV C={c_value:g} fold={fold_index + 1}/{len(splits)} complete "
                    f"preprocess={preprocessing_seconds:.1f}s fit={fit_seconds:.1f}s "
                    f"iterations={iterations}",
                    file=sys.stderr,
                    flush=True,
                )
            if executor is not None:
                del futures
            del fold_payloads
            gc.collect()
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)

    candidate_reports = []
    for c_value in c_values:
        oof = oof_by_c[c_value]
        if not np.all(np.isfinite(oof)):
            raise AssertionError("not every candidate received an OOF score")
        metrics = _classification_metrics(
            np, roc_auc_score, roc_curve, candidates, labels, oof, args.max_fpr
        )
        ordered_fold_reports = sorted(folds_by_c[c_value], key=lambda item: item["fold"])
        candidate_reports.append({"C": c_value, "metrics": metrics, "folds": ordered_fold_reports})

    selected_report = max(
        candidate_reports,
        key=lambda item: (
            item["metrics"]["standardized_partial_roc_auc"],
            item["metrics"]["roc_auc"],
            -item["C"],
        ),
    )
    selected_c = float(selected_report["C"])
    selected_oof = oof_by_c[selected_c]

    all_indices = list(range(len(candidates)))
    final_x, final_y, _, final_weights = _row_data(np, candidates, all_indices)
    medians, center, scale, transformed_final = _fit_preprocessor(np, final_x, final_weights)
    final_estimator = LogisticRegression(
        C=selected_c,
        penalty="l2",
        solver="liblinear",
        max_iter=5000,
        random_state=args.seed,
    )
    final_estimator.fit(transformed_final, final_y, sample_weight=final_weights)

    oof_predictions = []
    for index, candidate in enumerate(candidates):
        lineage_digests = sorted(candidate.generation_lineages)
        canonical_lineage = lineage_digests[0] if candidate.label_name == "generated" else None
        oof_predictions.append(
            {
                "candidate_key": candidate.key,
                "chart_sha256": candidate.chart_sha256,
                "interval_ms": [candidate.start_ms, candidate.end_ms],
                "source_beatmapset_id": candidate.group,
                "label": candidate.label,
                "label_name": candidate.label_name,
                "ranking_score": float(selected_oof[index]),
                "window_count": len(candidate.windows),
                "checkpoints": sorted({window.checkpoint for window in candidate.windows.values()}),
                "sample_ids": sorted(candidate.sample_ids),
                "source_files": sorted(candidate.source_files),
                "generation_lineage_sha256": (
                    canonical_lineage
                ),
                "generation_lineage_sha256s": lineage_digests,
                "generation_provenance": (
                    candidate.generation_lineages[canonical_lineage]
                    if canonical_lineage is not None
                    else None
                ),
                "generation_provenance_roles": sorted(candidate.generation_provenance_roles),
            }
        )
    oof_report = {
        "status": "development_oof_only_not_calibration",
        "selection_metric": "standardized partial ROC AUC at configured max_fpr, then full ROC AUC, then smaller C",
        "cv": {
            "requested": args.cv,
            "used": cv_mode,
            "fold_count": len(splits),
            "group": "source BeatmapSetID",
            "seed": args.seed,
        },
        "candidate_C_reports": candidate_reports,
        "selected_C": selected_c,
        "selected_metrics": selected_report["metrics"],
        "map_predictions": oof_predictions,
        "warning": (
            "These predictions selected a hyperparameter on the same development corpus. They must not be used "
            "as human-null calibration scores or quoted as a final unbiased performance estimate."
        ),
    }

    fingerprint_parts = [item["sha256"] for item in corpus_audit["inputs"]]
    generation_lock_audit = corpus_audit.get("generation_corpus_lock") or {}
    if generation_lock_audit.get("sha256"):
        fingerprint_parts.append(str(generation_lock_audit["sha256"]))
    if heldout_exclusion["split_manifest_sha256"]:
        fingerprint_parts.append(str(heldout_exclusion["split_manifest_sha256"]))
    input_fingerprint = hashlib.sha256("\n".join(fingerprint_parts).encode("ascii")).hexdigest()
    label_name_counts = Counter(candidate.label_name for candidate in candidates)
    artifact = {
        "schema_version": MODEL_SCHEMA_VERSION,
        "model_id": f"mapperatorinator-whitebox-logistic-v1-{input_fingerprint[:12]}",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime": "pure Python standard library; no checkpoint, PyTorch, NumPy, or scikit-learn required",
        "score_semantics": (
            "Regularized logistic ranking score for Mapperatorinator-like white-box statistics; not an "
            "AI-authorship probability."
        ),
        "condition_view": {
            "name": "symmetric_stripped_v1",
            "label_symmetric": True,
            "native_metadata_training_forbidden": True,
        },
        "representation_audit": representation_audit(),
        "feature_names": list(BASE_FEATURE_NAMES),
        "expanded_feature_names": list(EXPANDED_FEATURE_NAMES),
        "imputation": {"strategy": "median", "values": medians.astype(float).tolist()},
        "scaler": {
            "method": "class/source-song/map/window-balanced weighted imputation and standardization",
            "center": center.astype(float).tolist(),
            "scale": scale.astype(float).tolist(),
        },
        "weights": final_estimator.coef_[0].astype(float).tolist(),
        "intercept": float(final_estimator.intercept_[0]),
        "aggregation": {
            "method": "mean_top_k_windows",
            "top_k": args.top_k,
            "scope": "all successful checkpoint/window observations; matching windows from distinct checkpoints remain separate",
        },
        "training": {
            "algorithm": "L2-regularized logistic regression (scikit-learn liblinear, CPU)",
            "selected_C": selected_c,
            "input_fingerprint_sha256": input_fingerprint,
            "candidate_maps": len(candidates),
            "source_beatmapset_groups": len(groups),
            "windows": int(sum(len(candidate.windows) for candidate in candidates)),
            "map_label_counts": {"human": label_counts[0], "positive": label_counts[1]},
            "source_label_counts": dict(sorted(label_name_counts.items())),
            "window_weighting": (
                "Each class has equal total weight; each source BeatmapSetID within a class has equal weight; each "
                "candidate map/variant inside that class/source group has equal weight; its weight is divided "
                "equally over all checkpoint/windows. Weights are then rescaled to mean 1."
            ),
            "corpus_audit": corpus_audit,
            "heldout_split_exclusion": heldout_exclusion,
        },
        "oof_report": oof_report,
        "calibration": {
            "status": "empty",
            "human_scores": [],
            "thresholds": {},
            "reason": (
                "No independent, revision-pinned human calibration set was supplied. Pilot/development OOF scores "
                "are intentionally not reused as calibration."
            ),
            "future_format": (
                "Populate human_scores with independent held-out human aggregate scores; runtime reports an "
                "upper-tail split-conformal p-value. Optional thresholds map names to score cutoffs."
            ),
        },
        "limitations": [
            "The ranking head can only detect similarity to the evaluated Mapperatorinator checkpoint families and settings.",
            "Map/group OOF estimates are development estimates because they were also used to select C.",
            "Low-FPR claims require substantially more independent human maps than 1 / target FPR.",
            "Public positives are accepted only when the audited local checksum pins the relevant pre-incident revision.",
            "Calibration and operating thresholds remain unavailable until an independent revision-pinned human null set is scored.",
        ],
    }

    encoded = json.dumps(artifact, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(encoded, encoding="utf-8")
    if args.report:
        report_path = args.report.resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(oof_report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    print(
        json.dumps(
            {
                "output": str(output),
                "model_id": artifact["model_id"],
                "maps": len(candidates),
                "groups": len(groups),
                "windows": artifact["training"]["windows"],
                "cv": cv_mode,
                "selected_C": selected_c,
                "oof_metrics": selected_report["metrics"],
                "calibration": "empty",
                "heldout_excluded_candidate_maps": heldout_exclusion["excluded_candidate_maps"],
                "heldout_split_manifest_sha256": heldout_exclusion["split_manifest_sha256"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _row_data_for_evaluation(np: Any, candidates: Sequence[CandidateMap], map_indices: Sequence[int]):
    """Build held-out rows without requiring both labels or assigning train weights."""

    rows = []
    labels = []
    row_maps = []
    for index in map_indices:
        candidate = candidates[index]
        for window in candidate.ordered_windows:
            rows.append(window.values)
            labels.append(candidate.label)
            row_maps.append(index)
    return (
        np.asarray(rows, dtype=np.float64),
        np.asarray(labels, dtype=np.int64),
        np.asarray(row_maps, dtype=np.int64),
        np.ones(len(rows), dtype=np.float64),
    )


if __name__ == "__main__":
    raise SystemExit(main())
