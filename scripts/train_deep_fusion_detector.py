from __future__ import annotations

"""Freeze cheap+white-box fusion using exactly aligned development OOF maps.

This script is intentionally stricter than an inner join.  Both reports must
describe the same chart revision, class, source BeatmapSetID and requested
interval for every row; public incidents, calibration maps, final-test maps,
and preregistered generated holdout groups are rejected before model
selection.
"""

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from osu_ai_detector.deep_fusion import (  # noqa: E402
    CHANNELS,
    METHODS,
    SCHEMA_VERSION,
    combine_surprisals,
    tail_surprisal,
)
from osu_ai_detector.fusion import (  # noqa: E402
    SCHEMA_VERSION as CHEAP_SCHEMA_VERSION,
    combine_surprisals as combine_cheap_surprisals,
    tail_surprisal as cheap_tail_surprisal,
)
from osu_ai_detector.whitebox_model import MODEL_SCHEMA_VERSION as WHITEBOX_SCHEMA_VERSION  # noqa: E402
from osu_ai_detector.generation_provenance import (  # noqa: E402
    GenerationProvenanceError,
    validate_lineage_in_lock,
    verify_corpus_lock_current_bytes,
)


TRAINING_REPORT_SCHEMA = "osu-ai-detector.deep-fusion-training-report/v1"
WHITEBOX_INTERVAL_AGGREGATION = "mean_top_k_interval_predictions"
WHITEBOX_INTERVAL_TOP_K = 2
FORBIDDEN_PATH_TOKENS = (
    "final_test",
    "final-test",
    "calibration",
    "public_incident",
    "public-incident",
    "incident_revision",
)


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
        raise ValueError(f"{name} must be a JSON object: {path}")
    return value


def _finite(value: Any, context: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{context} must be numeric") from exc
    if not math.isfinite(number):
        raise ValueError(f"{context} must be finite")
    return number


def _sha(value: Any, context: str) -> str:
    digest = str(value or "").strip().casefold()
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ValueError(f"{context} must be a lowercase-compatible SHA-256")
    return digest


def _set_id(value: Any, context: str) -> int:
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{context} must be an integer BeatmapSetID") from exc
    if result <= 0:
        raise ValueError(f"{context} must be positive")
    return result


def _oof_group_set_id(value: Any, context: str) -> int:
    """Decode the frozen cheap-OOF ``set:<BeatmapSetID>`` group key."""

    if isinstance(value, str) and value.startswith("set:"):
        suffix = value[4:]
        if not suffix or not suffix.isascii() or not suffix.isdigit():
            raise ValueError(f"{context} has an invalid set:<BeatmapSetID> group key")
        value = suffix
    return _set_id(value, context)


def _label(value: Any, context: str) -> int:
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{context} must be 0 or 1") from exc
    if result not in (0, 1):
        raise ValueError(f"{context} must be 0 or 1")
    return result


def normalize_interval(value: Any, context: str = "interval_ms") -> tuple[int, int] | None:
    if value is None:
        return None
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)) or len(value) != 2:
        raise ValueError(f"{context} must be null or [start_ms,end_ms]")
    if value[0] is None and value[1] is None:
        return None
    if value[0] is None or value[1] is None:
        raise ValueError(f"{context} endpoints must either both be null or both be integers")
    try:
        start, end = int(value[0]), int(value[1])
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{context} endpoints must be integers") from exc
    if start < 0 or start >= end:
        raise ValueError(f"{context} must satisfy 0 <= start_ms < end_ms")
    return start, end


def _identity(
    sha256: Any,
    label: Any,
    group: Any,
    interval: Any,
    context: str,
) -> tuple[str, int, int, tuple[int, int] | None]:
    return (
        _sha(sha256, f"{context}.sha256"),
        _label(label, f"{context}.label"),
        _oof_group_set_id(group, f"{context}.source_beatmapset_id"),
        normalize_interval(interval, f"{context}.interval_ms"),
    )


def _identity_sort_key(
    identity: tuple[str, int, int, tuple[int, int] | None]
) -> tuple[str, int, int, int, int]:
    digest, label, group, interval = identity
    start, end = interval if interval is not None else (-1, -1)
    return digest, label, group, start, end


def _locked_lineage_for_identity(
    lock: Mapping[str, Any],
    digest: Any,
    *,
    chart_sha256: str,
    source_beatmapset_id: int,
    context: str,
) -> tuple[str, Mapping[str, Any]]:
    normalized = _sha(digest, f"{context}.generation_lineage_sha256")
    lineages = lock.get("lineages")
    lineage = lineages.get(normalized) if isinstance(lineages, Mapping) else None
    if not isinstance(lineage, Mapping):
        raise ValueError(f"{context} generation lineage is absent from corpus lock")
    if lineage.get("kind") not in {"generation", "stress"}:
        raise ValueError(f"{context} has an unsupported generation lineage kind")
    record = lineage.get("record")
    artifacts = lineage.get("artifacts")
    output = artifacts.get("output") if isinstance(artifacts, Mapping) else None
    if (
        not isinstance(record, Mapping)
        or not isinstance(output, Mapping)
        or _set_id(record.get("set_id"), f"{context}.lineage.set_id") != source_beatmapset_id
        or _sha(output.get("sha256"), f"{context}.lineage.output_sha256") != chart_sha256
    ):
        raise ValueError(f"{context} chart/set identity disagrees with its locked generation lineage")
    return normalized, lineage


def load_development_split(path: Path) -> tuple[set[int], set[int], dict[str, Any]]:
    value = _json_object(path, "development split manifest")
    if int(value.get("schema_version", 0)) != 1:
        raise ValueError("unsupported development split manifest schema")
    if value.get("created_before_any_v3_detector_score_review") is not True:
        raise ValueError("split manifest is not marked as created before detector-score review")
    development_value = value.get("development_set_ids")
    heldout_value = value.get("heldout_generated_test_set_ids")
    if not isinstance(development_value, list) or not isinstance(heldout_value, list):
        raise ValueError("split manifest must contain development and heldout set-ID lists")
    development = {
        _set_id(item, "development_set_ids item") for item in development_value
    }
    heldout = {_set_id(item, "heldout set-ID item") for item in heldout_value}
    if len(development) != len(development_value) or len(heldout) != len(heldout_value):
        raise ValueError("split manifest contains duplicate source BeatmapSetIDs")
    if not development or not heldout or development & heldout:
        raise ValueError("development and heldout source groups must be non-empty and disjoint")
    audit = {
        "path": str(path.resolve()),
        "sha256": _sha256(path),
        "created_before_any_v3_detector_score_review": True,
        "independence_unit": value.get("independence_unit"),
        "development_set_ids": sorted(development),
        "heldout_set_ids": sorted(heldout),
    }
    return development, heldout, audit


def load_cheap_oof(
    report_path: Path,
    model_path: Path,
    corpus_lock: Mapping[str, Any] | None = None,
) -> tuple[dict[tuple[Any, ...], dict[str, Any]], dict[str, Any], dict[str, Any]]:
    report = _json_object(report_path, "cheap-fusion training report")
    artifact = _json_object(model_path, "cheap-fusion model")
    if artifact.get("schema_version") != CHEAP_SCHEMA_VERSION:
        raise ValueError("supplied cheap-fusion artifact has the wrong schema")
    model_id = str(artifact.get("model_id") or "").strip()
    if not model_id:
        raise ValueError("cheap-fusion artifact has no model_id")
    current_hash = _sha256(model_path)
    report_model_hash = _sha(report.get("model_sha256"), "cheap report model_sha256")
    pre_calibration_hash = str(
        (artifact.get("calibration") or {}).get("pre_calibration_model_sha256") or ""
    ).casefold()
    if report_model_hash not in {current_hash, pre_calibration_hash}:
        raise ValueError(
            "cheap training report is not in the supplied artifact's exact/pre-calibration hash lineage"
        )

    rows = report.get("rows")
    selected = report.get("selected")
    scores = selected.get("oof_scores") if isinstance(selected, Mapping) else None
    if not isinstance(rows, list) or not isinstance(scores, list) or len(rows) != len(scores):
        raise ValueError("cheap training report lacks a one-to-one selected OOF score list")
    combination = artifact.get("combination")
    references = artifact.get("development_human_oof_reference")
    if not isinstance(combination, Mapping) or not isinstance(references, Mapping):
        raise ValueError("cheap artifact lacks its frozen combination/reference")
    method = str(combination.get("method") or "")
    weights_value = combination.get("weights")
    if not isinstance(weights_value, Mapping):
        raise ValueError("cheap artifact lacks combination weights")
    cheap_channels = ("content_v2", "revision_forensics_v3")
    weights = {channel: _finite(weights_value.get(channel), f"cheap weight {channel}") for channel in cheap_channels}
    cheap_tie_break_scale = _finite(
        combination.get("tail_tie_break_scale", 0.0), "cheap tail tie-break scale"
    )
    if str(selected.get("method") or "") != method:
        raise ValueError("cheap report selected method differs from the supplied model")
    selected_weights = selected.get("weights")
    if not isinstance(selected_weights, Mapping) or any(
        not math.isclose(
            _finite(selected_weights.get(channel), f"cheap report weight {channel}"),
            weights[channel],
            rel_tol=0,
            abs_tol=1e-15,
        )
        for channel in cheap_channels
    ):
        raise ValueError("cheap report selected weights differ from the supplied model")

    result: dict[tuple[Any, ...], dict[str, Any]] = {}
    for index, (raw_row, raw_score) in enumerate(zip(rows, scores, strict=True)):
        if not isinstance(raw_row, Mapping):
            raise ValueError(f"cheap report row {index} is not an object")
        identity = _identity(
            raw_row.get("sha256"),
            raw_row.get("label"),
            raw_row.get("group"),
            raw_row.get("interval_ms"),
            f"cheap row {index}",
        )
        if identity in result:
            raise ValueError(f"duplicate exact identity in cheap report: {identity}")
        lineage_sha = raw_row.get("generation_lineage_sha256")
        if identity[1] == 1:
            if corpus_lock is None:
                raise ValueError(f"cheap row {index} requires a generation corpus lock")
            lineage_sha, _ = _locked_lineage_for_identity(
                corpus_lock,
                lineage_sha,
                chart_sha256=identity[0],
                source_beatmapset_id=identity[2],
                context=f"cheap row {index}",
            )
        elif lineage_sha is not None:
            lineage_sha = _sha(lineage_sha, f"cheap row {index}.generation_lineage_sha256")
        raw_channels = {
            channel: _finite(raw_row.get(channel), f"cheap row {index}.{channel}")
            for channel in cheap_channels
        }
        surprisals = {
            channel: cheap_tail_surprisal(
                references[channel],
                raw_channels[channel],
                tie_break_scale=cheap_tie_break_scale,
            )
            for channel in cheap_channels
        }
        recomputed, _ = combine_cheap_surprisals(surprisals, weights, method)
        score = _finite(raw_score, f"cheap selected OOF score {index}")
        if not math.isclose(score, recomputed, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"cheap selected OOF score {index} does not reproduce from its frozen model")
        result[identity] = {
            "identity": identity,
            "score": score,
            "generator": str(raw_row.get("generator") or "unknown"),
            "path": str(raw_row.get("path") or ""),
            "raw_base_scores": raw_channels,
            "report_index": index,
            "generation_lineage_sha256": lineage_sha,
        }
    audit = {
        "path": str(report_path.resolve()),
        "sha256": _sha256(report_path),
        "rows": len(result),
        "reported_model_sha256": report_model_hash,
        "supplied_model_sha256": current_hash,
        "lineage_match": "current" if report_model_hash == current_hash else "pre_calibration",
    }
    return result, artifact, audit


def load_whitebox_oof(
    report_path: Path,
    model_path: Path,
    corpus_lock: Mapping[str, Any] | None = None,
    corpus_lock_audit: Mapping[str, Any] | None = None,
) -> tuple[dict[tuple[Any, ...], dict[str, Any]], dict[str, Any], dict[str, Any]]:
    report = _json_object(report_path, "white-box OOF report")
    artifact = _json_object(model_path, "white-box model")
    if artifact.get("schema_version") != WHITEBOX_SCHEMA_VERSION:
        raise ValueError("supplied white-box artifact has the wrong schema")
    if report.get("status") != "development_oof_only_not_calibration":
        raise ValueError("white-box report is not explicitly marked development OOF only")
    if artifact.get("oof_report") != report:
        raise ValueError("white-box OOF report is not byte-semantically embedded in the supplied artifact")
    selected_c = _finite(report.get("selected_C"), "white-box selected_C")
    if not math.isclose(
        selected_c,
        _finite((artifact.get("training") or {}).get("selected_C"), "white-box model selected_C"),
        rel_tol=0,
        abs_tol=1e-15,
    ):
        raise ValueError("white-box OOF report selected_C differs from the supplied model")
    predictions = report.get("map_predictions")
    if not isinstance(predictions, list) or not predictions:
        raise ValueError("white-box OOF report has no map_predictions")
    training = artifact.get("training")
    corpus_audit = training.get("corpus_audit") if isinstance(training, Mapping) else None
    artifact_lock = (
        corpus_audit.get("generation_corpus_lock") if isinstance(corpus_audit, Mapping) else None
    )
    artifact_ledger = (
        corpus_audit.get("generation_lineage_ledger") if isinstance(corpus_audit, Mapping) else None
    )
    if corpus_lock is not None:
        if not isinstance(corpus_lock_audit, Mapping):
            raise ValueError("white-box OOF loading needs the supplied corpus-lock audit")
        if not isinstance(artifact_lock, Mapping) or str(artifact_lock.get("sha256") or "").casefold() != str(
            corpus_lock_audit.get("sha256") or ""
        ).casefold():
            raise ValueError("white-box artifact was fitted with a different generation corpus lock")
        if not isinstance(artifact_ledger, Mapping):
            raise ValueError("white-box artifact has no generation lineage ledger")
    result: dict[tuple[Any, ...], dict[str, Any]] = {}
    for index, raw_row in enumerate(predictions):
        if not isinstance(raw_row, Mapping):
            raise ValueError(f"white-box prediction {index} is not an object")
        identity = _identity(
            raw_row.get("chart_sha256"),
            raw_row.get("label"),
            raw_row.get("source_beatmapset_id"),
            raw_row.get("interval_ms"),
            f"white-box prediction {index}",
        )
        if identity in result:
            raise ValueError(f"duplicate exact identity in white-box report: {identity}")
        label_name = str(raw_row.get("label_name") or "").strip().casefold()
        allowed_label_names = {"human_paired", "human_development"} if identity[1] == 0 else {"generated"}
        if label_name not in allowed_label_names:
            raise ValueError(
                f"white-box prediction {index} has forbidden/non-development label {label_name!r}"
            )
        lineage_sha = raw_row.get("generation_lineage_sha256")
        lineage = raw_row.get("generation_provenance")
        listed_lineages: list[str] = []
        if label_name == "generated":
            if corpus_lock is None or not isinstance(lineage, Mapping):
                raise ValueError(f"white-box prediction {index} lacks locked generation provenance")
            try:
                lineage_sha = validate_lineage_in_lock(lineage, lineage_sha, corpus_lock)
            except GenerationProvenanceError as exc:
                raise ValueError(f"white-box prediction {index} provenance failed: {exc}") from exc
            _locked_lineage_for_identity(
                corpus_lock,
                lineage_sha,
                chart_sha256=identity[0],
                source_beatmapset_id=identity[2],
                context=f"white-box prediction {index}",
            )
            if not isinstance(artifact_ledger, Mapping) or artifact_ledger.get(lineage_sha) != lineage:
                raise ValueError(f"white-box prediction {index} is absent from the artifact lineage ledger")
            listed = raw_row.get("generation_lineage_sha256s")
            if (
                not isinstance(listed, list)
                or not listed
                or any(not isinstance(item, str) for item in listed)
                or listed != sorted(set(listed))
                or lineage_sha not in listed
            ):
                raise ValueError(f"white-box prediction {index} has inconsistent lineage coverage")
            listed_lineages = list(listed)
            for alias_sha in listed_lineages:
                alias_lineage = artifact_ledger.get(alias_sha)
                if not isinstance(alias_lineage, Mapping):
                    raise ValueError(
                        f"white-box prediction {index} alias is absent from the artifact lineage ledger"
                    )
                try:
                    validate_lineage_in_lock(alias_lineage, alias_sha, corpus_lock)
                except GenerationProvenanceError as exc:
                    raise ValueError(
                        f"white-box prediction {index} alias provenance failed: {exc}"
                    ) from exc
                _locked_lineage_for_identity(
                    corpus_lock,
                    alias_sha,
                    chart_sha256=identity[0],
                    source_beatmapset_id=identity[2],
                    context=f"white-box prediction {index} alias",
                )
        elif lineage_sha is not None or lineage is not None:
            raise ValueError(f"white-box prediction {index} exposes positive lineage on a human row")
        checkpoints = raw_row.get("checkpoints")
        if not isinstance(checkpoints, list) or not checkpoints:
            raise ValueError(f"white-box prediction {index} has no checkpoint coverage")
        result[identity] = {
            "identity": identity,
            "score": _finite(raw_row.get("ranking_score"), f"white-box prediction {index}.ranking_score"),
            "label_name": label_name,
            "window_count": int(raw_row.get("window_count", 0)),
            "checkpoints": sorted(str(item) for item in checkpoints),
            "report_index": index,
            "generation_lineage_sha256": lineage_sha,
            "generation_lineage_sha256s": listed_lineages,
            "generation_provenance": dict(lineage) if isinstance(lineage, Mapping) else None,
            "generation_provenances": {
                alias_sha: dict(artifact_ledger[alias_sha])
                for alias_sha in listed_lineages
            }
            if isinstance(artifact_ledger, Mapping)
            else {},
        }
        if result[identity]["window_count"] <= 0:
            raise ValueError(f"white-box prediction {index} has no scored windows")
    audit = {
        "path": str(report_path.resolve()),
        "sha256": _sha256(report_path),
        "rows": len(result),
        "supplied_model_sha256": _sha256(model_path),
        "report_exactly_embedded_in_model": True,
        "generation_corpus_lock_sha256": (
            corpus_lock_audit.get("sha256") if isinstance(corpus_lock_audit, Mapping) else None
        ),
    }
    return result, artifact, audit


def _category(generator: str) -> str:
    value = generator.casefold()
    if "splice" in value:
        return "partial_splice"
    if any(token in value for token in ("editor", "reserialize", "strip", "identity", "cleanup")):
        return "serialization_cleanup"
    if any(token in value for token in ("coord", "time", "hitsound", "manual", "edit")):
        return "manual_edit"
    if any(token in value for token in ("reflect", "rotate", "translate")):
        return "global_transform"
    return "raw_generated"


def align_development_rows(
    cheap_rows: Mapping[tuple[Any, ...], Mapping[str, Any]],
    whitebox_rows: Mapping[tuple[Any, ...], Mapping[str, Any]],
    development_groups: set[int],
    heldout_groups: set[int],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Project report supersets to the preregistered cohort, then align charts.

    Cheap scores are whole-chart statistics, whereas white-box development OOF
    predictions can contain several requested intervals for the same chart.
    Intervals are therefore retained as provenance but are not part of the
    cross-channel identity.  The white-box interval aggregation rule is a
    module constant, frozen before candidate-method/weight selection.
    """

    def chart_key(identity: tuple[Any, ...]) -> tuple[str, int, int]:
        return str(identity[0]), int(identity[1]), int(identity[2])

    def chart_sort(identity: tuple[str, int, int]) -> tuple[int, int, str]:
        return identity[2], identity[1], identity[0]

    def source_audit(
        name: str, values: Mapping[tuple[Any, ...], Mapping[str, Any]]
    ) -> tuple[dict[tuple[Any, ...], Mapping[str, Any]], dict[str, Any]]:
        selected: dict[tuple[Any, ...], Mapping[str, Any]] = {}
        excluded_groups: Counter[int] = Counter()
        excluded_labels: Counter[int] = Counter()
        for identity, row in values.items():
            _, label, group, _ = identity
            if int(group) in heldout_groups:
                raise ValueError(
                    f"preregistered heldout source group leaked into {name} deep-fusion input: {group}"
                )
            path = str(row.get("path") or "")
            folded_path = path.replace("\\", "/").casefold()
            forbidden = [token for token in FORBIDDEN_PATH_TOKENS if token in folded_path]
            if forbidden:
                raise ValueError(f"forbidden split/source token in {name} path {path!r}: {forbidden}")
            if int(group) in development_groups:
                selected[identity] = row
            else:
                excluded_groups[int(group)] += 1
                excluded_labels[int(label)] += 1
        return selected, {
            "input_rows": len(values),
            "projected_rows": len(selected),
            "excluded_rows": len(values) - len(selected),
            "excluded_source_groups": sorted(excluded_groups),
            "excluded_rows_by_source_group": {
                str(group): count for group, count in sorted(excluded_groups.items())
            },
            "excluded_label_counts": {
                "human": excluded_labels[0], "generated": excluded_labels[1]
            },
            "projection_policy": (
                "retain only rows whose source BeatmapSetID is in the preregistered development_set_ids; "
                "heldout/forbidden split rows fail rather than being projected away"
            ),
        }

    projected_cheap, cheap_projection = source_audit("cheap", cheap_rows)
    projected_whitebox, whitebox_projection = source_audit("white-box", whitebox_rows)

    cheap_by_chart: dict[tuple[str, int, int], list[tuple[tuple[Any, ...], Mapping[str, Any]]]] = defaultdict(list)
    whitebox_by_chart: dict[tuple[str, int, int], list[tuple[tuple[Any, ...], Mapping[str, Any]]]] = defaultdict(list)
    for identity, row in projected_cheap.items():
        cheap_by_chart[chart_key(identity)].append((identity, row))
    for identity, row in projected_whitebox.items():
        whitebox_by_chart[chart_key(identity)].append((identity, row))

    cheap_chart_keys, whitebox_chart_keys = set(cheap_by_chart), set(whitebox_by_chart)
    cheap_only = sorted(cheap_chart_keys - whitebox_chart_keys, key=chart_sort)
    whitebox_only = sorted(whitebox_chart_keys - cheap_chart_keys, key=chart_sort)
    cheap_human_superset_counts = Counter(identity[2] for identity in cheap_only)
    cheap_superset_is_balanced_human_reference = (
        bool(cheap_only)
        and not whitebox_only
        and all(identity[1] == 0 for identity in cheap_only)
        and set(cheap_human_superset_counts) == development_groups
        and len(set(cheap_human_superset_counts.values())) == 1
    )
    if cheap_only or whitebox_only:
        if not cheap_superset_is_balanced_human_reference:
            raise ValueError(
                "projected chart coverage differs; refusing an inner join "
                f"(cheap_only={len(cheap_only)} {cheap_only[:3]}, "
                f"whitebox_only={len(whitebox_only)} {whitebox_only[:3]})"
            )
        # The frozen cheap report intentionally has the same number of extra
        # human reference maps in every preregistered development source.  It
        # is a strict superset of the score-independent white-box cohort, not
        # missing cross-channel data.  Project only that balanced human-only
        # excess and retain an explicit audit below.
        for identity in cheap_only:
            del cheap_by_chart[identity]
        cheap_chart_keys = set(cheap_by_chart)
    if cheap_chart_keys != whitebox_chart_keys:
        raise ValueError(
            "internal error: audited cheap human-superset projection did not produce exact coverage"
        )

    rows: list[dict[str, Any]] = []
    observed_groups: set[int] = set()
    group_labels: dict[int, set[int]] = defaultdict(set)
    duplicate_cheap_chart_rows = 0
    whitebox_interval_predictions = 0
    for chart_identity in sorted(cheap_chart_keys, key=chart_sort):
        digest, label, group = chart_identity
        cheap_items = sorted(cheap_by_chart[chart_identity], key=lambda item: _identity_sort_key(item[0]))
        whitebox_items = sorted(
            whitebox_by_chart[chart_identity], key=lambda item: _identity_sort_key(item[0])
        )
        duplicate_cheap_chart_rows += max(0, len(cheap_items) - 1)
        full_cheap_items = [item for item in cheap_items if item[0][3] is None]
        if len(cheap_items) == 1:
            primary_cheap_identity, primary_cheap = cheap_items[0]
        elif label == 0 and len(full_cheap_items) == 1:
            # Frozen cheap OOF can contain one full-map human reference plus
            # explicit paired-window views.  Deployment produces one cheap
            # full-map score, so bind training to that unique full-map row.
            # Generated duplicates or ambiguous/missing full rows fail closed.
            primary_cheap_identity, primary_cheap = full_cheap_items[0]
        else:
            raise ValueError(
                "duplicate cheap OOF rows require exactly one human full-map row: "
                f"{chart_identity}"
            )
        cheap_score = float(primary_cheap["score"])
        # Deterministic mean of the top K interval-level OOF predictions.  K is
        # frozen in source, not selected from development performance.
        ranked_whitebox = sorted(
            whitebox_items,
            key=lambda item: (
                -float(item[1]["score"]),
                _identity_sort_key(item[0]),
            ),
        )
        selected_whitebox = ranked_whitebox[: min(WHITEBOX_INTERVAL_TOP_K, len(ranked_whitebox))]
        whitebox_score = math.fsum(float(item[1]["score"]) for item in selected_whitebox) / len(
            selected_whitebox
        )
        cheap_lineages = {
            str(item.get("generation_lineage_sha256"))
            for _, item in cheap_items
            if item.get("generation_lineage_sha256") is not None
        }
        whitebox_lineage_sets = []
        for _, item in whitebox_items:
            listed = item.get("generation_lineage_sha256s")
            if isinstance(listed, list) and listed:
                whitebox_lineage_sets.append(set(str(value) for value in listed))
            elif item.get("generation_lineage_sha256") is not None:
                # Internal/unit callers predating alias coverage still carry a
                # fully verified singular lineage.
                whitebox_lineage_sets.append({str(item["generation_lineage_sha256"])})
            else:
                whitebox_lineage_sets.append(set())
        whitebox_lineages = set().union(*whitebox_lineage_sets) if whitebox_lineage_sets else set()
        if label == 1:
            common_whitebox_lineages = set.intersection(*whitebox_lineage_sets)
            common_lineages = cheap_lineages & common_whitebox_lineages
            if len(cheap_lineages) != 1 or len(common_lineages) != 1:
                raise ValueError(
                    f"generated chart lineage differs across cheap/white-box OOF inputs: {chart_identity}"
                )
            generation_lineage_sha256 = next(iter(common_lineages))
            provenance_values = []
            for _, item in whitebox_items:
                provenance = item.get("generation_provenances", {}).get(
                    generation_lineage_sha256
                )
                if provenance is None and item.get("generation_lineage_sha256") == generation_lineage_sha256:
                    provenance = item.get("generation_provenance")
                if not isinstance(provenance, Mapping):
                    raise ValueError(
                        f"white-box interval lacks the aligned generation provenance: {chart_identity}"
                    )
                provenance_values.append(
                    json.dumps(provenance, sort_keys=True, separators=(",", ":"))
                )
            if len(set(provenance_values)) != 1:
                raise ValueError(f"white-box intervals disagree on generation provenance: {chart_identity}")
            generation_provenance = json.loads(provenance_values[0])
        else:
            if cheap_lineages or whitebox_lineages:
                raise ValueError(f"human chart unexpectedly carries positive generation lineage: {chart_identity}")
            generation_lineage_sha256 = None
            generation_provenance = None
        selected_ids = {item[0] for item in selected_whitebox}
        interval_audit = []
        for identity, item in whitebox_items:
            interval = identity[3]
            interval_audit.append(
                {
                    "interval_ms": list(interval) if interval is not None else None,
                    "ranking_score": float(item["score"]),
                    "selected_for_chart_aggregation": identity in selected_ids,
                    "report_index": int(item.get("report_index", -1)),
                    "window_count": int(item.get("window_count") or 0),
                    "checkpoints": list(item.get("checkpoints") or []),
                }
            )
        whitebox_interval_predictions += len(interval_audit)
        path = str(primary_cheap.get("path") or "")
        generator = str(primary_cheap.get("generator") or "unknown")
        observed_groups.add(group)
        group_labels[group].add(label)
        rows.append(
            {
                "sha256": digest,
                "label": label,
                "source_beatmapset_id": group,
                "generator": generator,
                "robustness_category": _category(generator),
                "path": path,
                "generation_lineage_sha256": generation_lineage_sha256,
                "generation_provenance": generation_provenance,
                "cheap_fusion_v1": cheap_score,
                "whitebox_discriminator_v1": whitebox_score,
                "cheap_chart_rows": [
                    {
                        "interval_ms": list(identity[3]) if identity[3] is not None else None,
                        "report_index": int(item.get("report_index", -1)),
                        "score": float(item["score"]),
                        "selected_as_deployment_full_map_score": identity == primary_cheap_identity,
                    }
                    for identity, item in cheap_items
                ],
                "whitebox_chart_aggregation": {
                    "method": WHITEBOX_INTERVAL_AGGREGATION,
                    "top_k": WHITEBOX_INTERVAL_TOP_K,
                    "interval_prediction_count": len(whitebox_items),
                    "selected_interval_count": len(selected_whitebox),
                    "interval_predictions": interval_audit,
                    "aggregated_score": whitebox_score,
                },
                "whitebox_checkpoints": sorted(
                    {checkpoint for _, item in whitebox_items for checkpoint in item.get("checkpoints", [])}
                ),
                "whitebox_window_count": sum(int(item.get("window_count") or 0) for _, item in whitebox_items),
            }
        )

    if observed_groups != development_groups:
        missing = sorted(development_groups - observed_groups)
        extra = sorted(observed_groups - development_groups)
        raise ValueError(
            f"development source-group coverage is incomplete (missing={missing}, extra={extra})"
        )
    unpaired = {group: sorted(labels) for group, labels in group_labels.items() if labels != {0, 1}}
    if unpaired:
        raise ValueError(
            "every intended development source group must contain at least one human chart and one AI chart: "
            f"{unpaired}"
        )
    if len(observed_groups) < 3:
        raise ValueError("at least three paired development source groups are required")
    audit = {
        "policy": (
            "explicit preregistered cohort projection; a cheap-only excess is allowed only when it is "
            "human-only and exactly balanced across every development source group, after which exact "
            "full-outer chart identity equality is required; no generated or whitebox-only row is dropped"
        ),
        "cross_channel_identity": (
            "chart SHA-256 + label + source BeatmapSetID; generated rows additionally require exact "
            "canonical generation_lineage_sha256 equality"
        ),
        "interval_policy": (
            "requested white-box intervals are provenance/within-chart multiplicity, not cross-channel identity"
        ),
        "whitebox_chart_aggregation": {
            "method": WHITEBOX_INTERVAL_AGGREGATION,
            "top_k": WHITEBOX_INTERVAL_TOP_K,
            "selection_timing": "hard-coded before any deep-fusion method/weight selection",
        },
        "cheap_input_projection": cheap_projection,
        "whitebox_input_projection": whitebox_projection,
        "common_charts": len(rows),
        "cheap_only_charts": 0,
        "whitebox_only_charts": 0,
        "cheap_balanced_human_superset_projection": {
            "excluded_charts": len(cheap_only),
            "source_groups": sorted(cheap_human_superset_counts),
            "rows_per_source_group": (
                next(iter(cheap_human_superset_counts.values()))
                if cheap_human_superset_counts
                else 0
            ),
            "all_excluded_rows_are_human": True,
            "selection_is_score_independent": True,
        },
        "duplicate_cheap_chart_rows_reconciled": duplicate_cheap_chart_rows,
        "whitebox_interval_predictions_aggregated": whitebox_interval_predictions,
        "source_groups": len(observed_groups),
        "source_group_coverage_complete": True,
        "every_source_group_has_human_and_ai_chart": True,
        "forbidden_path_tokens_checked": list(FORBIDDEN_PATH_TOKENS),
        "heldout_rows": 0,
        "public_or_calibration_labels": 0,
        "generated_lineage_cross_channel_match": True,
    }
    return rows, audit


def make_references(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    human_rows = [row for row in rows if int(row["label"]) == 0]
    group_counts = Counter(int(row["source_beatmapset_id"]) for row in human_rows)
    if not group_counts:
        raise ValueError("development rows contain no humans")
    result: dict[str, dict[str, Any]] = {}
    for channel in CHANNELS:
        pairs = sorted(
            (
                float(row[channel]),
                1.0 / group_counts[int(row["source_beatmapset_id"])],
                str(row["sha256"]),
            )
            for row in human_rows
        )
        result[channel] = {
            "scores": [score for score, _, _ in pairs],
            "weights": [weight for _, weight, _ in pairs],
            "smoothing_mass": 1.0,
            "maps": len(pairs),
            "independent_groups": len(group_counts),
            "weighting": (
                "each human source BeatmapSetID has total mass 1; mass is divided equally over its maps; "
                "one source-group mass is added for finite-sample smoothing; ties are included in the upper tail"
            ),
        }
    return result


def _metric_weights(rows: Sequence[Mapping[str, Any]]) -> list[float]:
    class_groups: dict[int, set[int]] = {0: set(), 1: set()}
    counts: Counter[tuple[int, int]] = Counter()
    for row in rows:
        label, group = int(row["label"]), int(row["source_beatmapset_id"])
        class_groups[label].add(group)
        counts[(label, group)] += 1
    if any(not groups for groups in class_groups.values()):
        raise ValueError("metrics require both classes")
    return [
        0.5
        / len(class_groups[int(row["label"])])
        / counts[(int(row["label"]), int(row["source_beatmapset_id"]))]
        for row in rows
    ]


def _weighted_quantile(values: Sequence[float], weights: Sequence[float], q: float) -> float:
    pairs = sorted(zip(values, weights, strict=True))
    total = math.fsum(weight for _, weight in pairs)
    target = q * total
    cumulative = 0.0
    for value, weight in pairs:
        cumulative += weight
        if cumulative >= target:
            return float(value)
    return float(pairs[-1][0])


def evaluate_candidate(
    rows: Sequence[Mapping[str, Any]],
    references: Mapping[str, Mapping[str, Any]],
    method: str,
    weights: Mapping[str, float],
) -> dict[str, Any]:
    from sklearn.metrics import roc_auc_score

    enriched = []
    labels, scores = [], []
    for row in rows:
        p_values: dict[str, float] = {}
        surprisals: dict[str, float] = {}
        for channel in CHANNELS:
            reference = references[channel]
            surprisal = tail_surprisal(
                reference["scores"],
                reference["weights"],
                float(row[channel]),
                smoothing_mass=float(reference["smoothing_mass"]),
            )
            surprisals[channel] = surprisal
            p_values[channel] = 10 ** -surprisal
        score, contributions = combine_surprisals(surprisals, weights, method)
        labels.append(int(row["label"]))
        scores.append(score)
        enriched.append(
            dict(row)
            | {
                "development_upper_tail_p": p_values,
                "development_tail_surprisal": surprisals,
                "weighted_contributions": contributions,
                "deep_fusion_score": score,
            }
        )
    metric_weights = _metric_weights(rows)
    auc = float(roc_auc_score(labels, scores, sample_weight=metric_weights))
    partial_auc = float(
        roc_auc_score(labels, scores, sample_weight=metric_weights, max_fpr=0.01)
    )
    human_indices = [index for index, label in enumerate(labels) if label == 0]
    threshold = _weighted_quantile(
        [scores[index] for index in human_indices],
        [metric_weights[index] for index in human_indices],
        0.99,
    )

    category_groups: dict[str, dict[int, list[bool]]] = defaultdict(lambda: defaultdict(list))
    all_positive_groups: dict[int, list[bool]] = defaultdict(list)
    for row in enriched:
        if int(row["label"]) != 1:
            continue
        flag = float(row["deep_fusion_score"]) > threshold
        group = int(row["source_beatmapset_id"])
        category_groups[str(row["robustness_category"])][group].append(flag)
        all_positive_groups[group].append(flag)
    categories: dict[str, Any] = {}
    supported_rates = []
    for category, groups in sorted(category_groups.items()):
        group_rates = [sum(flags) / len(flags) for flags in groups.values()]
        sensitivity = math.fsum(group_rates) / len(group_rates)
        supported = len(groups) >= 3
        categories[category] = {
            "independent_source_groups": len(groups),
            "generated_maps": sum(len(flags) for flags in groups.values()),
            "group_balanced_sensitivity_at_development_1pct_fpr": sensitivity,
            "supported_for_robust_selection": supported,
        }
        if supported:
            supported_rates.append(sensitivity)
    overall_rates = [sum(flags) / len(flags) for flags in all_positive_groups.values()]
    overall = math.fsum(overall_rates) / len(overall_rates)
    worst = min(supported_rates) if supported_rates else overall
    objective = 0.45 * worst + 0.45 * partial_auc + 0.10 * auc
    return {
        "method": method,
        "weights": {channel: float(weights[channel]) for channel in CHANNELS},
        "roc_auc_group_balanced": auc,
        "standardized_partial_roc_auc_fpr_1pct_group_balanced": partial_auc,
        "development_group_balanced_empirical_1pct_threshold": threshold,
        "category_sensitivity": categories,
        "overall_positive_group_balanced_sensitivity": overall,
        "worst_supported_category_sensitivity": worst,
        "selection_objective": objective,
        "metric_weighting": (
            "equal class mass; equal source BeatmapSetID mass inside each class; "
            "equal map/variant mass inside each class/source group"
        ),
        "oof_scores": scores,
        "enriched_rows": enriched,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Select and freeze strict cheap+white-box fusion from exact development OOF rows."
    )
    parser.add_argument(
        "--cheap-training-report",
        type=Path,
        default=ROOT / "artifacts" / "fusion_training_report.json",
    )
    parser.add_argument(
        "--whitebox-training-report",
        type=Path,
        default=ROOT / "artifacts" / "whitebox_training_report.json",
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
        "--development-split-manifest",
        type=Path,
        default=ROOT / "data" / "manifests" / "paired_v3_preregistered_split.json",
    )
    parser.add_argument(
        "--corpus-lock",
        type=Path,
        required=True,
        help="Exact generation-manifest and canonical-lineage lock used by every base OOF input.",
    )
    parser.add_argument(
        "--path-prefix-map",
        action="append",
        default=[],
        metavar="LOCAL=REMOTE",
        help="Rebase paths embedded in frozen manifests while preserving project:// lineage identities.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "src" / "osu_ai_detector" / "models" / "deep_fusion_v1.json",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "artifacts" / "deep_fusion_training_report.json",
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

    try:
        corpus_lock, corpus_lock_audit = verify_corpus_lock_current_bytes(
            args.corpus_lock,
            project_root=ROOT,
            path_prefix_maps=path_prefix_maps,
        )
        development, heldout, split_audit = load_development_split(args.development_split_manifest)
        cheap_rows, cheap_artifact, cheap_audit = load_cheap_oof(
            args.cheap_training_report, args.cheap_model, corpus_lock
        )
        whitebox_rows, whitebox_artifact, whitebox_audit = load_whitebox_oof(
            args.whitebox_training_report,
            args.whitebox_model,
            corpus_lock,
            corpus_lock_audit,
        )
        whitebox_exclusion = (whitebox_artifact.get("training") or {}).get(
            "heldout_split_exclusion"
        )
        if not isinstance(whitebox_exclusion, Mapping) or not whitebox_exclusion.get("enabled"):
            raise ValueError("white-box model lacks an enabled preregistered-heldout exclusion audit")
        if str(whitebox_exclusion.get("split_manifest_sha256") or "").casefold() != split_audit["sha256"]:
            raise ValueError("white-box heldout exclusion used a different split manifest")
        if set(int(item) for item in whitebox_exclusion.get("heldout_set_ids", [])) != heldout:
            raise ValueError("white-box heldout exclusion set IDs differ from the supplied manifest")
        rows, alignment_audit = align_development_rows(
            cheap_rows, whitebox_rows, development, heldout
        )
    except ValueError as exc:
        raise SystemExit(f"deep-fusion training audit failed closed: {exc}") from exc

    counts = Counter(int(row["label"]) for row in rows)
    references = make_references(rows)
    candidates = []
    ratios = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0)
    for method in METHODS:
        for ratio in ratios:
            candidates.append(
                evaluate_candidate(
                    rows,
                    references,
                    method,
                    {"cheap_fusion_v1": 1.0, "whitebox_discriminator_v1": ratio},
                )
            )
        candidates.append(
            evaluate_candidate(
                rows,
                references,
                method,
                {"cheap_fusion_v1": 0.0, "whitebox_discriminator_v1": 1.0},
            )
        )
    selected = max(
        candidates,
        key=lambda item: (
            item["selection_objective"],
            item["worst_supported_category_sensitivity"],
            item["standardized_partial_roc_auc_fpr_1pct_group_balanced"],
            item["roc_auc_group_balanced"],
            -abs(math.log10(item["weights"]["whitebox_discriminator_v1"]))
            if item["weights"]["whitebox_discriminator_v1"] > 0
            else -math.inf,
        ),
    )

    cheap_hash, whitebox_hash = _sha256(args.cheap_model), _sha256(args.whitebox_model)
    fingerprint = hashlib.sha256(
        "\n".join(
            (
                split_audit["sha256"],
                cheap_audit["sha256"],
                whitebox_audit["sha256"],
                corpus_lock_audit["sha256"],
                cheap_hash,
                whitebox_hash,
            )
        ).encode("ascii")
    ).hexdigest()
    artifact = {
        "schema_version": SCHEMA_VERSION,
        "model_id": f"mapperatorinator-deep-fusion-v1-{fingerprint[:12]}",
        "scope": "osu!standard Mapperatorinator-family; optional audio-backed deep whole-map statistic",
        "channels": list(CHANNELS),
        "development_human_oof_reference": references,
        "combination": {
            "method": selected["method"],
            "weights": selected["weights"],
            "scale_transform": (
                "negative_log10 smoothed source-BeatmapSetID-balanced upper-tail rank against development OOF humans"
            ),
            "selection": "development OOF only; robustness and ROC metrics are source-group balanced",
        },
        "base_model_binding": {
            "cheap_fusion_v1": {
                "model_id": cheap_artifact["model_id"],
                "sha256": cheap_hash,
                "schema_version": cheap_artifact["schema_version"],
            },
            "whitebox_discriminator_v1": {
                "model_id": whitebox_artifact["model_id"],
                "sha256": whitebox_hash,
                "schema_version": whitebox_artifact["schema_version"],
            },
        },
        "calibration": {
            "status": "empty",
            "human_scores": [],
            "thresholds": {},
            "reason": (
                "The complete deep statistic has not yet been scored on the independent preregistered human null."
            ),
        },
        "training": {
            "protocol": (
                "development-only candidate selection from exact full-coverage OOF alignment; no public, "
                "calibration, final-test, or preregistered heldout source is permitted"
            ),
            "input_fingerprint_sha256": fingerprint,
            "independence_unit": "source BeatmapSetID/song",
            "rows": len(rows),
            "human_rows": counts[0],
            "generated_rows": counts[1],
            "source_groups": len(development),
            "development_split": split_audit,
            "alignment_audit": alignment_audit,
            "cheap_report": cheap_audit,
            "whitebox_report": whitebox_audit,
            "generation_corpus_lock": corpus_lock_audit,
            "generation_lineage_ledger": {
                str(row["generation_lineage_sha256"]): row["generation_provenance"]
                for row in rows
                if row.get("generation_lineage_sha256") is not None
            },
            "selected_metrics": {
                key: value
                for key, value in selected.items()
                if key not in {"oof_scores", "enriched_rows"}
            },
        },
        "limitations": [
            "The deep score is a ranking statistic, not P(AI | map).",
            "It only applies when the exact bound cheap and white-box artifacts both produce calibrated usable results.",
            "It can miss heavily edited, mixed-authorship, short, or future-generator maps outside the trained checkpoint families.",
            "White-box evidence depends on the supplied audio, checkpoint coverage, extraction settings, and label-free candidate-window search.",
            "A high-confidence deep verdict remains unavailable until this complete frozen statistic is independently calibrated.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(artifact, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
        encoding="utf-8",
    )
    report = {
        "schema_version": TRAINING_REPORT_SCHEMA,
        "model": str(args.output.resolve()),
        "model_sha256": _sha256(args.output),
        "base_model_sha256": {
            "cheap_fusion_v1": cheap_hash,
            "whitebox_discriminator_v1": whitebox_hash,
        },
        "development_split": split_audit,
        "generation_corpus_lock": corpus_lock_audit,
        "alignment_audit": alignment_audit,
        "selected": {
            key: value for key, value in selected.items() if key != "enriched_rows"
        },
        "candidates": [
            {
                key: value
                for key, value in candidate.items()
                if key not in {"oof_scores", "enriched_rows"}
            }
            for candidate in candidates
        ],
        "rows": selected["enriched_rows"],
        "audit_outcome": "passed; zero unmatched/forbidden/heldout rows",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "model": str(args.output),
                "report": str(args.report),
                "model_id": artifact["model_id"],
                "rows": len(rows),
                "source_groups": len(development),
                "selected": artifact["training"]["selected_metrics"],
                "calibration": "empty",
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
