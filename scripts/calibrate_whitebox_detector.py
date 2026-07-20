from __future__ import annotations

"""Calibrate a frozen white-box discriminator on preregistered human maps."""

import argparse
import copy
import gzip
import hashlib
import json
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from calibrate_content_detector import _np_threshold, _quantile  # noqa: E402
from osu_ai_detector.whitebox_model import (  # noqa: E402
    WhiteboxDiscriminator,
    canonical_checkpoint_identity,
    canonical_checkpoint_settings,
    checkpoint_identities_sha256,
    checkpoint_settings_sha256,
)
from osu_ai_detector.whitebox_protocol import (  # noqa: E402
    canonical_search_protocol,
    derive_search_protocol,
    search_protocol_sha256,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _rows(path: Path) -> Iterable[Mapping[str, Any]]:
    opener = gzip.open if path.suffix.casefold() == ".gz" else open
    try:
        with opener(path, "rt", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, Mapping):
                    raise ValueError(f"{path}:{line_number}: row is not an object")
                yield value
    except (EOFError, gzip.BadGzipFile) as exc:
        raise EOFError(f"Truncated or invalid calibration input: {path}: {exc}") from exc


def _assert_canonical_input(path: Path) -> None:
    if not path.is_file():
        raise ValueError(f"Calibration input is missing: {path}")
    # Plain JSONL is supported for small developer fixtures.  Production uses
    # gzip canonical outputs and must carry the atomic merge metadata contract.
    if path.suffix.casefold() != ".gz":
        return
    metadata_path = path.with_suffix(path.suffix + ".meta.json")
    if not metadata_path.is_file():
        raise ValueError(f"Calibration input or metadata is missing: {path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    declared_size = metadata.get("output_size_bytes")
    if declared_size is None or int(declared_size) != path.stat().st_size:
        raise ValueError(
            f"Calibration input size differs from merge metadata: {path}: "
            f"actual={path.stat().st_size} declared={declared_size}"
        )
    if int(metadata.get("samples", -1)) != 3000:
        raise ValueError(f"Calibration input metadata has unexpected coverage: {path}")
    if int((metadata.get("status_counts") or {}).get("error", 0)) != 0:
        raise ValueError(f"Calibration input metadata contains errors: {path}")


def _expected_humans(path: Path) -> tuple[dict[str, dict[str, Any]], str]:
    manifest_hash = _sha256(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest_split = str(manifest.get("source_split") or "").casefold()
    if manifest_split == "final_test":
        raise ValueError("A white-box calibration audio manifest must never be final_test")
    if manifest_split != "calibration":
        raise ValueError(
            f"White-box calibration accepts only a calibration manifest, got {manifest_split!r}"
        )
    result: dict[str, dict[str, Any]] = {}
    set_ids: set[int] = set()
    for record in manifest.get("records", []):
        split = str(record.get("split") or "").casefold()
        if split == "final_test":
            raise ValueError("A white-box calibration audio manifest must never contain final_test rows")
        if split != "calibration":
            raise ValueError(
                f"A white-box calibration audio manifest must not contain {split!r} rows"
            )
        if record.get("status") != "verified":
            continue
        set_id = int(record["set_id"])
        if set_id in set_ids:
            raise ValueError(f"Duplicate calibration BeatmapSetID: {set_id}")
        set_ids.add(set_id)
        chart = record.get("chart")
        audio = record.get("audio")
        if not isinstance(chart, Mapping) or not isinstance(audio, Mapping):
            raise ValueError(f"Verified calibration record lacks chart/audio audit: {set_id}")
        sample_id = f"human-calibration:{set_id}:{int(record['beatmap_id'])}"
        if record.get("sample_id") not in {None, sample_id}:
            raise ValueError(f"Calibration record has inconsistent sample_id: {set_id}")
        result[sample_id] = {
            "set_id": set_id,
            "beatmap_id": int(record["beatmap_id"]),
            "chart_sha256": str(chart["sha256"]).casefold(),
            "audio_sha256": str(audio["sha256"]).casefold(),
        }
    if not result:
        raise ValueError("No verified calibration records in human audio manifest")
    return result, manifest_hash


def _interval_signature(result: Mapping[str, Any]) -> str | None:
    selection = result.get("candidate_interval_selection")
    if not isinstance(selection, Mapping):
        return None
    return hashlib.sha256(
        json.dumps(selection, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _reject_evaluation_only_sample(sample: Mapping[str, Any]) -> None:
    if (
        str(sample.get("source_split") or "").strip().casefold() == "final_test"
        or str(sample.get("label") or "").strip().casefold() == "human_final_test"
        or sample.get("evaluation_only") is True
    ):
        raise ValueError(
            "One-shot final_test extractor rows are evaluation-only and may never enter "
            "white-box calibration"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate frozen white-box discriminator on human-null corpus.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, action="append", required=True, help="One extractor JSONL(.gz) per checkpoint.")
    parser.add_argument("--human-audio-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "whitebox_calibration_report.json")
    parser.add_argument("--expected-maps", type=int, default=3000)
    parser.add_argument(
        "--max-memory-gib",
        type=float,
        default=28.0 if sys.platform != "win32" else 0.0,
        help="Linux address-space ceiling; 0 disables the process-local guard.",
    )
    args = parser.parse_args()

    if args.max_memory_gib < 0:
        raise ValueError("--max-memory-gib must be non-negative")
    if args.max_memory_gib:
        try:
            import resource
        except ImportError as exc:  # pragma: no cover - Windows developer hosts
            raise RuntimeError("--max-memory-gib requires the Unix resource module") from exc
        limit = int(args.max_memory_gib * 1024**3)
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

    artifact = json.loads(args.model.read_text(encoding="utf-8"))
    if artifact.get("calibration", {}).get("human_scores"):
        raise SystemExit("White-box model is already calibrated; restore the frozen pre-calibration artifact")
    pre_calibration_hash = _sha256(args.model)
    model = WhiteboxDiscriminator(artifact)
    expected, human_manifest_hash = _expected_humans(args.human_audio_manifest)
    if args.expected_maps and len(expected) != args.expected_maps:
        raise SystemExit(f"Expected {args.expected_maps} verified calibration maps, observed {len(expected)}")

    # A checkpoint row contains a large, highly repetitive window tensor.  The
    # previous implementation retained 15,000 fully expanded Python object
    # graphs and reached ~44 GiB RSS.  Store each validated minimal row as a
    # level-1 zlib blob and inflate only the five rows for the sample currently
    # being scored.  This preserves the exact scoring/report protocol while
    # bounding expanded memory to one map rather than the whole corpus.
    by_sample: dict[str, list[bytes]] = defaultdict(list)
    input_audit = []
    input_checkpoints: set[str] = set()
    checkpoint_setting_signatures: dict[str, set[str]] = defaultdict(set)
    checkpoint_identity_signatures: dict[str, set[str]] = defaultdict(set)
    search_protocol_signatures: set[str] = set()
    exclusions: Counter[str] = Counter()
    for input_path in args.input:
        _assert_canonical_input(input_path)
        seen = used = 0
        file_checkpoints: set[str] = set()
        for row in _rows(input_path):
            seen += 1
            sample = row.get("sample")
            result = row.get("result")
            if not isinstance(sample, Mapping) or not isinstance(result, Mapping):
                exclusions["malformed"] += 1
                continue
            _reject_evaluation_only_sample(sample)
            if str(sample.get("label") or "").casefold() != "human_calibration":
                exclusions[f"non_calibration_label:{sample.get('label')}"] += 1
                continue
            sample_id = str(sample.get("sample_id") or "")
            reference = expected.get(sample_id)
            if reference is None:
                raise ValueError(f"Extractor row is absent from frozen human manifest: {sample_id}")
            if str(sample.get("chart_sha256") or "").casefold() != reference["chart_sha256"]:
                raise ValueError(f"Chart revision mismatch in extractor row: {sample_id}")
            if str(sample.get("audio_sha256") or "").casefold() != reference["audio_sha256"]:
                raise ValueError(f"Audio mismatch in extractor row: {sample_id}")
            if int(sample.get("set_id")) != reference["set_id"]:
                raise ValueError(f"BeatmapSetID mismatch in extractor row: {sample_id}")
            if result.get("status") not in {"ok", "partial"}:
                raise ValueError(f"Non-successful white-box calibration row: {sample_id}: {result.get('status')}")
            checkpoints = result.get("checkpoints")
            if not isinstance(checkpoints, list) or not checkpoints:
                raise ValueError(f"White-box calibration row has no checkpoints: {sample_id}")
            if len(checkpoints) != 1:
                raise ValueError(f"Each extractor calibration row must contain exactly one checkpoint entry: {sample_id}")
            row_checkpoints = {str(item.get("checkpoint")) for item in checkpoints if isinstance(item, Mapping)}
            if len(row_checkpoints) != 1:
                raise ValueError(f"Each extractor input row must contain exactly one checkpoint: {sample_id}")
            checkpoint = next(iter(row_checkpoints))
            canonical_settings = canonical_checkpoint_settings(
                result.get("settings"), result.get("schema_version")
            )
            if canonical_settings.get("condition_view") != "symmetric_stripped_v1":
                raise ValueError(
                    f"Calibration row does not use the label-symmetric condition view: {sample_id}"
                )
            checkpoint_setting_signatures[checkpoint].add(
                json.dumps(canonical_settings, sort_keys=True, separators=(",", ":"))
            )
            checkpoint_entry = checkpoints[0]
            if not isinstance(checkpoint_entry, Mapping):
                raise ValueError(f"Malformed checkpoint entry in calibration row: {sample_id}")
            condition_audit = checkpoint_entry.get("condition_view")
            if (
                not isinstance(condition_audit, Mapping)
                or condition_audit.get("name") != "symmetric_stripped_v1"
                or condition_audit.get("label_symmetric") is not True
                or condition_audit.get("deployment_allowed") is not True
            ):
                raise ValueError(
                    f"Calibration checkpoint lacks the symmetric condition audit: {sample_id}"
                )
            canonical_identity = canonical_checkpoint_identity(
                checkpoint_entry.get("checkpoint_identity"), checkpoint
            )
            checkpoint_identity_signatures[checkpoint].add(
                json.dumps(canonical_identity, sort_keys=True, separators=(",", ":"))
            )
            try:
                derived_search_protocol = derive_search_protocol(result)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid calibrated candidate search for {sample_id}/{checkpoint}: {exc}"
                ) from exc
            declared_search_protocol_value = row.get("search_protocol")
            if not isinstance(declared_search_protocol_value, Mapping):
                raise ValueError(
                    f"Extractor row lacks an explicit derived search_protocol: {sample_id}/{checkpoint}"
                )
            declared_search_protocol = canonical_search_protocol(declared_search_protocol_value)
            if declared_search_protocol != derived_search_protocol:
                raise ValueError(
                    f"Declared and result-derived search protocols differ: {sample_id}/{checkpoint}"
                )
            declared_search_hash = str(row.get("search_protocol_sha256") or "").strip().casefold()
            actual_search_hash = search_protocol_sha256(derived_search_protocol)
            if declared_search_hash != actual_search_hash:
                raise ValueError(
                    f"Extractor search protocol hash does not reconcile: {sample_id}/{checkpoint}"
                )
            search_protocol_signatures.add(
                json.dumps(derived_search_protocol, sort_keys=True, separators=(",", ":"))
            )
            file_checkpoints.add(checkpoint)
            input_checkpoints.add(checkpoint)
            compact_row = {
                    "checkpoint": checkpoint,
                    "checkpoints": checkpoints,
                    "canonical_settings": canonical_settings,
                    "schema_version": result.get("schema_version"),
                    "checkpoint_identity": canonical_identity,
                    "interval_signature": _interval_signature(result),
                    "settings": copy.deepcopy(dict(result.get("settings", {}))),
                    "candidate_interval_selection": copy.deepcopy(
                        dict(result.get("candidate_interval_selection", {}))
                    ),
                    "search_protocol": copy.deepcopy(derived_search_protocol),
                    "search_protocol_sha256": actual_search_hash,
                    "extraction_fingerprint": row.get("extraction_fingerprint"),
                }
            by_sample[sample_id].append(
                zlib.compress(
                    json.dumps(
                        compact_row,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ).encode("utf-8"),
                    level=1,
                )
            )
            used += 1
        if len(file_checkpoints) != 1:
            raise ValueError(f"Input must represent exactly one checkpoint, observed {file_checkpoints}: {input_path}")
        input_audit.append(
            {
                "path": str(input_path),
                "sha256": _sha256(input_path),
                "rows_seen": seen,
                "rows_used": used,
                "checkpoint": next(iter(file_checkpoints)),
            }
        )

    if set(by_sample) != set(expected):
        missing = sorted(set(expected) - set(by_sample))
        extra = sorted(set(by_sample) - set(expected))
        raise SystemExit(f"Calibration coverage mismatch: missing={missing[:8]}, extra={extra[:8]}")
    if len(input_checkpoints) != len(args.input):
        raise SystemExit("Each --input must contribute a distinct checkpoint")
    if len(search_protocol_signatures) != 1:
        raise ValueError(
            "Every calibration map/checkpoint must use one identical canonical search protocol; "
            f"observed {len(search_protocol_signatures)} protocols"
        )
    required_search_protocol = json.loads(next(iter(search_protocol_signatures)))
    required_search_protocol = canonical_search_protocol(required_search_protocol)
    required_search_protocol_hash = search_protocol_sha256(required_search_protocol)

    inconsistent_settings = {
        checkpoint: sorted(signatures)
        for checkpoint, signatures in checkpoint_setting_signatures.items()
        if len(signatures) != 1
    }
    if inconsistent_settings:
        raise ValueError(
            "Calibration rows use inconsistent temperature/top_p/schema settings: "
            + json.dumps(inconsistent_settings, ensure_ascii=False)
        )
    required_checkpoint_settings = {
        checkpoint: json.loads(next(iter(checkpoint_setting_signatures[checkpoint])))
        for checkpoint in sorted(input_checkpoints)
    }
    required_schemas = {
        settings["schema_version"] for settings in required_checkpoint_settings.values()
    }
    if len(required_schemas) != 1:
        raise ValueError("Calibration checkpoints use different white-box result schemas")
    training_value = artifact.get("training")
    training = training_value if isinstance(training_value, Mapping) else {}
    corpus_value = training.get("corpus_audit")
    corpus_audit = corpus_value if isinstance(corpus_value, Mapping) else {}
    training_settings_value = corpus_audit.get("checkpoint_settings")
    if isinstance(training_settings_value, Mapping) and training_settings_value:
        normalized_training_settings = {
            str(checkpoint).strip().casefold(): canonical_checkpoint_settings(
                settings,
                settings.get("schema_version") if isinstance(settings, Mapping) else None,
            )
            for checkpoint, settings in training_settings_value.items()
        }
        if normalized_training_settings != required_checkpoint_settings:
            raise ValueError(
                "Calibration checkpoint coverage/settings do not exactly match the frozen training protocol"
            )
    required_checkpoint_settings_hash = checkpoint_settings_sha256(required_checkpoint_settings)
    inconsistent_identities = {
        checkpoint: sorted(signatures)
        for checkpoint, signatures in checkpoint_identity_signatures.items()
        if len(signatures) != 1
    }
    if inconsistent_identities:
        raise ValueError(
            "Calibration rows resolved a checkpoint name to different model/tokenizer identities: "
            + json.dumps(inconsistent_identities, ensure_ascii=False)
        )
    required_checkpoint_identities = {
        checkpoint: json.loads(next(iter(checkpoint_identity_signatures[checkpoint])))
        for checkpoint in sorted(input_checkpoints)
    }
    required_checkpoint_identities_hash = checkpoint_identities_sha256(required_checkpoint_identities)
    training_identities_value = corpus_audit.get("checkpoint_identities")
    if not isinstance(training_identities_value, Mapping) or not training_identities_value:
        raise ValueError(
            "Frozen white-box training artifact lacks immutable checkpoint model/tokenizer identities"
        )
    if isinstance(training_identities_value, Mapping) and training_identities_value:
        normalized_training_identities = {
            str(checkpoint).strip().casefold(): canonical_checkpoint_identity(identity, str(checkpoint).strip().casefold())
            for checkpoint, identity in training_identities_value.items()
        }
        if {
            name: identity["identity_sha256"] for name, identity in normalized_training_identities.items()
        } != {
            name: identity["identity_sha256"] for name, identity in required_checkpoint_identities.items()
        }:
            raise ValueError(
                "Calibration checkpoint model/tokenizer identities do not match the frozen training protocol"
            )

    scores: list[float] = []
    details = []
    expected_coverage = sorted(input_checkpoints)
    for index, sample_id in enumerate(sorted(expected, key=lambda key: expected[key]["set_id"]), 1):
        rows = [
            json.loads(zlib.decompress(payload).decode("utf-8"))
            for payload in by_sample.pop(sample_id)
        ]
        coverage = sorted(item["checkpoint"] for item in rows)
        if coverage != expected_coverage:
            raise ValueError(f"Checkpoint coverage mismatch for {sample_id}: {coverage}")
        interval_signatures = {item["interval_signature"] for item in rows}
        if None in interval_signatures or len(interval_signatures) != 1:
            raise ValueError(f"Candidate interval selection mismatch/missing for {sample_id}")
        selections = {
            json.dumps(
                item["candidate_interval_selection"],
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            for item in rows
        }
        settings = {
            json.dumps(item["settings"], sort_keys=True, separators=(",", ":"), allow_nan=False)
            for item in rows
        }
        if len(selections) != 1:
            raise ValueError(f"Full candidate interval selection differs across checkpoints: {sample_id}")
        if len(settings) != 1:
            raise ValueError(f"White-box result settings differ across checkpoints: {sample_id}")
        merged_selection = json.loads(next(iter(selections)))
        merged_settings = json.loads(next(iter(settings)))
        merged = {
            "status": "ok",
            "schema_version": next(iter(required_schemas)),
            "settings": merged_settings,
            "candidate_interval_selection": merged_selection,
            "checkpoints": [checkpoint for item in rows for checkpoint in item["checkpoints"]],
        }
        scored = model.score(merged, contribution_limit=1)
        aggregate = scored.get("aggregate")
        if scored.get("status") != "ok" or not isinstance(aggregate, Mapping):
            raise ValueError(f"Could not score white-box calibration sample: {sample_id}")
        score = float(aggregate["ranking_score"])
        scores.append(score)
        details.append(
            {
                "sample_id": sample_id,
                **expected[sample_id],
                "checkpoints": coverage,
                "candidate_interval_signature": next(iter(interval_signatures)),
                "score": score,
                "selected_windows": aggregate.get("selected_windows"),
                "total_windows": aggregate.get("total_window_count"),
            }
        )
        if index % 100 == 0 or index == len(expected):
            print(f"white-box calibration {index}/{len(expected)}", flush=True)

    thresholds = {
        "elevated_np_fpr_1pct_delta_5pct": _np_threshold(scores, 0.01, 0.05),
        "high_np_fpr_0_1pct_delta_5pct": _np_threshold(scores, 0.001, 0.05),
    }
    artifact["calibration"] = {
        "protocol": (
            "upper-tail split-conformal human null plus NP umbrella; label-free interval search, "
            "all checkpoint windows and top-k aggregation are included in each map score"
        ),
        "pre_calibration_model_sha256": pre_calibration_hash,
        "human_audio_manifest": str(args.human_audio_manifest),
        "human_audio_manifest_sha256": human_manifest_hash,
        "independence_unit": "unique BeatmapSetID",
        "required_checkpoints": expected_coverage,
        "required_checkpoint_settings": required_checkpoint_settings,
        "required_checkpoint_settings_sha256": required_checkpoint_settings_hash,
        "required_checkpoint_identities": required_checkpoint_identities,
        "required_checkpoint_identities_sha256": required_checkpoint_identities_hash,
        "required_search_protocol": required_search_protocol,
        "required_search_protocol_sha256": required_search_protocol_hash,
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
        "pre_calibration_model_sha256": pre_calibration_hash,
        "calibrated_model_sha256": _sha256(args.model),
        "human_audio_manifest": str(args.human_audio_manifest),
        "human_audio_manifest_sha256": human_manifest_hash,
        "maps": len(scores),
        "independent_sets": len({item["set_id"] for item in details}),
        "required_checkpoints": expected_coverage,
        "required_checkpoint_settings": required_checkpoint_settings,
        "required_checkpoint_settings_sha256": required_checkpoint_settings_hash,
        "required_checkpoint_identities": required_checkpoint_identities,
        "required_checkpoint_identities_sha256": required_checkpoint_identities_hash,
        "required_search_protocol": required_search_protocol,
        "required_search_protocol_sha256": required_search_protocol_hash,
        "inputs": input_audit,
        "exclusions": dict(exclusions),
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
