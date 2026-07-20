from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from osu_ai_detector.evaluation_freeze import (
    CRITICAL_SOURCE_ROLES,
    LEARNED_CHANNELS,
    PRODUCTION_MODEL_ROLES,
    FreezeError,
    build_payload,
    describe_checkpoint,
    write_freeze_once,
)
from osu_ai_detector.interval_selection import (
    DEFAULT_CONTENT_WINDOWS,
    DEFAULT_DENSE_DURATION_MS,
    DEFAULT_EDGE_DURATION_MS,
    DEFAULT_JOIN_GAP_MS,
    build_candidate_selection_policy,
)
from osu_ai_detector.whitebox import (
    SCHEMA_VERSION as WHITEBOX_RESULT_SCHEMA,
    SYMMETRIC_CONDITION_VIEW,
)
from osu_ai_detector.whitebox_protocol import (
    CANDIDATE_SELECTION_METHOD,
    CANDIDATE_SELECTION_SCHEMA_VERSION,
    INTERVAL_BINDING_POLICY,
    SEARCH_PROTOCOL_SCHEMA_VERSION,
    canonical_search_protocol,
    search_protocol_sha256,
)


def _role_paths(values: list[str], option: str) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise FreezeError(f"{option} requires ROLE=PATH, got {value!r}")
        role, raw_path = value.split("=", 1)
        role = role.strip()
        if not role or not raw_path.strip() or role in result:
            raise FreezeError(f"invalid or duplicate {option} value: {value!r}")
        result[role] = Path(raw_path).expanduser()
    return result


def _checkpoint(value: str) -> tuple[str, str, str, Path]:
    """Parse ``NAME=MODEL_ID@REVISION::SNAPSHOT_PATH``."""

    try:
        name, remainder = value.split("=", 1)
        remote, snapshot = remainder.split("::", 1)
        model_id, revision = remote.rsplit("@", 1)
    except ValueError as exc:
        raise FreezeError(
            "--whitebox-checkpoint requires NAME=MODEL_ID@REVISION::SNAPSHOT_PATH"
        ) from exc
    if not all(part.strip() for part in (name, model_id, revision, snapshot)):
        raise FreezeError(f"invalid --whitebox-checkpoint value: {value!r}")
    return name.strip(), model_id.strip(), revision.strip(), Path(snapshot).expanduser()


def _exact_roles(values: dict[str, Path], expected: set[str] | frozenset[str], option: str) -> None:
    if set(values) != set(expected):
        raise FreezeError(
            f"{option} roles must be exactly {sorted(expected)}; supplied={sorted(values)}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Atomically freeze every model, report, preregistration and evaluator identity before "
            "the final_test records are parsed or downloaded. Existing freezes are immutable."
        )
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--human-manifest", type=Path, required=True)
    parser.add_argument("--production-model", action="append", default=[], metavar="ROLE=PATH")
    parser.add_argument("--training-report", action="append", default=[], metavar="ROLE=PATH")
    parser.add_argument("--calibration-report", action="append", default=[], metavar="ROLE=PATH")
    parser.add_argument("--generated-heldout", action="append", default=[], metavar="ROLE=PATH")
    parser.add_argument("--incident-manifest", action="append", default=[], metavar="ROLE=PATH")
    parser.add_argument("--hard-negative-manifest", action="append", default=[], metavar="ROLE=PATH")
    parser.add_argument(
        "--lora-robustness-manifest",
        action="append",
        default=[],
        type=Path,
        help=(
            "Optional base-test-compatible input, but required for the production freeze: the "
            "four preregistration-bound official V30/V32 LoRA child manifests "
            "(repeat exactly four times)."
        ),
    )
    parser.add_argument("--critical-source", action="append", default=[], metavar="ROLE=PATH")
    parser.add_argument("--vendor-root", type=Path, default=ROOT / "vendor" / "Mapperatorinator")
    parser.add_argument(
        "--whitebox-checkpoint",
        action="append",
        default=[],
        metavar="NAME=MODEL_ID@REVISION::SNAPSHOT_PATH",
        help=(
            "Repeat for every checkpoint. REVISION must be an immutable 40/64-hex commit and the "
            "local snapshot tree is hashed without storing its machine-specific cache path."
        ),
    )
    parser.add_argument("--whitebox-precision", choices=("fp32", "bf16", "amp"), default="bf16")
    parser.add_argument("--whitebox-device", choices=("cpu", "cuda", "mps", "auto"), default="cuda")
    parser.add_argument("--windows-per-candidate-interval", type=int, default=1)
    parser.add_argument(
        "--whitebox-forward-batch-size",
        type=int,
        default=1,
        help=(
            "Frozen number of candidate audio windows evaluated per model forward. "
            "This is calibration-bound and never adapts silently after an OOM."
        ),
    )
    parser.add_argument(
        "--whitebox-checkpoint-workers",
        type=int,
        default=5,
        help=(
            "Frozen process-level checkpoint concurrency for the unified evaluator. "
            "It changes execution scheduling only, never the searched statistic."
        ),
    )
    parser.add_argument(
        "--whitebox-sample-shards-per-checkpoint",
        type=int,
        default=1,
        help=(
            "Frozen deterministic sample shards per checkpoint. This changes only "
            "execution scheduling; every sample/checkpoint result is merged back in "
            "the original order."
        ),
    )
    parser.add_argument(
        "--whitebox-max-parallel-workers",
        type=int,
        default=5,
        help=(
            "Frozen cap on simultaneous white-box shard processes across all "
            "checkpoints."
        ),
    )
    args = parser.parse_args()

    try:
        production = _role_paths(args.production_model, "--production-model")
        training = _role_paths(args.training_report, "--training-report")
        calibration = _role_paths(args.calibration_report, "--calibration-report")
        heldout = _role_paths(args.generated_heldout, "--generated-heldout")
        incidents = _role_paths(args.incident_manifest, "--incident-manifest")
        hard_negatives = _role_paths(args.hard_negative_manifest, "--hard-negative-manifest")
        sources = _role_paths(args.critical_source, "--critical-source")
        if len(args.lora_robustness_manifest) != 4:
            raise FreezeError(
                "production freeze requires --lora-robustness-manifest exactly four times"
            )
        _exact_roles(production, PRODUCTION_MODEL_ROLES, "--production-model")
        _exact_roles(training, LEARNED_CHANNELS, "--training-report")
        _exact_roles(calibration, LEARNED_CHANNELS, "--calibration-report")
        if not CRITICAL_SOURCE_ROLES.issubset(sources):
            raise FreezeError(
                "--critical-source is incomplete; missing="
                f"{sorted(CRITICAL_SOURCE_ROLES - set(sources))}"
            )
        if not heldout or not incidents or not hard_negatives:
            raise FreezeError(
                "at least one generated heldout, incident and hard-negative manifest is required"
            )

        checkpoint_rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        for value in args.whitebox_checkpoint:
            name, model_id, revision, snapshot = _checkpoint(value)
            if name in seen:
                raise FreezeError(f"duplicate white-box checkpoint: {name}")
            seen.add(name)
            checkpoint_rows.append(describe_checkpoint(name, model_id, revision, snapshot))
        if not checkpoint_rows:
            raise FreezeError("at least one --whitebox-checkpoint is required")
        if args.windows_per_candidate_interval < 1:
            raise FreezeError("--windows-per-candidate-interval must be positive")
        if args.whitebox_forward_batch_size < 1:
            raise FreezeError("--whitebox-forward-batch-size must be positive")
        if not 1 <= args.whitebox_checkpoint_workers <= 5:
            raise FreezeError("--whitebox-checkpoint-workers must be in [1, 5]")
        if not 1 <= args.whitebox_sample_shards_per_checkpoint <= 8:
            raise FreezeError(
                "--whitebox-sample-shards-per-checkpoint must be in [1, 8]"
            )
        if not 1 <= args.whitebox_max_parallel_workers <= 20:
            raise FreezeError("--whitebox-max-parallel-workers must be in [1, 20]")

        content_path = production["content"].resolve()
        from osu_ai_detector.evaluation_freeze import project_token, sha256_path

        project_token(ROOT, args.output)
        try:
            content_artifact = json.loads(content_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise FreezeError(f"cannot read content production model: {content_path}") from exc
        if not isinstance(content_artifact, dict):
            raise FreezeError("content production model must be a JSON object")
        raw_content_model_id = content_artifact.get("model_id")
        if not isinstance(raw_content_model_id, str):
            raise FreezeError("content production model model_id must be a string")
        content_model_id = raw_content_model_id.strip()
        if not content_model_id:
            raise FreezeError("content production model has no non-empty model_id")
        content_model_sha256 = sha256_path(content_path)
        selection_policy = build_candidate_selection_policy(
            args.windows_per_candidate_interval
        )
        search_protocol = canonical_search_protocol(
            {
                "schema_version": SEARCH_PROTOCOL_SCHEMA_VERSION,
                "candidate_interval_selection": {
                    "schema_version": CANDIDATE_SELECTION_SCHEMA_VERSION,
                    "method": CANDIDATE_SELECTION_METHOD,
                    "label_free": True,
                    "parameters": {
                        "content_windows": DEFAULT_CONTENT_WINDOWS,
                        "edge_duration_ms": DEFAULT_EDGE_DURATION_MS,
                        "dense_duration_ms": DEFAULT_DENSE_DURATION_MS,
                        "join_gap_ms": DEFAULT_JOIN_GAP_MS,
                    },
                    "selection_policy": selection_policy,
                    "content_model_id": content_model_id,
                    "content_model_sha256": content_model_sha256,
                },
                "execution": {
                    "result_schema_version": WHITEBOX_RESULT_SCHEMA,
                    "precision": args.whitebox_precision,
                    "attention_implementation": "sdpa",
                    "start_ms": None,
                    "end_ms": None,
                    "max_windows": None,
                    "windows_per_interval": args.windows_per_candidate_interval,
                    "forward_batch_size": args.whitebox_forward_batch_size,
                    "interval_binding_policy": INTERVAL_BINDING_POLICY,
                },
            }
        )
        extraction = {
            "checkpoints": sorted(seen),
            "precision": args.whitebox_precision,
            "device": args.whitebox_device,
            "temperature": 0.9,
            "top_p": 0.9,
            "attention_implementation": "sdpa",
            "seed": 1337,
            "result_schema_version": WHITEBOX_RESULT_SCHEMA,
            "condition_view": SYMMETRIC_CONDITION_VIEW,
            "windows_per_candidate_interval": args.windows_per_candidate_interval,
            "forward_batch_size": args.whitebox_forward_batch_size,
            "checkpoint_workers": args.whitebox_checkpoint_workers,
            "sample_shards_per_checkpoint": (
                args.whitebox_sample_shards_per_checkpoint
            ),
            "max_parallel_whitebox_workers": args.whitebox_max_parallel_workers,
            "label_free_interval_selection": True,
            "selection_method": CANDIDATE_SELECTION_METHOD,
            "content_model_id": content_model_id,
            "content_model_sha256": content_model_sha256,
            "required_search_protocol": search_protocol,
            "required_search_protocol_sha256": search_protocol_sha256(search_protocol),
            "include_token_details": False,
            "max_windows_public": None,
        }
        payload = build_payload(
            root=ROOT,
            production_models=production,
            training_reports=training,
            calibration_reports=calibration,
            human_manifest=args.human_manifest,
            generated_heldout_manifests=heldout,
            incident_manifests=incidents,
            hard_negative_manifests=hard_negatives,
            critical_sources=sources,
            vendor_root=args.vendor_root,
            checkpoints=checkpoint_rows,
            whitebox_extraction=extraction,
            lora_robustness_manifests=args.lora_robustness_manifest,
            production_profile=True,
        )
        envelope = write_freeze_once(args.output, payload)
    except FreezeError as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {
                "freeze": str(args.output.resolve()),
                "payload_sha256": envelope["payload_sha256"],
                "expected_final_maps": 3000,
                "human_manifest_parsed": False,
                "immutable": True,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
