from __future__ import annotations

"""One-shot, hash-bound evaluation of the complete frozen detector.

This is intentionally a single frozen source file.  The blind-human gate
therefore covers the orchestration, cohort rules, statistics and report
selection together; changing any of them invalidates the freeze.

The command has two explicit steps:

``authorize``
    Verify the complete freeze and hash the final audio manifest as opaque
    bytes.  It never parses a final record.  A caller must provide the exact
    acknowledgement phrase and a fresh 256-bit nonce.

``run``
    Validate and evaluate every generated/public/hard-negative cohort first,
    publish an immutable external-phase receipt, re-verify the freeze, and
    atomically consume the authorization immediately before opening the final
    manifest.  A consumed but incomplete run cannot be repeated.  A completed
    run is only re-verified; final data is not opened a second time.

Map-only and audio/deep conclusions are always separate.  No OR statistic is
computed because such a statistic has not itself been calibrated.
"""

import argparse
import concurrent.futures
import contextlib
import csv
import dataclasses
import gc
import gzip
import hashlib
import io
import json
import math
import multiprocessing
import os
import random
import re
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from osu_ai_detector.detector import Detector, DetectorConfig, Verdict  # noqa: E402
from osu_ai_detector.evaluation_freeze import (  # noqa: E402
    FINAL_SPLIT,
    FreezeError,
    canonical_json_bytes,
    frozen_role,
    project_token,
    resolve_project_token,
    sha256_path,
    validate_final_audio_manifest,
    validate_lora_robustness_manifest,
    verify_final_audio_manifest_seal,
    verify_freeze,
)
from osu_ai_detector.interval_selection import (  # noqa: E402
    build_bound_candidate_selection,
)
from osu_ai_detector.parser import parse_beatmap  # noqa: E402
from osu_ai_detector.whitebox import (  # noqa: E402
    SCHEMA_VERSION as WHITEBOX_RESULT_SCHEMA,
    WhiteboxCheckpoint,
    WhiteboxEngine,
    WhiteboxOptions,
)
from osu_ai_detector.whitebox_model import (  # noqa: E402
    WhiteboxDiscriminator,
    canonical_checkpoint_identity,
)
from osu_ai_detector.whitebox_protocol import (  # noqa: E402
    canonical_search_protocol,
    derive_search_protocol,
    search_protocol_sha256,
)


AUTHORIZATION_SCHEMA = "osu-ai-detector.final-evaluation-authorization/v1"
CLAIM_SCHEMA = "osu-ai-detector.final-evaluation-claim/v1"
EXTERNAL_RECEIPT_SCHEMA = "osu-ai-detector.external-evaluation-receipt/v1"
REPORT_SCHEMA = "osu-ai-detector.frozen-system-evaluation/v1"
COMPLETION_SEAL_SCHEMA = "osu-ai-detector.frozen-evaluation-completion/v1"
PHASE_CHECKPOINT_SCHEMA = "osu-ai-detector.evaluation-phase-checkpoint/v1"
WHITEBOX_SHARD_SEAL_SCHEMA = "osu-ai-detector.whitebox-evaluation-shard/v1"
AUTHORIZATION_PHRASE = "I AUTHORIZE ONE-SHOT FINAL HUMAN EVALUATION"
CHANNELS = (
    "map_only_complete",
    "content",
    "forensic",
    "fusion",
    "whitebox",
    "deep_fusion",
)
LEARNED_BLIND_CHANNELS = (
    "map_only_blind_learned",
    "content",
    "forensic",
    "fusion",
    "whitebox",
    "deep_fusion",
)
HEX64 = re.compile(r"^[0-9a-f]{64}$")
SAFE_SPLITS = frozenset({"test", "heldout", "generated_holdout", "blind_test"})
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_CONFIDENCE = 0.95
WHITEBOX_EVIDENCE_RETENTION_SCHEMA = (
    "osu-ai-detector.whitebox-evaluation-evidence/v1"
)

# Canonical names emitted by make_paired_v3_stress_variants.py.  Every family
# requested by the preregistered protocol must be present before final unlock.
REQUIRED_STRESS_VARIANTS = frozenset(
    {
        "identity_stripped_no_bom",
        "editor_reserialized",
        "coordinates_edited_30pct",
        "coordinates_edited_70pct",
        "coordinate_time_hitsound_edit",
        "global_reflection",
        "partial_splice_8s",
        "partial_splice_16s",
        "partial_splice_32s",
        "partial_splice_8s_edited",
        "partial_splice_16s_edited",
        "partial_splice_32s_edited",
    }
)
STRESS_ALIASES = {
    "identity_stripped": "identity_stripped_no_bom",
    "identity_strip": "identity_stripped_no_bom",
    "editor_reserialize": "editor_reserialized",
    "coordinate_edit_30pct": "coordinates_edited_30pct",
    "coordinate_edit_70pct": "coordinates_edited_70pct",
    "time_hitsound_edit": "coordinate_time_hitsound_edit",
    "reflection": "global_reflection",
    "global_reflect_x": "global_reflection",
}


@dataclasses.dataclass(frozen=True)
class SampleSpec:
    sample_id: str
    cohort: str
    set_id: int
    chart_path: Path
    chart_sha256: str
    beatmap_id: int | None = None
    audio_path: Path | None = None
    audio_sha256: str | None = None
    start_ms: int | None = None
    end_ms: int | None = None
    creator: str | None = None
    generator_version: str | None = None
    checkpoint_revision: str | None = None
    source_revision: str | None = None
    difficulty: str | None = None
    seed: int | None = None
    variant: str | None = None
    label: str | None = None
    confidence: str | None = None
    revision_verdict: str | None = None
    source_manifest_role: str | None = None
    source_manifest_sha256: str | None = None
    case_id: str | None = None
    parent_sha256: str | None = None
    source_chart_sha256: str | None = None
    adapter_name: str | None = None
    adapter_repository: str | None = None
    adapter_revision: str | None = None
    adapter_weight_sha256: str | None = None
    base_model_repository: str | None = None
    base_model_revision: str | None = None
    generator_commit: str | None = None
    generator_config: str | None = None
    never_fit: bool = False


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _canonical_envelope(schema: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    body = dict(payload)
    return {
        "schema": schema,
        "payload_sha256": _sha256_bytes(canonical_json_bytes(body)),
        "payload": body,
    }


def _canonical_file_bytes(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    ).encode("utf-8") + b"\n"


def _write_once(path: Path, data: bytes, description: str) -> bool:
    """Atomically publish immutable bytes; return True only for creation."""

    destination = path.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if not destination.is_file() or destination.read_bytes() != data:
            raise FreezeError(f"refusing to replace a different {description}: {destination}")
        return False
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, destination)
            created = True
        except FileExistsError:
            if destination.read_bytes() != data:
                raise FreezeError(f"a different {description} was concurrently created")
            created = False
        except OSError as exc:
            raise FreezeError(
                f"cannot atomically publish {description} on this filesystem: {destination}"
            ) from exc
        return created
    finally:
        temporary.unlink(missing_ok=True)


def _write_json_once(path: Path, value: Mapping[str, Any], description: str) -> bool:
    return _write_once(path, _canonical_file_bytes(value), description)


def _load_canonical_envelope(path: Path, schema: str, description: str) -> dict[str, Any]:
    if not path.is_file():
        raise FreezeError(f"{description} is required and missing: {path}")
    try:
        raw = path.read_bytes()
        value = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise FreezeError(f"cannot read {description}: {path}") from exc
    if not isinstance(value, Mapping) or value.get("schema") != schema:
        raise FreezeError(f"unsupported {description} schema")
    payload = value.get("payload")
    if not isinstance(payload, Mapping):
        raise FreezeError(f"{description} payload is not a JSON object")
    claimed = str(value.get("payload_sha256") or "").casefold()
    observed = _sha256_bytes(canonical_json_bytes(payload))
    if not HEX64.fullmatch(claimed) or claimed != observed:
        raise FreezeError(f"{description} payload digest does not match")
    if raw != _canonical_file_bytes(value):
        raise FreezeError(f"{description} is not in canonical immutable encoding")
    return dict(value)


def _file_descriptor(root: Path, path: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    token = project_token(root, resolved)
    if not resolved.is_file():
        raise FreezeError(f"evaluation input is missing: {token}")
    return {
        "token": token,
        "bytes": resolved.stat().st_size,
        "sha256": sha256_path(resolved),
    }


def _verify_descriptor(root: Path, descriptor: Mapping[str, Any]) -> Path:
    path = resolve_project_token(root, str(descriptor.get("token") or ""))
    expected = str(descriptor.get("sha256") or "").casefold()
    try:
        size = int(descriptor.get("bytes"))
    except (TypeError, ValueError) as exc:
        raise FreezeError("evaluation input has an invalid byte count") from exc
    if (
        not path.is_file()
        or not HEX64.fullmatch(expected)
        or path.stat().st_size != size
        or sha256_path(path) != expected
    ):
        raise FreezeError(f"authorized evaluation input changed: {descriptor.get('token')}")
    return path


def _checkpoint_paths(values: Sequence[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise FreezeError(f"--checkpoint-snapshot requires NAME=PATH, got {value!r}")
        name, raw = value.split("=", 1)
        name = name.strip()
        if not name or not raw.strip() or name in result:
            raise FreezeError(f"invalid or duplicate checkpoint snapshot: {value!r}")
        result[name] = Path(raw).expanduser().resolve()
    if not result:
        raise FreezeError("at least one --checkpoint-snapshot is required")
    return result


def global_claim_path(root: Path, freeze_payload_sha256: str) -> Path:
    """One claim namespace per payload, independent of freeze/output spelling."""

    digest = str(freeze_payload_sha256).casefold()
    if not HEX64.fullmatch(digest):
        raise FreezeError("cannot derive one-shot claim path from an invalid freeze payload SHA")
    path = root.resolve() / "artifacts" / ".evaluation_claims" / (
        digest + ".final-evaluation.claim.json"
    )
    project_token(root, path)
    return path


def require_production_lora_profile(gate: Mapping[str, Any]) -> None:
    payload = gate.get("payload")
    if not isinstance(payload, Mapping):
        raise FreezeError("verified production freeze payload is absent")
    protocol = payload.get("protocol")
    artifacts = payload.get("artifacts")
    if (
        not isinstance(protocol, Mapping)
        or protocol.get("external_robustness_profile")
        != "production_required_4x20_lora"
        or not isinstance(artifacts, Mapping)
    ):
        raise FreezeError(
            "final evaluation requires the production 4×20 LoRA robustness profile"
        )
    manifests = artifacts.get("lora_robustness_manifests")
    if not isinstance(manifests, list) or len(manifests) != 4:
        raise FreezeError("final evaluation requires all four frozen LoRA child manifests")
    roles = {
        str(row.get("role") or "")
        for row in manifests
        if isinstance(row, Mapping)
    }
    if roles != {f"lora_robustness_child_{index}" for index in range(1, 5)}:
        raise FreezeError("final evaluation LoRA child roles are incomplete")


def create_authorization(
    *,
    root: Path,
    freeze_path: Path,
    checkpoint_snapshots: Mapping[str, Path],
    final_audio_manifest: Path,
    output_dir: Path,
    authorization_path: Path,
    nonce: str,
    acknowledgement: str,
    evaluator_path: Path | None = None,
) -> dict[str, Any]:
    """Create the explicit authorization without parsing a final record."""

    root = root.resolve()
    evaluator = (evaluator_path or Path(__file__)).resolve()
    if acknowledgement != AUTHORIZATION_PHRASE:
        raise FreezeError("the exact one-shot acknowledgement phrase is required")
    normalized_nonce = str(nonce).strip().casefold()
    if not HEX64.fullmatch(normalized_nonce):
        raise FreezeError("authorization nonce must be exactly 64 hexadecimal characters")
    gate = verify_freeze(
        freeze_path,
        root=root,
        consumer_role="final_evaluator",
        consumer_path=evaluator,
        checkpoint_snapshots=checkpoint_snapshots,
        require_checkpoint_snapshots=True,
    )
    require_production_lora_profile(gate)
    if global_claim_path(root, gate["payload_sha256"]).exists():
        raise FreezeError("this freeze already has a consumed final-evaluation claim")
    verify_final_audio_manifest_seal(final_audio_manifest, root=root, gate=gate)
    manifest_descriptor = _file_descriptor(root, final_audio_manifest)
    seal_path = final_audio_manifest.with_suffix(final_audio_manifest.suffix + ".seal.json")
    seal_descriptor = _file_descriptor(root, seal_path)
    output = output_dir.expanduser().resolve()
    project_token(root, output)
    authorization = authorization_path.expanduser().resolve()
    project_token(root, authorization)
    try:
        authorization.relative_to(output)
    except ValueError:
        pass
    else:
        raise FreezeError("authorization file must be outside the evaluation output directory")
    payload = {
        "action": "evaluate_final_human_once_after_external_cohorts",
        "acknowledgement": "accepted_exact_phrase",
        "nonce": normalized_nonce,
        "freeze_token": project_token(root, freeze_path),
        "freeze_payload_sha256": gate["payload_sha256"],
        "freeze_file_sha256": gate["freeze_file_sha256"],
        "evaluator": dict(
            frozen_role(gate["payload"], "critical_sources", "final_evaluator")
        ),
        "final_audio_manifest": manifest_descriptor,
        "final_audio_manifest_seal": seal_descriptor,
        "output_directory": project_token(root, output),
        "one_shot": True,
        "external_first": True,
        "threshold_or_policy_changes_forbidden": True,
        "map_deep_or_policy": "forbidden_unless_separately_calibrated_and_refrozen",
    }
    envelope = _canonical_envelope(AUTHORIZATION_SCHEMA, payload)
    _write_json_once(authorization, envelope, "final-evaluation authorization")
    return envelope


def verify_authorization(
    *,
    root: Path,
    freeze_path: Path,
    authorization_path: Path,
    gate: Mapping[str, Any],
    final_audio_manifest: Path,
    output_dir: Path,
) -> dict[str, Any]:
    envelope = _load_canonical_envelope(
        authorization_path, AUTHORIZATION_SCHEMA, "final-evaluation authorization"
    )
    payload = envelope["payload"]
    if not isinstance(payload, Mapping):
        raise FreezeError("final-evaluation authorization payload is not an object")
    expected = {
        "freeze_token": project_token(root, freeze_path),
        "freeze_payload_sha256": gate.get("payload_sha256"),
        "freeze_file_sha256": gate.get("freeze_file_sha256"),
        "output_directory": project_token(root, output_dir.resolve()),
    }
    for field, value in expected.items():
        if payload.get(field) != value:
            raise FreezeError(f"authorization does not match this evaluation: {field}")
    if (
        payload.get("action") != "evaluate_final_human_once_after_external_cohorts"
        or payload.get("acknowledgement") != "accepted_exact_phrase"
        or payload.get("one_shot") is not True
        or payload.get("external_first") is not True
        or payload.get("threshold_or_policy_changes_forbidden") is not True
    ):
        raise FreezeError("authorization lacks the required one-shot assertions")
    if not HEX64.fullmatch(str(payload.get("nonce") or "").casefold()):
        raise FreezeError("authorization nonce is malformed")
    evaluator = frozen_role(gate["payload"], "critical_sources", "final_evaluator")
    if canonical_json_bytes(payload.get("evaluator")) != canonical_json_bytes(evaluator):
        raise FreezeError("authorization is bound to a different evaluator")
    manifest = _verify_descriptor(root, payload.get("final_audio_manifest") or {})
    seal = _verify_descriptor(root, payload.get("final_audio_manifest_seal") or {})
    if manifest != final_audio_manifest.resolve():
        raise FreezeError("authorization is bound to a different final audio manifest")
    expected_seal = final_audio_manifest.with_suffix(final_audio_manifest.suffix + ".seal.json").resolve()
    if seal != expected_seal:
        raise FreezeError("authorization is bound to a different final audio seal")
    # This validates only canonical seal metadata and opaque manifest bytes;
    # no final record is parsed before explicit consumption.
    verify_final_audio_manifest_seal(final_audio_manifest, root=root, gate=gate)
    return envelope


def _resolve_inside(root: Path, raw: Any, *, field: str) -> Path:
    if not isinstance(raw, (str, Path)) or not str(raw).strip():
        raise FreezeError(f"missing path field: {field}")
    value = str(raw)
    if value.startswith("project://"):
        return resolve_project_token(root, value)
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.expanduser().resolve()
    project_token(root, resolved)
    return resolved


def _exact_sha(path: Path, claimed: Any, *, label: str) -> str:
    expected = str(claimed or "").casefold()
    if not HEX64.fullmatch(expected):
        raise FreezeError(f"{label} lacks an exact SHA-256")
    if not path.is_file() or sha256_path(path) != expected:
        raise FreezeError(f"{label} is missing or revision-mismatched: {path}")
    return expected


def _exact_md5(path: Path, claimed: Any, *, label: str) -> str:
    expected = str(claimed or "").casefold()
    if not re.fullmatch(r"[0-9a-f]{32}", expected):
        raise FreezeError(f"{label} lacks an exact osu! revision MD5")
    digest = hashlib.md5()  # nosec B324 - osu! revision checksum convention
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise FreezeError(f"{label} MD5 revision changed: {path}")
    return expected


def _read_frozen_json(root: Path, descriptor: Mapping[str, Any], category: str) -> tuple[Path, Any]:
    path = _verify_descriptor(root, descriptor)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise FreezeError(f"cannot parse frozen {category}: {path}") from exc
    if not isinstance(value, Mapping):
        raise FreezeError(f"frozen {category} is not a JSON object: {path}")
    return path, value


def _manifest_rows(value: Mapping[str, Any], *, label: str) -> list[Mapping[str, Any]]:
    rows = value.get("records")
    if not isinstance(rows, list) or not rows:
        raise FreezeError(f"{label} has no non-empty records list")
    if any(not isinstance(row, Mapping) for row in rows):
        raise FreezeError(f"{label} contains a non-object record")
    return list(rows)


def _safe_split(value: Mapping[str, Any], row: Mapping[str, Any], *, label: str) -> str:
    split = str(row.get("source_split") or row.get("split") or value.get("split") or "").casefold()
    if split == FINAL_SPLIT or "final" in split:
        raise FreezeError(f"final-test leakage into external cohort: {label}")
    if split not in SAFE_SPLITS:
        raise FreezeError(f"external cohort is not a preregistered heldout/test split: {label}={split!r}")
    return split


def _interval(row: Mapping[str, Any]) -> tuple[int | None, int | None]:
    raw = row.get("range_ms") or row.get("interval_ms")
    if raw is None:
        return None, None
    if (
        not isinstance(raw, Sequence)
        or isinstance(raw, (str, bytes))
        or len(raw) != 2
    ):
        raise FreezeError("evaluation interval must be [start_ms, end_ms]")
    try:
        start, end = int(raw[0]), int(raw[1])
    except (TypeError, ValueError) as exc:
        raise FreezeError("evaluation interval contains invalid integers") from exc
    if start < 0 or start >= end:
        raise FreezeError("evaluation interval must satisfy 0 <= start < end")
    return start, end


def _bound_audio(root: Path, value: Mapping[str, Any], *, label: str) -> tuple[Path | None, str | None]:
    """Use external audio only when its exact bytes were frozen in the manifest."""

    nested = value.get("audio")
    if isinstance(nested, Mapping):
        raw_path = nested.get("path")
        raw_sha = nested.get("sha256")
        raw_bytes = nested.get("bytes")
    else:
        raw_path = value.get("audio_path", nested)
        raw_sha = value.get("audio_sha256")
        raw_bytes = value.get("audio_bytes")
    if raw_path is None and raw_sha is None:
        return None, None
    if raw_path is None or raw_sha is None:
        raise FreezeError(f"{label} has a partial/unbound audio descriptor")
    audio = _resolve_inside(root, raw_path, field=f"{label}.audio")
    audio_sha = _exact_sha(audio, raw_sha, label=f"{label} audio")
    if raw_bytes is not None and int(raw_bytes) != audio.stat().st_size:
        raise FreezeError(f"{label} audio byte count changed")
    return audio, audio_sha


def _canonical_variant(value: Any) -> str:
    name = str(value or "").strip().casefold()
    return STRESS_ALIASES.get(name, name)


def _load_generation_manifest(
    root: Path,
    role: str,
    descriptor: Mapping[str, Any],
    path: Path,
    value: Mapping[str, Any],
) -> list[SampleSpec]:
    rows = _manifest_rows(value, label=f"generated heldout {role}")
    generator = str(
        value.get("corpus_variant") or value.get("config") or value.get("model_path") or role
    )
    result: list[SampleSpec] = []
    for index, row in enumerate(rows):
        _safe_split(value, row, label=f"{role}[{index}]")
        if row.get("status") not in {"generated", "cached"}:
            raise FreezeError(f"generated heldout row is incomplete: {role}[{index}]")
        try:
            set_id = int(row["set_id"])
            seed = int(row["seed"])
            difficulty = str(row["difficulty"])
        except (KeyError, TypeError, ValueError) as exc:
            raise FreezeError(f"generated heldout identity is incomplete: {role}[{index}]") from exc
        if set_id <= 0:
            raise FreezeError("generated heldout set IDs must be positive")
        chart = _resolve_inside(root, row.get("output"), field="generated.output")
        chart_sha = _exact_sha(chart, row.get("output_sha256"), label="generated chart")
        audio = _resolve_inside(root, row.get("audio"), field="generated.audio")
        audio_sha = _exact_sha(audio, row.get("audio_sha256"), label="generated audio")
        reference = _resolve_inside(root, row.get("reference"), field="generated.reference")
        reference_sha = _exact_sha(
            reference, row.get("reference_sha256"), label="generated source/reference chart"
        )
        start, end = _interval(row)
        version = str(row.get("config") or generator)
        source_revision = str(
            row.get("source_revision")
            or value.get("source_revision")
            or value.get("model_revision")
            or "unknown"
        )
        result.append(
            SampleSpec(
                sample_id=f"generated:{role}:{set_id}:{seed}:{chart_sha[:16]}",
                cohort="generated_holdout",
                set_id=set_id,
                chart_path=chart,
                chart_sha256=chart_sha,
                audio_path=audio,
                audio_sha256=audio_sha,
                start_ms=start,
                end_ms=end,
                generator_version=version,
                checkpoint_revision=str(
                    row.get("model_revision")
                    or value.get("model_revision")
                    or row.get("model_path")
                    or value.get("model_path")
                    or "unknown"
                ),
                source_revision=source_revision,
                difficulty=difficulty,
                seed=seed,
                label="generated",
                source_manifest_role=role,
                source_manifest_sha256=str(descriptor["sha256"]),
                source_chart_sha256=reference_sha,
            )
        )
    return result


def _load_stress_manifest(
    root: Path,
    role: str,
    descriptor: Mapping[str, Any],
    path: Path,
    value: Mapping[str, Any],
) -> list[SampleSpec]:
    rows = _manifest_rows(value, label=f"stress heldout {role}")
    parent_raw = value.get("parent_generation_manifest")
    parent_sha = str(value.get("parent_generation_manifest_sha256") or "").casefold()
    if parent_raw is None or not HEX64.fullmatch(parent_sha):
        raise FreezeError(f"stress manifest lacks an exact parent binding: {role}")
    parent_path = _resolve_inside(root, parent_raw, field="parent_generation_manifest")
    _exact_sha(parent_path, parent_sha, label="stress parent generation manifest")
    try:
        parent = json.loads(parent_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise FreezeError(f"cannot parse stress parent manifest: {parent_path}") from exc
    if not isinstance(parent, Mapping):
        raise FreezeError("stress parent generation manifest is not an object")
    parent_records: dict[tuple[int, int], Mapping[str, Any]] = {}
    for row in _manifest_rows(parent, label=f"stress parent {role}"):
        if row.get("status") not in {"generated", "cached"}:
            continue
        key = (int(row["set_id"]), int(row["seed"]))
        if key in parent_records:
            raise FreezeError(f"duplicate set/seed in stress parent: {key}")
        parent_records[key] = row
    result: list[SampleSpec] = []
    for index, row in enumerate(rows):
        _safe_split(value, row, label=f"{role}[{index}]")
        try:
            set_id, seed = int(row["set_id"]), int(row["seed"])
        except (KeyError, TypeError, ValueError) as exc:
            raise FreezeError(f"stress row identity is incomplete: {role}[{index}]") from exc
        parent_row = parent_records.get((set_id, seed))
        if parent_row is None:
            raise FreezeError(f"stress row has no exact set/seed parent: {role}[{index}]")
        source_sha = str(row.get("source_sha256") or "").casefold()
        if source_sha != str(parent_row.get("output_sha256") or "").casefold():
            raise FreezeError(f"stress source hash disagrees with parent: {role}[{index}]")
        source = _resolve_inside(root, row.get("source"), field="stress.source")
        _exact_sha(source, source_sha, label="stress source chart")
        chart = _resolve_inside(root, row.get("output"), field="stress.output")
        chart_sha = _exact_sha(chart, row.get("output_sha256"), label="stress chart")
        audio = _resolve_inside(root, parent_row.get("audio"), field="stress parent audio")
        audio_sha = _exact_sha(audio, parent_row.get("audio_sha256"), label="stress audio")
        reference = _resolve_inside(
            root, parent_row.get("reference"), field="stress parent reference"
        )
        reference_sha = _exact_sha(
            reference,
            parent_row.get("reference_sha256"),
            label="stress parent source/reference chart",
        )
        variant = _canonical_variant(row.get("variant"))
        if not variant:
            raise FreezeError(f"stress row lacks a variant: {role}[{index}]")
        start, end = _interval(row if row.get("interval_ms") else parent_row)
        generator = str(
            row.get("generator")
            or parent.get("corpus_variant")
            or parent.get("config")
            or "unknown"
        )
        result.append(
            SampleSpec(
                sample_id=f"stress:{role}:{variant}:{set_id}:{seed}:{chart_sha[:16]}",
                cohort="stress_variant",
                set_id=set_id,
                chart_path=chart,
                chart_sha256=chart_sha,
                audio_path=audio,
                audio_sha256=audio_sha,
                start_ms=start,
                end_ms=end,
                generator_version=generator,
                checkpoint_revision=str(
                    parent_row.get("model_revision")
                    or parent.get("model_revision")
                    or parent_row.get("model_path")
                    or parent.get("model_path")
                    or "unknown"
                ),
                source_revision=str(parent.get("source_revision") or parent.get("model_revision") or "unknown"),
                difficulty=str(parent_row.get("difficulty") or "unknown"),
                seed=seed,
                variant=variant,
                label="generated_stress",
                source_manifest_role=role,
                source_manifest_sha256=str(descriptor["sha256"]),
                parent_sha256=parent_sha,
                source_chart_sha256=reference_sha,
            )
        )
    return result


def _local_public_chart(root: Path, local: Mapping[str, Any]) -> tuple[Path, str, Path | None, str | None]:
    chart = _resolve_inside(root, local.get("path"), field="incident.local.path")
    chart_sha = _exact_sha(chart, local.get("sha256"), label="public incident chart")
    _exact_md5(chart, local.get("md5"), label="public incident chart")
    try:
        expected_bytes = int(local.get("bytes"))
    except (TypeError, ValueError) as exc:
        raise FreezeError("public incident chart has no valid byte count") from exc
    if chart.stat().st_size != expected_bytes:
        raise FreezeError("public incident chart byte count changed")
    audio, audio_sha = _bound_audio(root, local, label="public incident")
    # A frozen all_paths member may be used only as a byte-identical transport
    # of the chart.  Adjacent, unlisted audio is deliberately ignored.
    for raw in local.get("all_paths") or []:
        candidate = _resolve_inside(root, raw, field="incident.local.all_paths")
        if candidate.is_file() and sha256_path(candidate) == chart_sha:
            chart = candidate
            break
    return chart, chart_sha, audio, audio_sha


def _load_incident_manifest(
    root: Path,
    role: str,
    descriptor: Mapping[str, Any],
    value: Mapping[str, Any],
) -> tuple[list[SampleSpec], list[dict[str, Any]], list[dict[str, Any]]]:
    rows = value.get("rows")
    if not isinstance(rows, list) or not rows:
        raise FreezeError(f"incident manifest has no rows: {role}")
    specs: list[SampleSpec] = []
    missing: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for index, raw in enumerate(rows):
        if not isinstance(raw, Mapping):
            raise FreezeError(f"incident manifest contains a non-object: {role}[{index}]")
        try:
            set_id, beatmap_id = int(raw["beatmapset_id"]), int(raw["beatmap_id"])
        except (KeyError, TypeError, ValueError) as exc:
            raise FreezeError(f"incident row has invalid IDs: {role}[{index}]") from exc
        label = str(raw.get("label") or "unknown")
        verdict = str(raw.get("revision_verdict") or "")
        local = raw.get("local")
        base = {
            "source_manifest_role": role,
            "set_id": set_id,
            "beatmap_id": beatmap_id,
            "label": label,
            "revision_verdict": verdict,
            "event_date": raw.get("event_date"),
            "reason": raw.get("reason"),
        }
        if label == "missing_reported_positive" or verdict == "reported_positive_revision_missing":
            # This row is deliberately never replaced with the currently
            # available revision, even if another row has the same identity.
            missing.append(base | {"status": "reported_revision_missing_not_substituted"})
            continue
        pinned = verdict in {
            "checksum_matched_pre_incident_revision",
            "local_revision_pinned_but_upstream_missing",
        }
        replacement = label == "replaced_revision" or "replacement" in verdict
        if label == "verified_positive" and pinned:
            cohort = "public_exact_positive"
        elif label == "set_level_candidate" and pinned:
            cohort = "public_set_candidate"
        elif replacement:
            cohort = "replacement_revision"
        else:
            excluded.append(base | {"status": "not_an_evaluation_label"})
            continue
        if not isinstance(local, Mapping):
            raise FreezeError(f"scored incident row lacks exact local evidence: {role}[{index}]")
        chart, chart_sha, audio, audio_sha = _local_public_chart(root, local)
        if int(local.get("beatmapset_id", set_id)) != set_id or int(
            local.get("beatmap_id", beatmap_id)
        ) != beatmap_id:
            raise FreezeError("incident local identity differs from its audit row")
        specs.append(
            SampleSpec(
                sample_id=f"public:{cohort}:{set_id}:{beatmap_id}:{chart_sha[:16]}",
                cohort=cohort,
                set_id=set_id,
                beatmap_id=beatmap_id,
                chart_path=chart,
                chart_sha256=chart_sha,
                audio_path=audio,
                audio_sha256=audio_sha,
                label=label,
                confidence=str(raw.get("confidence") or ""),
                revision_verdict=verdict,
                source_manifest_role=role,
                source_manifest_sha256=str(descriptor["sha256"]),
            )
        )
    return specs, missing, excluded


def _load_hard_negative_manifest(
    root: Path,
    role: str,
    descriptor: Mapping[str, Any],
    value: Mapping[str, Any],
) -> tuple[list[SampleSpec], list[dict[str, Any]]]:
    cases = value.get("cases")
    if not isinstance(cases, list) or not cases:
        raise FreezeError(f"hard-negative manifest has no cases: {role}")
    result: list[SampleSpec] = []
    excluded: list[dict[str, Any]] = []
    for case in cases:
        if not isinstance(case, Mapping):
            raise FreezeError("hard-negative manifest contains a non-object case")
        case_id = str(case.get("case_id") or "").strip()
        try:
            set_id = int(case["beatmapset_id"])
        except (KeyError, TypeError, ValueError) as exc:
            raise FreezeError("hard-negative case has an invalid set ID") from exc
        revisions = case.get("revisions")
        if not case_id or not isinstance(revisions, list) or not revisions:
            raise FreezeError("hard-negative case is incomplete")
        for revision in revisions:
            if not isinstance(revision, Mapping):
                raise FreezeError("hard-negative revision is not an object")
            if revision.get("label") != "verified_human_hard_negative":
                excluded.append(
                    {
                        "case_id": case_id,
                        "set_id": set_id,
                        "beatmap_id": revision.get("beatmap_id"),
                        "label": revision.get("label"),
                        "status": "not_a_verified_human_negative",
                    }
                )
                continue
            try:
                beatmap_id = int(revision["beatmap_id"])
            except (KeyError, TypeError, ValueError) as exc:
                raise FreezeError("hard-negative revision has an invalid BeatmapID") from exc
            chart = _resolve_inside(root, revision.get("path"), field="hard_negative.path")
            chart_sha = _exact_sha(chart, revision.get("sha256"), label="hard-negative chart")
            _exact_md5(chart, revision.get("md5"), label="hard-negative chart")
            if int(revision.get("bytes", -1)) != chart.stat().st_size:
                raise FreezeError("hard-negative chart byte count changed")
            audio, audio_sha = _bound_audio(root, revision, label="hard-negative")
            result.append(
                SampleSpec(
                    sample_id=f"hard-negative:{case_id}:{beatmap_id}:{chart_sha[:16]}",
                    cohort="verified_human_hard_negative",
                    set_id=set_id,
                    beatmap_id=beatmap_id,
                    chart_path=chart,
                    chart_sha256=chart_sha,
                    audio_path=audio,
                    audio_sha256=audio_sha,
                    label="verified_human_hard_negative",
                    source_manifest_role=role,
                    source_manifest_sha256=str(descriptor["sha256"]),
                    case_id=case_id,
                )
            )
    if not result:
        raise FreezeError("hard-negative manifests contain no verified human revisions")
    return result, excluded


def _load_lora_robustness_manifest(
    root: Path, descriptors: Sequence[Mapping[str, Any]]
) -> tuple[list[SampleSpec], dict[str, Any]]:
    verified = validate_lora_robustness_manifest(root, descriptors)
    manifest_set_sha256 = _sha256_bytes(canonical_json_bytes(list(descriptors)))
    specs: list[SampleSpec] = []
    for row in verified["records"]:
        start, end = _interval(row)
        adapter = str(row["adapter_name"])
        set_id = int(row["set_id"])
        seed = int(row["seed"])
        chart_sha = str(row["chart_sha256"])
        specs.append(
            SampleSpec(
                sample_id=f"lora:{adapter}:{set_id}:{seed}:{chart_sha[:16]}",
                cohort="lora_robustness",
                set_id=set_id,
                chart_path=Path(row["chart_path"]),
                chart_sha256=chart_sha,
                audio_path=Path(row["audio_path"]),
                audio_sha256=str(row["audio_sha256"]),
                start_ms=start,
                end_ms=end,
                generator_version=f"{row['config']}+lora:{adapter}",
                checkpoint_revision=str(row["base_model_revision"]),
                source_revision=str(row["generator_commit"]),
                difficulty=str(row["difficulty"]),
                seed=seed,
                label="generated_external_never_fit",
                source_manifest_role="lora_robustness",
                source_manifest_sha256=manifest_set_sha256,
                source_chart_sha256=str(row["reference_sha256"]),
                adapter_name=adapter,
                adapter_repository=str(row["adapter_repository"]),
                adapter_revision=str(row["adapter_revision"]),
                adapter_weight_sha256=str(row["adapter_weight_sha256"]),
                base_model_repository=str(row["base_model_repository"]),
                base_model_revision=str(row["base_model_revision"]),
                generator_commit=str(row["generator_commit"]),
                generator_config=str(row["config"]),
                never_fit=True,
            )
        )
    audit = {
        "configured": True,
        "maps": len(specs),
        "source_set_clusters": len({spec.set_id for spec in specs}),
        "adapters": {
            name: {
                "repository": identity["repository"],
                "revision": identity["revision"],
                "adapter_weight_sha256": identity["adapter_weight_sha256"],
                "adapter_weight_bytes": identity["adapter_weight_bytes"],
            }
            for name, identity in sorted(verified["adapters"].items())
        },
        "base_models": {
            config: dict(identity)
            for config, identity in sorted(verified["base_models"].items())
        },
        "child_manifests": [
            _file_descriptor(root, Path(path)) for path in verified["manifest_paths"]
        ],
        "child_manifest_set_sha256": manifest_set_sha256,
        "preregistration": _file_descriptor(root, Path(verified["preregistration_path"])),
        "source_split": _file_descriptor(root, Path(verified["source_split_path"])),
        "never_fit_preregistered_before_generation": True,
        "evaluation_only": True,
        "expected_rows": 80,
        "cross_product": "4 adapters × 10 heldout source sets × 2 preregistered seeds",
    }
    return specs, audit


def load_external_specs(
    *, root: Path, gate: Mapping[str, Any]
) -> tuple[list[SampleSpec], dict[str, Any]]:
    """Parse and fully hash every non-final cohort before final authorization is consumed."""

    payload = gate.get("payload")
    if not isinstance(payload, Mapping):
        raise FreezeError("verified freeze payload is required")
    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, Mapping):
        raise FreezeError("frozen artifacts are absent")
    generated_rows = artifacts.get("generated_heldout_manifests")
    incident_rows = artifacts.get("incident_manifests")
    hard_rows = artifacts.get("hard_negative_manifests")
    if not all(isinstance(rows, list) and rows for rows in (generated_rows, incident_rows, hard_rows)):
        raise FreezeError("external manifest categories are incomplete")

    specs: list[SampleSpec] = []
    audit: dict[str, Any] = {
        "missing_reported_revisions": [],
        "excluded_incident_rows": [],
        "excluded_hard_negative_rows": [],
        "manifest_roles": {
            "generated": [],
            "incident": [],
            "hard_negative": [],
            "optional_external": [],
        },
        "lora_robustness": {"configured": False},
    }
    for descriptor in generated_rows:
        role = str(descriptor.get("role") or "")
        path, value = _read_frozen_json(root, descriptor, "generated heldout manifest")
        audit["manifest_roles"]["generated"].append(role)
        rows = value.get("records")
        is_stress = bool(value.get("parent_generation_manifest")) or (
            isinstance(rows, list) and any(isinstance(row, Mapping) and row.get("variant") for row in rows)
        )
        if is_stress:
            specs.extend(_load_stress_manifest(root, role, descriptor, path, value))
        else:
            specs.extend(_load_generation_manifest(root, role, descriptor, path, value))

    lora_external = artifacts.get("lora_robustness_manifests")
    if lora_external is not None:
        if not isinstance(lora_external, list) or len(lora_external) != 4 or any(
            not isinstance(descriptor, Mapping) for descriptor in lora_external
        ):
            raise FreezeError("LoRA robustness requires exactly four frozen child manifests")
        roles = {str(descriptor.get("role") or "") for descriptor in lora_external}
        if roles != {
            "lora_robustness_child_1",
            "lora_robustness_child_2",
            "lora_robustness_child_3",
            "lora_robustness_child_4",
        }:
            raise FreezeError("LoRA child manifest roles are incomplete or duplicated")
        ordered = sorted(lora_external, key=lambda row: str(row["role"]))
        lora_specs, lora_audit = _load_lora_robustness_manifest(root, ordered)
        specs.extend(lora_specs)
        audit["lora_robustness"] = lora_audit
        audit["manifest_roles"]["optional_external"].append("lora_robustness")

    for descriptor in incident_rows:
        role = str(descriptor.get("role") or "")
        _, value = _read_frozen_json(root, descriptor, "incident manifest")
        rows, missing, excluded = _load_incident_manifest(root, role, descriptor, value)
        specs.extend(rows)
        audit["missing_reported_revisions"].extend(missing)
        audit["excluded_incident_rows"].extend(excluded)
        audit["manifest_roles"]["incident"].append(role)

    for descriptor in hard_rows:
        role = str(descriptor.get("role") or "")
        _, value = _read_frozen_json(root, descriptor, "hard-negative manifest")
        rows, excluded = _load_hard_negative_manifest(root, role, descriptor, value)
        specs.extend(rows)
        audit["excluded_hard_negative_rows"].extend(excluded)
        audit["manifest_roles"]["hard_negative"].append(role)

    validate_external_specs(specs)
    observed_variants = validate_stress_coverage(specs)
    audit["training_leakage"] = audit_training_overlap(root=root, gate=gate, specs=specs)
    audit["stress_variants"] = sorted(observed_variants)
    audit["external_samples"] = len(specs)
    audit["cohort_counts"] = dict(sorted(Counter(spec.cohort for spec in specs).items()))
    return sorted(specs, key=lambda row: (row.cohort, row.sample_id)), audit


def _group_id(value: Any) -> int | None:
    raw = str(value).strip().casefold()
    if raw.startswith("set:"):
        raw = raw[4:]
    try:
        result = int(raw)
    except (TypeError, ValueError):
        return None
    return result if result > 0 else None


def _binary_label(row: Mapping[str, Any]) -> int | None:
    raw = row.get("label")
    if raw is True or raw == 1 or str(raw).strip() == "1":
        return 1
    if raw is False or raw == 0 or str(raw).strip() == "0":
        return 0
    name = str(row.get("label_name") or raw or "").strip().casefold()
    if any(token in name for token in ("generated", "ai_positive", "synthetic_positive")):
        return 1
    if any(token in name for token in ("human", "negative")):
        return 0
    return None


def _training_groups(value: Any) -> tuple[set[int], set[int], set[int], int]:
    positives: set[int] = set()
    negatives: set[int] = set()
    declared_heldout: set[int] = set()
    labelled_rows = 0

    def visit(item: Any, parent_key: str = "") -> None:
        nonlocal labelled_rows
        if isinstance(item, Mapping):
            for key, child in item.items():
                folded = str(key).casefold()
                if (
                    isinstance(child, list)
                    and "heldout" in folded
                    and "set" in folded
                ):
                    for candidate in child:
                        group = _group_id(candidate)
                        if group is not None:
                            declared_heldout.add(group)
                visit(child, folded)
            group_raw = item.get("source_beatmapset_id", item.get("group"))
            group = _group_id(group_raw) if group_raw is not None else None
            label = _binary_label(item)
            if group is not None and label is not None:
                labelled_rows += 1
                (positives if label == 1 else negatives).add(group)
        elif isinstance(item, list):
            for child in item:
                visit(child, parent_key)

    visit(value)
    return positives, negatives, declared_heldout, labelled_rows


def audit_training_overlap(
    *, root: Path, gate: Mapping[str, Any], specs: Sequence[SampleSpec]
) -> dict[str, Any]:
    generated_sets = {
        spec.set_id
        for spec in specs
        if spec.cohort in {"generated_holdout", "stress_variant", "lora_robustness"}
    }
    hard_sets = {
        spec.set_id for spec in specs if spec.cohort == "verified_human_hard_negative"
    }
    public_sets = {
        spec.set_id
        for spec in specs
        if spec.cohort in {"public_exact_positive", "public_set_candidate", "replacement_revision"}
    }
    reports = gate["payload"]["artifacts"].get("training_reports")
    if not isinstance(reports, list) or not reports:
        raise FreezeError("frozen training reports are absent from leakage audit")
    channels: dict[str, Any] = {}
    for descriptor in reports:
        role = str(descriptor.get("role") or "")
        _, value = _read_frozen_json(root, descriptor, f"{role} training report")
        positive, negative, declared, labelled = _training_groups(value)
        if labelled == 0 and not declared:
            raise FreezeError(
                f"training report lacks row-level groups or heldout set audit: {role}"
            )
        leaked = sorted(generated_sets & (positive | negative))
        if leaked:
            raise FreezeError(
                f"generated heldout source sets leaked into {role} training rows: {leaked[:10]}"
            )
        if declared and not generated_sets.issubset(declared):
            missing = sorted(generated_sets - declared)
            raise FreezeError(
                f"{role} training report does not declare every generated heldout set: {missing[:10]}"
            )
        channels[role] = {
            "row_level_groups_audited": labelled,
            "positive_training_groups": len(positive),
            "negative_training_groups": len(negative),
            "declared_heldout_groups": len(declared),
            "generated_heldout_overlap": [],
            "verified_hard_negative_training_overlap": sorted(hard_sets & negative),
            "public_case_training_overlap": sorted(public_sets & (positive | negative)),
        }
    return {
        "generated_heldout_sets": len(generated_sets),
        "lora_robustness_never_fit_sets": len(
            {spec.set_id for spec in specs if spec.cohort == "lora_robustness"}
        ),
        "outcome": (
            "passed; zero generated heldout or LoRA robustness set IDs in any frozen training row"
        ),
        "channels": channels,
        "interpretation": (
            "Hard-negative/public overlaps are disclosed rather than relabelled as blind; only the "
            "preregistered generated heldout source-song split is a required zero-overlap condition."
        ),
    }


def audit_final_training_overlap(
    *, root: Path, gate: Mapping[str, Any], final_specs: Sequence[SampleSpec]
) -> dict[str, Any]:
    final_sets = {spec.set_id for spec in final_specs}
    reports = gate["payload"]["artifacts"].get("training_reports")
    if not isinstance(reports, list) or not reports:
        raise FreezeError("frozen training reports are absent from final leakage audit")
    channels: dict[str, Any] = {}
    for descriptor in reports:
        role = str(descriptor.get("role") or "")
        _, value = _read_frozen_json(root, descriptor, f"{role} training report")
        positive, negative, _declared, labelled = _training_groups(value)
        if labelled == 0:
            raise FreezeError(f"training report lacks row-level groups for final audit: {role}")
        overlap = sorted(final_sets & (positive | negative))
        if overlap:
            raise FreezeError(
                f"final human BeatmapSetIDs leaked into {role} training rows: {overlap[:10]}"
            )
        channels[role] = {
            "row_level_groups_audited": labelled,
            "final_set_overlap": [],
        }
    return {
        "final_sets": len(final_sets),
        "outcome": "passed; zero final BeatmapSetIDs in any frozen training row",
        "channels": channels,
    }


def validate_stress_coverage(specs: Sequence[SampleSpec]) -> set[str]:
    observed_variants = {
        str(spec.variant) for spec in specs if spec.cohort == "stress_variant" and spec.variant
    }
    missing_variants = sorted(REQUIRED_STRESS_VARIANTS - observed_variants)
    if missing_variants:
        raise FreezeError(f"stress evaluation coverage is incomplete; missing={missing_variants}")
    return observed_variants


def validate_external_specs(specs: Sequence[SampleSpec]) -> None:
    if not specs:
        raise FreezeError("external evaluation contains no samples")
    sample_ids: set[str] = set()
    chart_hashes: set[str] = set()
    exact_public = 0
    generated = 0
    hard = 0
    for spec in specs:
        if "final" in spec.cohort.casefold() or "final" in spec.sample_id.casefold():
            raise FreezeError("final-test leakage into external evaluation specs")
        if spec.sample_id in sample_ids:
            raise FreezeError(f"duplicate external sample_id: {spec.sample_id}")
        if spec.chart_sha256 in chart_hashes:
            raise FreezeError(f"duplicate exact chart revision across external cohorts: {spec.chart_sha256}")
        if not HEX64.fullmatch(spec.chart_sha256) or spec.set_id <= 0:
            raise FreezeError("external evaluation contains a malformed exact identity")
        sample_ids.add(spec.sample_id)
        chart_hashes.add(spec.chart_sha256)
        exact_public += spec.cohort == "public_exact_positive"
        generated += spec.cohort == "generated_holdout"
        hard += spec.cohort == "verified_human_hard_negative"
    if not exact_public or not generated or not hard:
        raise FreezeError("external evaluation lacks generated, exact-public, or hard-negative coverage")


def final_specs_from_validated(rows: Sequence[Mapping[str, Any]]) -> list[SampleSpec]:
    specs: list[SampleSpec] = []
    for row in rows:
        chart = Path(row["chart_path"]).resolve()
        audio = Path(row["audio_path"]).resolve()
        chart_info, audio_info = row["chart"], row["audio"]
        specs.append(
            SampleSpec(
                sample_id=f"human-final_test:{int(row['set_id'])}:{int(row['beatmap_id'])}",
                cohort="human_final_test",
                set_id=int(row["set_id"]),
                beatmap_id=int(row["beatmap_id"]),
                chart_path=chart,
                chart_sha256=str(chart_info["sha256"]).casefold(),
                audio_path=audio,
                audio_sha256=str(audio_info["sha256"]).casefold(),
                label="human_final_test",
            )
        )
    validate_final_specs(specs, expected=len(rows))
    return sorted(specs, key=lambda spec: spec.set_id)


def validate_final_specs(specs: Sequence[SampleSpec], *, expected: int = 3000) -> None:
    if len(specs) != expected:
        raise FreezeError(f"final evaluation requires exactly {expected} samples")
    sets = {spec.set_id for spec in specs}
    maps = {spec.beatmap_id for spec in specs}
    hashes = {spec.chart_sha256 for spec in specs}
    identifiers = {spec.sample_id for spec in specs}
    if None in maps or any(
        len(values) != expected for values in (sets, maps, hashes, identifiers)
    ):
        raise FreezeError("final evaluation identities are duplicated or incomplete")
    if any(spec.cohort != "human_final_test" or spec.label != "human_final_test" for spec in specs):
        raise FreezeError("final evaluation is polluted by a non-final label")


def _reason_list(raw: Mapping[str, Any]) -> list[str]:
    values: list[str] = []
    for field in ("abstention_reasons", "errors"):
        item = raw.get(field)
        if isinstance(item, list):
            values.extend(str(value) for value in item if str(value).strip())
    for field in ("abstention_reason", "reason"):
        item = raw.get(field)
        if isinstance(item, str) and item.strip():
            values.append(item.strip())
    return list(dict.fromkeys(values))


def _finite(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _threshold_flags(raw: Mapping[str, Any], *, whitebox: bool = False) -> tuple[bool, bool, dict[str, Any]]:
    container: Mapping[str, Any] = raw
    if whitebox:
        calibration = raw.get("calibration")
        container = calibration if isinstance(calibration, Mapping) else {}
    flags = container.get("threshold_flags")
    flags = flags if isinstance(flags, Mapping) else {}
    high = False
    elevated = False
    details: dict[str, Any] = {}
    for name, value in flags.items():
        if isinstance(value, Mapping):
            exceeded = value.get("exceeded") is True
            details[str(name)] = dict(value)
        else:
            exceeded = value is True
            details[str(name)] = {"exceeded": bool(exceeded)}
        folded = str(name).casefold()
        if "high" in folded:
            high = high or exceeded
        if "elevated" in folded or "review" in folded or "suspicious" in folded:
            elevated = elevated or exceeded
    # Production channels normally expose the simple aliases directly.
    high = high or flags.get("high") is True
    elevated = elevated or flags.get("elevated") is True
    return high, elevated or high, details


def normalize_channel(name: str, raw: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        return {
            "channel": name,
            "status": "abstain",
            "decision_usable": False,
            "score": None,
            "human_null_p_value": None,
            "high": False,
            "elevated": False,
            "abstain": True,
            "abstention_reasons": ["channel result is absent"],
            "threshold_flags": {},
        }
    whitebox = name == "whitebox"
    high, elevated, flags = _threshold_flags(raw, whitebox=whitebox)
    calibration = raw.get("calibration") if whitebox else raw
    calibration = calibration if isinstance(calibration, Mapping) else {}
    score = (
        _finite((raw.get("aggregate") or {}).get("ranking_score"))
        if whitebox and isinstance(raw.get("aggregate"), Mapping)
        else _finite(raw.get("score"))
    )
    p_value = _finite(
        calibration.get("human_null_p_value", calibration.get("conformal_p_value"))
    )
    usable = raw.get("decision_usable") is True
    status = str(raw.get("status") or ("ok" if usable else "abstain"))
    abstain = not usable
    reasons = _reason_list(raw)
    if abstain and not reasons:
        reasons = [f"{name} status={status!r} is not decision-usable"]
    thresholds = calibration.get("threshold_guarantees", calibration.get("thresholds", {}))
    return {
        "channel": name,
        "status": status,
        "decision_usable": usable,
        "score": score,
        "human_null_p_value": p_value,
        "high": bool(usable and high),
        "elevated": bool(usable and elevated),
        "abstain": abstain,
        "abstention_reasons": reasons,
        "threshold_flags": flags,
        "thresholds": thresholds if isinstance(thresholds, Mapping) else {},
        "calibration_maps": calibration.get(
            "human_null_size", calibration.get("calibration_maps", calibration.get("maps"))
        ),
        "minimum_conformal_p": calibration.get(
            "minimum_human_null_p_value", calibration.get("minimum_conformal_p")
        ),
    }


def _map_only_complete(report: Mapping[str, Any]) -> dict[str, Any]:
    verdict = str(report.get("verdict") or "")
    trace = report.get("decision_trace")
    trace = trace if isinstance(trace, Mapping) else {}
    high = verdict == Verdict.HIGH_CONFIDENCE_AI.value
    elevated = high or verdict == Verdict.SUSPICIOUS.value
    abstain = verdict in {Verdict.INSUFFICIENT_DATA.value, Verdict.UNSUPPORTED_MODE.value}
    primary = str(trace.get("primary_channel") or trace.get("reason") or "unknown")
    if verdict == Verdict.INCONCLUSIVE.value:
        channels = report.get("analysis_channels")
        channels = channels if isinstance(channels, Mapping) else {}
        fusion = channels.get("cheap_fusion_v1")
        content = channels.get("content_v2")
        forensic = channels.get("revision_forensics_v3")
        registry = channels.get("public_revision_registry")
        usable = any(
            isinstance(raw, Mapping) and raw.get("decision_usable") is True
            for raw in (fusion, content, forensic)
        ) or (isinstance(registry, Mapping) and registry.get("known_exact_positive") is True)
        abstain = not usable
    return {
        "channel": "map_only_complete",
        "status": "abstain" if abstain else "ok",
        "decision_usable": not abstain,
        "score": _finite(report.get("evidence_score")),
        "human_null_p_value": None,
        "high": high and not abstain,
        "elevated": elevated and not abstain,
        "abstain": abstain,
        "abstention_reasons": [f"complete map-only verdict={verdict}"] if abstain else [],
        "verdict": verdict,
        "primary_channel": primary,
        "threshold_flags": {},
    }


def _blind_learned_map_only(channels: Mapping[str, Any]) -> dict[str, Any]:
    fusion = channels.get("fusion") or {}
    content = channels.get("content") or {}
    forensic = channels.get("forensic") or {}
    if fusion.get("decision_usable") is True:
        selected, basis = fusion, "frozen_cheap_fusion"
    elif content.get("decision_usable") is True:
        selected, basis = content, "content_fallback"
    elif forensic.get("decision_usable") is True:
        # Standalone forensic high is capped at elevated/review by the frozen
        # map-only policy; it can never create a high verdict by itself.
        selected = dict(forensic)
        selected["high"] = False
        selected["elevated"] = bool(forensic.get("high"))
        basis = "forensic_high_suspicious_cap"
    else:
        return {
            "channel": "map_only_blind_learned",
            "status": "abstain",
            "decision_usable": False,
            "score": None,
            "human_null_p_value": None,
            "high": False,
            "elevated": False,
            "abstain": True,
            "abstention_reasons": ["all frozen learned map-only channels abstained"],
            "basis": "none",
            "threshold_flags": {},
        }
    return {
        **dict(selected),
        "channel": "map_only_blind_learned",
        "basis": basis,
    }


def _model_path(root: Path, gate: Mapping[str, Any], role: str) -> Path:
    descriptor = frozen_role(gate["payload"], "production_models", role)
    path = resolve_project_token(root, str(descriptor["token"]))
    if sha256_path(path) != descriptor["sha256"]:
        raise FreezeError(f"frozen production model changed: {role}")
    return path


def _detector(root: Path, gate: Mapping[str, Any]) -> tuple[Detector, Path]:
    whitebox_model = _model_path(root, gate, "whitebox")
    detector = Detector(
        config=DetectorConfig(statistical_enabled=0),
        content_model_path=_model_path(root, gate, "content"),
        forensic_model_path=_model_path(root, gate, "forensic"),
        revision_registry_path=_model_path(root, gate, "revision_registry"),
        fusion_model_path=_model_path(root, gate, "fusion"),
        deep_fusion_model_path=_model_path(root, gate, "deep_fusion"),
        deep_fusion_model_enabled=True,
    )
    return detector, whitebox_model


def score_map_only(
    specs: Sequence[SampleSpec], *, detector: Detector
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, spec in enumerate(specs, 1):
        _exact_sha(spec.chart_path, spec.chart_sha256, label=f"evaluation chart {spec.sample_id}")
        report_obj = detector.analyze(spec.chart_path)
        report = report_obj.to_dict(include_features=True)
        identity = report.get("map_identity")
        if not isinstance(identity, Mapping) or identity.get("sha256") != spec.chart_sha256:
            raise FreezeError(f"detector analyzed a different exact revision: {spec.sample_id}")
        def positive_identity(value: Any) -> int | None:
            try:
                parsed = int(value)
            except (TypeError, ValueError):
                return None
            return parsed if parsed > 0 else None

        parsed_beatmap_id = positive_identity(identity.get("beatmap_id"))
        parsed_set_id = positive_identity(identity.get("beatmapset_id"))
        identity_reconciliation = {
            "frozen_beatmap_id": spec.beatmap_id,
            "parsed_beatmap_id": parsed_beatmap_id,
            "frozen_set_id": spec.set_id,
            "parsed_set_id": parsed_set_id,
            "beatmap_id_status": "matched",
            "set_id_status": "matched",
            "exact_chart_sha256_reverified": True,
        }
        if spec.beatmap_id is not None and parsed_beatmap_id is None:
            if spec.cohort != "human_final_test":
                raise FreezeError(f"parsed BeatmapID is absent from frozen identity: {spec.sample_id}")
            identity_reconciliation["beatmap_id_status"] = "legacy_field_absent"
        elif spec.beatmap_id is not None and parsed_beatmap_id != spec.beatmap_id:
            # A small number of preregistered human charts came from catalogue
            # rows whose map id was stale while the exact chart hash and set id
            # were correct.  This is safe only for the frozen human cohort:
            # external labels retain strict map-id matching, and set/hash based
            # leakage audits remain authoritative.
            if spec.cohort != "human_final_test" or parsed_set_id != spec.set_id:
                raise FreezeError(f"parsed BeatmapID differs from frozen identity: {spec.sample_id}")
            identity_reconciliation["beatmap_id_status"] = "frozen_catalogue_alias"
        identity_checked_cohorts = {
            "public_exact_positive",
            "public_set_candidate",
            "replacement_revision",
            "verified_human_hard_negative",
            "human_final_test",
        }
        if spec.cohort in identity_checked_cohorts and parsed_set_id is None:
            if spec.cohort != "human_final_test":
                raise FreezeError(f"parsed BeatmapSetID is absent from frozen identity: {spec.sample_id}")
            identity_reconciliation["set_id_status"] = "legacy_field_absent"
        elif spec.cohort in identity_checked_cohorts and parsed_set_id != spec.set_id:
            raise FreezeError(f"parsed BeatmapSetID differs from frozen identity: {spec.sample_id}")
        raw_channels = report.get("analysis_channels")
        raw_channels = raw_channels if isinstance(raw_channels, Mapping) else {}
        channels = {
            "map_only_complete": _map_only_complete(report),
            "content": normalize_channel("content", raw_channels.get("content_v2")),
            "forensic": normalize_channel("forensic", raw_channels.get("revision_forensics_v3")),
            "fusion": normalize_channel("fusion", raw_channels.get("cheap_fusion_v1")),
            "whitebox": normalize_channel("whitebox", None),
            "deep_fusion": normalize_channel("deep_fusion", None),
        }
        channels["map_only_blind_learned"] = _blind_learned_map_only(channels)
        rows.append(
            {
                "sample": _public_spec(spec),
                "creator": str(identity.get("creator") or spec.creator or "").strip(),
                "map_identity": dict(identity),
                "channels": channels,
                "raw": {
                    "map_only_report": report,
                    "whitebox_result": None,
                    "whitebox_discriminator": None,
                    "deep_fusion": None,
                },
                "audit": {
                    "map_score_order": index,
                    "chart_sha256_reverified": True,
                    "identity_reconciliation": identity_reconciliation,
                    "map_only_and_deep_combined_with_or": False,
                },
            }
        )
        if index % 100 == 0 or index == len(specs):
            print(f"map-only {index}/{len(specs)}", flush=True)
    return rows


def _public_spec(spec: SampleSpec) -> dict[str, Any]:
    result = dataclasses.asdict(spec)
    for field in ("chart_path", "audio_path"):
        value = result.get(field)
        result[field] = str(value) if value is not None else None
    return result


def verify_runtime_identity(
    observed: Mapping[str, Any], expected: Mapping[str, Any], checkpoint: str
) -> None:
    try:
        canonical_observed = canonical_checkpoint_identity(observed, checkpoint)
        canonical_expected = canonical_checkpoint_identity(expected, checkpoint)
    except (KeyError, TypeError, ValueError) as exc:
        raise FreezeError(f"invalid white-box checkpoint identity: {checkpoint}") from exc
    # Identity v2 deliberately excludes source_kind/configured path and other
    # transport metadata.  Final evaluation loads the re-hashed local snapshot
    # even when calibration originally resolved the same bytes through the HF
    # cache.  The validated digest still binds logical repo/revision plus exact
    # snapshot/model/tokenizer bytes.
    if canonical_observed["identity_sha256"] != canonical_expected["identity_sha256"]:
        raise FreezeError(f"white-box checkpoint identity mismatch: {checkpoint}")


def _validated_whitebox_search_binding(result: Mapping[str, Any]) -> dict[str, Any]:
    """Validate one checkpoint result's complete searched-statistic binding."""

    selection = result.get("candidate_interval_selection")
    settings = result.get("settings")
    embedded_protocol = result.get("search_protocol")
    embedded_hash = result.get("search_protocol_sha256")
    if not isinstance(selection, Mapping):
        raise FreezeError("white-box result lacks candidate_interval_selection")
    if not isinstance(settings, Mapping):
        raise FreezeError("white-box result lacks extraction settings")
    if not isinstance(embedded_protocol, Mapping):
        raise FreezeError("white-box result lacks search_protocol")
    try:
        derived_protocol = derive_search_protocol(result)
        canonical_embedded = canonical_search_protocol(embedded_protocol)
        digest = search_protocol_sha256(derived_protocol)
    except ValueError as exc:
        raise FreezeError(f"white-box result search protocol is invalid: {exc}") from exc
    if embedded_protocol != canonical_embedded:
        raise FreezeError("white-box result search protocol is not canonical")
    if canonical_embedded != derived_protocol:
        raise FreezeError(
            "white-box result search protocol does not describe its actual selection/settings"
        )
    if embedded_hash != digest:
        raise FreezeError("white-box result search protocol digest is inconsistent")
    return {
        "candidate_interval_selection": json.loads(canonical_json_bytes(selection)),
        "settings": json.loads(canonical_json_bytes(settings)),
        "search_protocol": derived_protocol,
        "search_protocol_sha256": digest,
    }


def _merge_whitebox_results(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    checkpoints: list[dict[str, Any]] = []
    errors: list[str] = []
    bindings: list[dict[str, Any]] = []
    for result in results:
        entries = result.get("checkpoints")
        if isinstance(entries, list):
            checkpoints.extend(dict(item) for item in entries if isinstance(item, Mapping))
        attempted_search = bool(entries) or any(
            field in result
            for field in (
                "candidate_interval_selection",
                "settings",
                "search_protocol",
                "search_protocol_sha256",
            )
        )
        if attempted_search:
            bindings.append(_validated_whitebox_search_binding(result))
        elif result.get("status") == "ok":
            raise FreezeError("successful white-box result lacks its searched-statistic binding")
        if result.get("status") != "ok":
            errors.append(
                "required checkpoint result is not ok: "
                f"{result.get('status', 'missing')}"
            )
            errors.extend(str(value) for value in result.get("errors", []) if str(value))

    preserved: dict[str, Any] = {}
    if bindings:
        reference = bindings[0]
        for binding in bindings[1:]:
            for field in (
                "candidate_interval_selection",
                "settings",
                "search_protocol",
                "search_protocol_sha256",
            ):
                if binding[field] != reference[field]:
                    raise FreezeError(
                        "white-box checkpoint results used inconsistent "
                        f"{field} for the same map"
                    )
        preserved = dict(reference)
    return {
        "schema_version": WHITEBOX_RESULT_SCHEMA,
        "status": (
            "ok"
            if results
            and len(checkpoints) == len(results)
            and len(bindings) == len(results)
            and all(result.get("status") == "ok" for result in results)
            and all(entry.get("status") == "ok" for entry in checkpoints)
            and not errors
            else "error"
        ),
        "checkpoints": checkpoints,
        "errors": errors,
        **preserved,
    }


def _checkpoint_rows(gate: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    rows = gate["payload"].get("whitebox", {}).get("checkpoints")
    if not isinstance(rows, list) or not rows:
        raise FreezeError("frozen white-box checkpoints are absent")
    result: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise FreezeError("frozen white-box checkpoint is not an object")
        name = str(row.get("name") or "")
        if not name or name in result:
            raise FreezeError("frozen white-box checkpoint names are invalid")
        result[name] = row
    return result


def _validated_whitebox_progress(
    progress: Path,
    *,
    checkpoint: str,
    samples: Sequence[Mapping[str, Any]],
) -> int:
    """Return durable completed-row count, trimming only a torn final write."""

    if not progress.is_file():
        return 0
    resumed = 0
    try:
        with progress.open("r+b") as existing:
            while True:
                offset = existing.tell()
                line = existing.readline()
                if not line:
                    break
                if not line.endswith(b"\n"):
                    existing.truncate(offset)
                    existing.flush()
                    os.fsync(existing.fileno())
                    break
                if resumed >= len(samples):
                    raise FreezeError(f"white-box progress has extra rows: {checkpoint}")
                row = json.loads(line)
                expected = samples[resumed]
                if (
                    not isinstance(expected, Mapping)
                    or not isinstance(row, Mapping)
                    or row.get("checkpoint") != checkpoint
                    or row.get("sample_id") != expected.get("sample_id")
                    or not isinstance(row.get("result"), Mapping)
                ):
                    raise FreezeError(
                        f"white-box progress identity mismatch: {checkpoint}"
                    )
                resumed += 1
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise FreezeError(f"white-box progress is unreadable: {checkpoint}") from exc
    return resumed


def _whitebox_sample_sequence_sha256(samples: Sequence[Mapping[str, Any]]) -> str:
    return _sha256_bytes(
        canonical_json_bytes([str(sample.get("sample_id") or "") for sample in samples])
    )


def _whitebox_shard_seal_path(output: Path) -> Path:
    return output.with_name(f"{output.name}.seal.json")


def _write_whitebox_shard_seal(
    *,
    output: Path,
    checkpoint: str,
    shard_index: int,
    shard_count: int,
    sample_offset: int,
    samples: Sequence[Mapping[str, Any]],
    output_sha256: str | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    descriptor = {
        "bytes": output.stat().st_size,
        "sha256": output_sha256 or sha256_path(output),
    }
    payload = {
        "checkpoint": checkpoint,
        "shard_index": shard_index,
        "shard_count": shard_count,
        "sample_offset": sample_offset,
        "records": len(samples),
        "sample_sequence_sha256": _whitebox_sample_sequence_sha256(samples),
        "output": descriptor,
        "provenance": dict(provenance or {"kind": "direct_scoring"}),
    }
    _write_json_once(
        _whitebox_shard_seal_path(output),
        _canonical_envelope(WHITEBOX_SHARD_SEAL_SCHEMA, payload),
        f"white-box shard seal {checkpoint}/{shard_index}",
    )
    return descriptor


def _load_whitebox_shard_seal(
    *,
    output: Path,
    checkpoint: str,
    shard_index: int,
    shard_count: int,
    sample_offset: int,
    samples: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    seal_path = _whitebox_shard_seal_path(output)
    if not seal_path.is_file():
        return None
    envelope = _load_canonical_envelope(
        seal_path, WHITEBOX_SHARD_SEAL_SCHEMA, "white-box shard seal"
    )
    payload = envelope["payload"]
    expected = {
        "checkpoint": checkpoint,
        "shard_index": shard_index,
        "shard_count": shard_count,
        "sample_offset": sample_offset,
        "records": len(samples),
        "sample_sequence_sha256": _whitebox_sample_sequence_sha256(samples),
    }
    for field, value in expected.items():
        if payload.get(field) != value:
            raise FreezeError(
                f"white-box shard seal {field} mismatch: {checkpoint}/{shard_index}"
            )
    descriptor = payload.get("output")
    if not isinstance(descriptor, Mapping):
        raise FreezeError(f"white-box shard seal output is missing: {checkpoint}")
    expected_bytes = int(descriptor.get("bytes", -1))
    expected_sha = str(descriptor.get("sha256") or "").casefold()
    if (
        not output.is_file()
        or output.stat().st_size != expected_bytes
        or not HEX64.fullmatch(expected_sha)
        or sha256_path(output) != expected_sha
    ):
        raise FreezeError(f"white-box sealed shard differs: {checkpoint}/{shard_index}")
    return {
        "checkpoint": checkpoint,
        "shard_index": shard_index,
        "shard_count": shard_count,
        "sample_offset": sample_offset,
        "records": len(samples),
        "output": str(output),
        "sha256": expected_sha,
    }


def _score_one_whitebox_checkpoint_to_path(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Score one immutable checkpoint and stream ordered results to a gzip file.

    The function is top-level so production evaluation can use a ``spawn``
    process per checkpoint without sharing CUDA state.  Its output is an
    internal, short-lived transport file; every record is re-bound to its
    checkpoint and sample identity by the parent before it can affect a score.
    """

    checkpoint = str(payload["checkpoint"])
    shard_index = int(payload.get("shard_index", 0))
    shard_count = int(payload.get("shard_count", 1))
    sample_offset = int(payload.get("sample_offset", 0))
    if shard_count < 1 or not 0 <= shard_index < shard_count or sample_offset < 0:
        raise FreezeError(f"invalid white-box shard identity: {checkpoint}")
    frozen = payload["frozen"]
    extraction = payload["extraction"]
    expected_identity = payload["expected_identity"]
    frozen_search_protocol = payload["frozen_search_protocol"]
    frozen_search_protocol_hash = str(payload["frozen_search_protocol_hash"])
    output = Path(str(payload["output"])).resolve()
    temporary = output.with_name(f".{output.name}.partial")
    progress = output.with_name(f".{output.name}.progress.jsonl")
    samples = payload["samples"]
    if not isinstance(samples, Sequence) or isinstance(samples, (str, bytes)):
        raise FreezeError(f"white-box worker sample payload is invalid: {checkpoint}")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    base_options = WhiteboxOptions(
        checkpoints=(
            WhiteboxCheckpoint(
                checkpoint,
                model_path=str(Path(str(payload["snapshot"])).resolve()),
                logical_repo_id=str(frozen["model_id"]),
                immutable_revision=str(frozen["revision"]),
            ),
        ),
        vendor_root=Path(str(payload["vendor_root"])).resolve(),
        device=str(extraction["device"]),
        precision=str(extraction["precision"]),
        attention_implementation=str(extraction["attention_implementation"]),
        seed=int(extraction["seed"]),
        temperature=float(extraction["temperature"]),
        top_p=float(extraction["top_p"]),
        include_token_details=bool(extraction["include_token_details"]),
        forward_batch_size=int(extraction["forward_batch_size"]),
        max_cached_checkpoints=1,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary.unlink(missing_ok=True)
    resumed = _validated_whitebox_progress(
        progress, checkpoint=checkpoint, samples=samples
    )
    if resumed:
        print(
            f"white-box {checkpoint} shard {shard_index + 1}/{shard_count} "
            f"resumed {resumed}/{len(samples)}",
            flush=True,
        )
    try:
        with WhiteboxEngine(base_options) as engine:
            availability = engine.availability()
            if not availability.get("available"):
                raise FreezeError(
                    f"frozen white-box checkpoint is unavailable: {checkpoint}"
                )
            with progress.open("a", encoding="utf-8", newline="") as handle:
                for index, sample_payload in enumerate(samples[resumed:], resumed + 1):
                    if not isinstance(sample_payload, Mapping):
                        raise FreezeError(
                            f"white-box worker sample is malformed: {checkpoint}/{index}"
                        )
                    sample_id = str(sample_payload["sample_id"])
                    selection_error = sample_payload.get("selection_error")
                    selection = sample_payload.get("selection")
                    raw_intervals = sample_payload.get("intervals") or []
                    intervals = tuple(tuple(map(int, pair)) for pair in raw_intervals)
                    if selection_error:
                        result: Mapping[str, Any] = {
                            "schema_version": WHITEBOX_RESULT_SCHEMA,
                            "status": "unavailable",
                            "checkpoints": [],
                            "errors": [str(selection_error)],
                        }
                    else:
                        engine.options = dataclasses.replace(
                            base_options,
                            start_ms=None,
                            end_ms=None,
                            intervals_ms=intervals,
                            windows_per_interval=int(
                                extraction["windows_per_candidate_interval"]
                            ),
                            max_windows=None,
                        )
                        try:
                            result = engine.score(
                                Path(str(sample_payload["chart_path"])),
                                Path(str(sample_payload["audio_path"])),
                            )
                        except Exception as exc:  # vendor failures become abstentions
                            result = {
                                "schema_version": WHITEBOX_RESULT_SCHEMA,
                                "status": "error",
                                "settings": {
                                    "temperature": engine.options.temperature,
                                    "top_p": engine.options.top_p,
                                    "device": engine.options.device,
                                    "precision": engine.options.precision,
                                    "attention_implementation": (
                                        engine.options.attention_implementation
                                    ),
                                    "start_ms": None,
                                    "end_ms": None,
                                    "intervals_ms": intervals,
                                    "windows_per_interval": (
                                        engine.options.windows_per_interval
                                    ),
                                    "max_windows": None,
                                    "include_token_details": (
                                        engine.options.include_token_details
                                    ),
                                    "forward_batch_size": (
                                        engine.options.forward_batch_size
                                    ),
                                },
                                "checkpoints": [],
                                "errors": [f"{type(exc).__name__}: {exc}"],
                            }
                        if not isinstance(result, Mapping):
                            raise FreezeError(
                                "white-box engine returned a non-object: "
                                f"{checkpoint}/{sample_id}"
                            )
                        result = dict(result)
                        result["candidate_interval_selection"] = selection
                        try:
                            observed_search_protocol = derive_search_protocol(result)
                            observed_search_protocol_hash = search_protocol_sha256(
                                observed_search_protocol
                            )
                        except ValueError as exc:
                            raise FreezeError(
                                "white-box engine did not execute the frozen searched "
                                f"statistic: {checkpoint}/{sample_id}: {exc}"
                            ) from exc
                        if (
                            observed_search_protocol != frozen_search_protocol
                            or observed_search_protocol_hash
                            != frozen_search_protocol_hash
                        ):
                            raise FreezeError(
                                "white-box engine search protocol differs from "
                                f"calibration: {checkpoint}/{sample_id}"
                            )
                        result["search_protocol"] = observed_search_protocol
                        result["search_protocol_sha256"] = (
                            observed_search_protocol_hash
                        )
                        if result.get("status") != "ok":
                            entries = result.get("checkpoints")
                            checkpoint_error = None
                            if (
                                isinstance(entries, list)
                                and len(entries) == 1
                                and isinstance(entries[0], Mapping)
                            ):
                                checkpoint_error = entries[0].get("error")
                            raise FreezeError(
                                "required white-box checkpoint scoring failed: "
                                f"{checkpoint}/{sample_id}: "
                                f"{result.get('status')}: {checkpoint_error!r}"
                            )
                        entries = result.get("checkpoints")
                        exact_identity_entry = bool(
                            isinstance(entries, list)
                            and len(entries) == 1
                            and isinstance(entries[0], Mapping)
                            and str(entries[0].get("checkpoint") or "").casefold()
                            == checkpoint.casefold()
                            and isinstance(
                                entries[0].get("checkpoint_identity"), Mapping
                            )
                        )
                        if exact_identity_entry:
                            verify_runtime_identity(
                                entries[0]["checkpoint_identity"],
                                expected_identity,
                                checkpoint,
                            )
                        if result.get("status") == "ok" and not exact_identity_entry:
                            raise FreezeError(
                                "successful white-box result lacks exact identity "
                                f"coverage: {checkpoint}/{sample_id}"
                            )
                    line = json.dumps(
                        {
                            "checkpoint": checkpoint,
                            "sample_id": sample_id,
                            "result": result,
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    handle.write(line)
                    handle.write("\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                    if index % 100 == 0 or index == len(samples):
                        print(
                            f"white-box {checkpoint} shard {shard_index + 1}/"
                            f"{shard_count} {index}/{len(samples)}",
                            flush=True,
                        )
        with progress.open("rb") as source, temporary.open("wb") as raw:
            with gzip.GzipFile(
                filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=6
            ) as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
            raw.flush()
            os.fsync(raw.fileno())
        os.replace(temporary, output)
        progress.unlink(missing_ok=True)
    finally:
        temporary.unlink(missing_ok=True)
    output_sha256 = sha256_path(output)
    _write_whitebox_shard_seal(
        output=output,
        checkpoint=checkpoint,
        shard_index=shard_index,
        shard_count=shard_count,
        sample_offset=sample_offset,
        samples=samples,
        output_sha256=output_sha256,
    )
    return {
        "checkpoint": checkpoint,
        "shard_index": shard_index,
        "shard_count": shard_count,
        "sample_offset": sample_offset,
        "records": len(samples),
        "output": str(output),
        "sha256": output_sha256,
    }


def _load_cached_whitebox_shard(payload: Mapping[str, Any]) -> dict[str, Any] | None:
    """Validate and describe one durable shard, or return ``None`` if absent."""

    output = Path(str(payload["output"])).resolve()
    if not output.is_file():
        return None
    checkpoint = str(payload["checkpoint"])
    samples = payload["samples"]
    if not isinstance(samples, Sequence) or isinstance(samples, (str, bytes)):
        raise FreezeError(f"cached white-box sample payload is invalid: {checkpoint}")
    sealed = _load_whitebox_shard_seal(
        output=output,
        checkpoint=checkpoint,
        shard_index=int(payload["shard_index"]),
        shard_count=int(payload["shard_count"]),
        sample_offset=int(payload["sample_offset"]),
        samples=samples,
    )
    if sealed is not None:
        return sealed
    observed = 0
    try:
        with gzip.open(output, "rt", encoding="utf-8") as handle:
            for expected, line in zip(samples, handle, strict=False):
                row = json.loads(line)
                if (
                    not isinstance(expected, Mapping)
                    or not isinstance(row, Mapping)
                    or row.get("checkpoint") != checkpoint
                    or row.get("sample_id") != expected.get("sample_id")
                    or not isinstance(row.get("result"), Mapping)
                ):
                    raise FreezeError(
                        f"cached white-box shard identity mismatch: {checkpoint}"
                    )
                observed += 1
            if handle.readline():
                raise FreezeError(f"cached white-box shard has extra rows: {checkpoint}")
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise FreezeError(f"cached white-box shard is unreadable: {checkpoint}") from exc
    if observed != len(samples):
        raise FreezeError(f"cached white-box shard ended early: {checkpoint}")
    output_sha256 = sha256_path(output)
    _write_whitebox_shard_seal(
        output=output,
        checkpoint=checkpoint,
        shard_index=int(payload["shard_index"]),
        shard_count=int(payload["shard_count"]),
        sample_offset=int(payload["sample_offset"]),
        samples=samples,
        output_sha256=output_sha256,
        provenance={"kind": "legacy_full_content_validation"},
    )
    return {
        "checkpoint": checkpoint,
        "shard_index": int(payload["shard_index"]),
        "shard_count": int(payload["shard_count"]),
        "sample_offset": int(payload["sample_offset"]),
        "records": observed,
        "output": str(output),
        "sha256": output_sha256,
    }


def _contiguous_whitebox_shards(
    samples: Sequence[Mapping[str, Any]], shard_count: int
) -> list[tuple[int, list[Mapping[str, Any]]]]:
    """Split samples into deterministic, non-empty contiguous shards."""

    if shard_count < 1:
        raise FreezeError("white-box sample shard count must be positive")
    if not samples:
        return []
    count = min(shard_count, len(samples))
    quotient, remainder = divmod(len(samples), count)
    result: list[tuple[int, list[Mapping[str, Any]]]] = []
    offset = 0
    for index in range(count):
        size = quotient + (1 if index < remainder else 0)
        result.append((offset, list(samples[offset : offset + size])))
        offset += size
    if offset != len(samples):
        raise FreezeError("white-box sample shard coverage is incomplete")
    return result


def _merge_whitebox_shard_transports(
    *,
    checkpoint: str,
    expected_records: int,
    completed: Sequence[Mapping[str, Any]],
    output: Path,
) -> dict[str, Any]:
    """Merge checkpoint shards in original sample order into one transport."""

    ordered = sorted(completed, key=lambda item: int(item["shard_index"]))
    if not ordered:
        raise FreezeError(f"white-box checkpoint has no completed shards: {checkpoint}")
    shard_count = int(ordered[0]["shard_count"])
    if len(ordered) != shard_count:
        raise FreezeError(f"white-box checkpoint shard coverage is incomplete: {checkpoint}")
    offset = 0
    temporary = output.with_name(f".{output.name}.partial")
    temporary.unlink(missing_ok=True)
    try:
        with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=6) as target:
            for expected_index, item in enumerate(ordered):
                if (
                    str(item.get("checkpoint")) != checkpoint
                    or int(item.get("shard_index", -1)) != expected_index
                    or int(item.get("shard_count", -1)) != shard_count
                    or int(item.get("sample_offset", -1)) != offset
                ):
                    raise FreezeError(
                        f"white-box checkpoint shard identity mismatch: {checkpoint}"
                    )
                records = int(item.get("records", -1))
                source = Path(str(item.get("output") or "")).resolve()
                if records < 1 or not source.is_file():
                    raise FreezeError(
                        f"white-box checkpoint shard output is invalid: {checkpoint}"
                    )
                if sha256_path(source) != str(item.get("sha256") or ""):
                    raise FreezeError(
                        f"white-box checkpoint shard digest mismatch: {checkpoint}"
                    )
                observed = 0
                with gzip.open(source, "rt", encoding="utf-8") as handle:
                    for line in handle:
                        target.write(line)
                        observed += 1
                if observed != records:
                    raise FreezeError(
                        f"white-box checkpoint shard record count mismatch: {checkpoint}"
                    )
                offset += records
        if offset != expected_records:
            raise FreezeError(
                f"white-box checkpoint merged coverage differs: {checkpoint}"
            )
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "checkpoint": checkpoint,
        "records": offset,
        "output": str(output),
        "sha256": sha256_path(output),
        "shards": shard_count,
    }


def _compact_whitebox_evidence(result: Mapping[str, Any]) -> dict[str, Any]:
    """Retain auditable aggregates while omitting bulky per-token window tensors."""

    full_digest = _sha256_bytes(canonical_json_bytes(result))
    compact = {
        key: json.loads(canonical_json_bytes(value))
        for key, value in result.items()
        if key != "checkpoints"
    }
    compact_checkpoints: list[dict[str, Any]] = []
    omitted_windows = 0
    for raw_entry in result.get("checkpoints", []):
        if not isinstance(raw_entry, Mapping):
            continue
        entry = {
            key: json.loads(canonical_json_bytes(value))
            for key, value in raw_entry.items()
            if key != "windows"
        }
        windows = raw_entry.get("windows")
        windows = (
            list(windows)
            if isinstance(windows, Sequence) and not isinstance(windows, (str, bytes))
            else []
        )
        omitted_windows += len(windows)
        entry["window_evidence_retention"] = {
            "raw_windows_omitted_after_discriminator_scoring": True,
            "window_count": len(windows),
            "raw_windows_sha256": _sha256_bytes(canonical_json_bytes(windows)),
            "reason": (
                "Per-window full-vocabulary tensors are not required after the "
                "frozen discriminator has produced its detailed window scores and "
                "feature contributions."
            ),
        }
        compact_checkpoints.append(entry)
    compact["checkpoints"] = compact_checkpoints
    compact["evidence_retention"] = {
        "schema": WHITEBOX_EVIDENCE_RETENTION_SCHEMA,
        "full_pre_discriminator_result_sha256": full_digest,
        "omitted_raw_windows": omitted_windows,
        "retained": [
            "checkpoint identities and runtime source identities",
            "candidate interval selection and exact search protocol",
            "checkpoint-level overall/family/context aggregates",
            "coverage, generation settings, and errors",
        ],
        "detailed_discriminator_evidence_location": "raw.whitebox_discriminator",
    }
    return compact


def score_audio_deep(
    rows: list[dict[str, Any]],
    *,
    root: Path,
    gate: Mapping[str, Any],
    checkpoint_snapshots: Mapping[str, Path],
    detector: Detector,
    whitebox_model_path: Path,
    checkpoint_dir: Path | None = None,
    completed_row_sink: Callable[[int, Mapping[str, Any]], None] | None = None,
    completed_prefix: int = 0,
) -> None:
    """Attach white-box and deep results in checkpoint-major order.

    ``completed_row_sink`` is used by production evaluation to durably append
    each fully scored row before its large evidence objects are released from
    RAM. ``completed_prefix`` permits a crash-safe resume from that append-only
    prefix while still validating and consuming every frozen transport row.
    """

    if not isinstance(completed_prefix, int) or isinstance(completed_prefix, bool):
        raise FreezeError("completed deep-scoring prefix must be an integer")
    if completed_prefix < 0 or completed_prefix > len(rows):
        raise FreezeError("completed deep-scoring prefix is outside the row sequence")

    checkpoint_rows = _checkpoint_rows(gate)
    if set(checkpoint_rows) != set(checkpoint_snapshots):
        raise FreezeError("runtime checkpoint set differs from the frozen checkpoint set")
    extraction = gate["payload"]["protocol"]["whitebox_extraction"]
    model_value = json.loads(whitebox_model_path.read_text(encoding="utf-8"))
    calibration = model_value.get("calibration") if isinstance(model_value, Mapping) else None
    calibration = calibration if isinstance(calibration, Mapping) else {}
    identities = calibration.get("required_checkpoint_identities")
    if not isinstance(identities, Mapping) or set(identities) != set(checkpoint_rows):
        raise FreezeError("whitebox production model lacks exact frozen checkpoint identities")
    try:
        frozen_search_protocol = canonical_search_protocol(
            extraction.get("required_search_protocol")
        )
        frozen_search_protocol_hash = search_protocol_sha256(frozen_search_protocol)
        calibrated_search_protocol = canonical_search_protocol(
            calibration.get("required_search_protocol")
        )
    except ValueError as exc:
        raise FreezeError(f"frozen white-box search protocol is invalid: {exc}") from exc
    if extraction.get("required_search_protocol") != frozen_search_protocol:
        raise FreezeError("frozen white-box search protocol is not canonical")
    if (
        extraction.get("required_search_protocol_sha256")
        != frozen_search_protocol_hash
        or calibration.get("required_search_protocol_sha256")
        != frozen_search_protocol_hash
        or calibrated_search_protocol != frozen_search_protocol
    ):
        raise FreezeError(
            "runtime white-box search protocol differs from the frozen calibration"
        )
    candidate_protocol = frozen_search_protocol["candidate_interval_selection"]
    if (
        extraction.get("content_model_id") != candidate_protocol["content_model_id"]
        or extraction.get("content_model_sha256")
        != candidate_protocol["content_model_sha256"]
    ):
        raise FreezeError(
            "runtime white-box extraction content-model binding differs from "
            "the frozen search protocol"
        )
    content_descriptor = frozen_role(gate["payload"], "production_models", "content")
    content_model_path = resolve_project_token(root, str(content_descriptor["token"]))
    content_model_sha256 = sha256_path(content_model_path)
    if (
        content_model_sha256 != content_descriptor.get("sha256")
        or content_model_sha256 != candidate_protocol["content_model_sha256"]
    ):
        raise FreezeError("runtime candidate selection content model bytes are not frozen")
    try:
        content_model_value = json.loads(content_model_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise FreezeError("frozen content model is not readable JSON") from exc
    if (
        not isinstance(content_model_value, Mapping)
        or content_model_value.get("model_id") != candidate_protocol["content_model_id"]
    ):
        raise FreezeError("runtime candidate selection content model ID is not frozen")
    discriminator = WhiteboxDiscriminator.from_path(whitebox_model_path)

    selection_by_sample: dict[str, tuple[tuple[tuple[int, int], ...], dict[str, Any] | None, str | None]] = {}
    for row in rows:
        sample = row["sample"]
        sample_id = str(sample["sample_id"])
        audio_raw = sample.get("audio_path")
        audio = Path(audio_raw).resolve() if audio_raw else None
        if audio is None or not audio.is_file():
            selection_by_sample[sample_id] = ((), None, "audio is unavailable")
            continue
        _exact_sha(audio, sample.get("audio_sha256"), label=f"evaluation audio {sample_id}")
        content = row["raw"]["map_only_report"].get("analysis_channels", {}).get("content_v2")
        if not isinstance(content, Mapping) or content.get("available") is not True:
            selection_by_sample[sample_id] = (
                (),
                None,
                "frozen label-free content interval selection is unavailable",
            )
            continue
        if content.get("model_id") != candidate_protocol["content_model_id"]:
            selection_by_sample[sample_id] = (
                (),
                None,
                "label-free content proposal came from a non-frozen model ID",
            )
            continue
        try:
            parsed = parse_beatmap(Path(sample["chart_path"]))
            selection = build_bound_candidate_selection(
                parsed,
                dict(content),
                content_model_sha256=content_model_sha256,
                windows_per_interval=int(
                    extraction["windows_per_candidate_interval"]
                ),
            )
            raw_intervals = selection.get("intervals_ms")
            intervals = tuple(tuple(map(int, pair)) for pair in raw_intervals or [])
            if not intervals:
                raise ValueError("no candidate intervals")
            candidate_recipe = {
                key: selection.get(key)
                for key in (
                    "schema_version",
                    "method",
                    "label_free",
                    "parameters",
                    "selection_policy",
                    "content_model_id",
                    "content_model_sha256",
                )
            }
            if candidate_recipe != candidate_protocol:
                raise ValueError(
                    "candidate selection does not match the frozen calibrated recipe"
                )
            selection_by_sample[sample_id] = (intervals, dict(selection), None)
            row["audit"]["whitebox_interval_selection"] = (
                "frozen_label_free_content_proposal_for_every_audio_cohort"
            )
            known_start, known_end = sample.get("start_ms"), sample.get("end_ms")
            if known_start is not None or known_end is not None:
                row["audit"]["manifest_known_range_ms"] = [known_start, known_end]
                row["audit"]["manifest_known_range_usage"] = (
                    "localization_audit_only_not_used_for_whitebox_scoring"
                )
                if (
                    isinstance(known_start, int)
                    and not isinstance(known_start, bool)
                    and isinstance(known_end, int)
                    and not isinstance(known_end, bool)
                    and known_start < known_end
                ):
                    overlap_ms = sum(
                        max(0, min(end, known_end) - max(start, known_start))
                        for start, end in intervals
                    )
                    row["audit"]["manifest_known_range_localization"] = {
                        "selected_interval_overlap_ms": overlap_ms,
                        "any_selected_interval_overlap": overlap_ms > 0,
                        "selection_was_computed_before_and_without_this_range": True,
                    }
        except (ArithmeticError, IndexError, KeyError, TypeError, ValueError) as exc:
            selection_by_sample[sample_id] = (
                (),
                None,
                f"label-free candidate selection failed: {type(exc).__name__}: {exc}",
            )

    samples: list[dict[str, Any]] = []
    for row in rows:
        sample = row["sample"]
        sample_id = str(sample["sample_id"])
        intervals, selection, selection_error = selection_by_sample[sample_id]
        samples.append(
            {
                "sample_id": sample_id,
                "chart_path": str(sample.get("chart_path") or ""),
                "audio_path": str(sample.get("audio_path") or ""),
                "intervals": [list(pair) for pair in intervals],
                "selection": selection,
                "selection_error": selection_error,
            }
        )

    workers_raw = extraction.get("checkpoint_workers", 1)
    if (
        isinstance(workers_raw, bool)
        or not isinstance(workers_raw, int)
        or workers_raw < 1
        or workers_raw > 5
    ):
        raise FreezeError("white-box checkpoint_workers must be an integer in [1, 5]")
    checkpoint_workers = min(workers_raw, len(checkpoint_rows))
    sample_shards_raw = extraction.get("sample_shards_per_checkpoint", 1)
    if (
        isinstance(sample_shards_raw, bool)
        or not isinstance(sample_shards_raw, int)
        or not 1 <= sample_shards_raw <= 8
    ):
        raise FreezeError(
            "white-box sample_shards_per_checkpoint must be an integer in [1, 8]"
        )
    parallel_raw = extraction.get("max_parallel_whitebox_workers", checkpoint_workers)
    if (
        isinstance(parallel_raw, bool)
        or not isinstance(parallel_raw, int)
        or not 1 <= parallel_raw <= 20
    ):
        raise FreezeError(
            "white-box max_parallel_whitebox_workers must be an integer in [1, 20]"
        )
    work_parent = root.resolve() / "artifacts"
    work_parent.mkdir(parents=True, exist_ok=True)
    vendor_root = resolve_project_token(
        root, str(gate["payload"]["whitebox"]["vendor"]["root_token"])
    )
    whitebox_sha = sha256_path(whitebox_model_path)
    work_context = (
        tempfile.TemporaryDirectory(prefix=".whitebox-evaluation.", dir=work_parent)
        if checkpoint_dir is None
        else contextlib.nullcontext(str(checkpoint_dir.resolve()))
    )
    with work_context as work_raw:
        work = Path(work_raw).resolve()
        project_token(root, work)
        work.mkdir(parents=True, exist_ok=True)
        jobs_by_checkpoint: dict[str, list[dict[str, Any]]] = {}
        for checkpoint in sorted(checkpoint_rows):
            checkpoint_jobs: list[dict[str, Any]] = []
            shards = _contiguous_whitebox_shards(samples, sample_shards_raw)
            for shard_index, (sample_offset, shard_samples) in enumerate(shards):
                checkpoint_jobs.append({
                    "checkpoint": checkpoint,
                    "shard_index": shard_index,
                    "shard_count": len(shards),
                    "sample_offset": sample_offset,
                    "frozen": dict(checkpoint_rows[checkpoint]),
                    "expected_identity": dict(identities[checkpoint]),
                    "snapshot": str(Path(checkpoint_snapshots[checkpoint]).resolve()),
                    "vendor_root": str(vendor_root),
                    "extraction": dict(extraction),
                    "frozen_search_protocol": frozen_search_protocol,
                    "frozen_search_protocol_hash": frozen_search_protocol_hash,
                    "samples": shard_samples,
                    "output": str(
                        work
                        / f"{checkpoint}.shard-{shard_index:02d}-of-{len(shards):02d}.jsonl.gz"
                    ),
                })
            jobs_by_checkpoint[checkpoint] = checkpoint_jobs
        jobs: list[dict[str, Any]] = []
        max_shards = max(len(items) for items in jobs_by_checkpoint.values())
        for shard_index in range(max_shards):
            for checkpoint in sorted(jobs_by_checkpoint):
                checkpoint_jobs = jobs_by_checkpoint[checkpoint]
                if shard_index < len(checkpoint_jobs):
                    jobs.append(checkpoint_jobs[shard_index])
        parallel_workers = min(parallel_raw, len(jobs))
        completed: list[dict[str, Any]] = []
        pending: list[dict[str, Any]] = []
        for job in jobs:
            cached = _load_cached_whitebox_shard(job)
            if cached is None:
                pending.append(job)
            else:
                completed.append(cached)
                print(
                    f"white-box {cached['checkpoint']} shard "
                    f"{int(cached['shard_index']) + 1}/{cached['shard_count']} "
                    f"reused {cached['records']}/{cached['records']}",
                    flush=True,
                )
        active_workers = min(parallel_raw, len(pending))
        if active_workers == 1:
            completed.extend(
                _score_one_whitebox_checkpoint_to_path(job) for job in pending
            )
        elif active_workers > 1:
            context = multiprocessing.get_context("spawn")
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=active_workers,
                mp_context=context,
            ) as pool:
                completed.extend(
                    pool.map(_score_one_whitebox_checkpoint_to_path, pending)
                )
        shards_completed: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for item in completed:
            shards_completed[str(item["checkpoint"])].append(item)
        if set(shards_completed) != set(checkpoint_rows):
            raise FreezeError("white-box checkpoint workers returned incomplete coverage")
        completed_by_checkpoint = {
            checkpoint: _merge_whitebox_shard_transports(
                checkpoint=checkpoint,
                expected_records=len(samples),
                completed=shards_completed[checkpoint],
                output=work / f"{checkpoint}.jsonl.gz",
            )
            for checkpoint in sorted(checkpoint_rows)
        }

        handles = {
            checkpoint: gzip.open(
                Path(str(completed_by_checkpoint[checkpoint]["output"])),
                "rt",
                encoding="utf-8",
            )
            for checkpoint in sorted(checkpoint_rows)
        }
        try:
            for row_index, row in enumerate(rows):
                sample_id = str(row["sample"]["sample_id"])
                checkpoint_results: list[Mapping[str, Any]] = []
                for checkpoint, handle in handles.items():
                    line = handle.readline()
                    if not line:
                        raise FreezeError(
                            "white-box checkpoint transport ended early: "
                            f"{checkpoint}/{sample_id}"
                        )
                    try:
                        transport = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise FreezeError(
                            f"white-box checkpoint transport is invalid: {checkpoint}"
                        ) from exc
                    if (
                        not isinstance(transport, Mapping)
                        or transport.get("checkpoint") != checkpoint
                        or transport.get("sample_id") != sample_id
                        or not isinstance(transport.get("result"), Mapping)
                    ):
                        raise FreezeError(
                            "white-box checkpoint transport identity mismatch: "
                            f"{checkpoint}/{sample_id}"
                        )
                    if row_index >= completed_prefix:
                        checkpoint_results.append(transport["result"])
                if row_index < completed_prefix:
                    continue
                combined = _merge_whitebox_results(checkpoint_results)
                try:
                    scored = discriminator.score(combined)
                except (ArithmeticError, IndexError, KeyError, TypeError, ValueError) as exc:
                    scored = {
                        "status": "abstain",
                        "available": False,
                        "decision_usable": False,
                        "reason": (
                            "whitebox discriminator failed: "
                            f"{type(exc).__name__}: {exc}"
                        ),
                    }
                cheap = row["raw"]["map_only_report"].get(
                    "analysis_channels", {}
                ).get("cheap_fusion_v1", {})
                deep = detector.analyze_deep_fusion(
                    cheap if isinstance(cheap, Mapping) else {},
                    scored,
                    whitebox_model_path=whitebox_model_path,
                    observed_whitebox_model_sha256=whitebox_sha,
                )
                row["raw"]["whitebox_result"] = _compact_whitebox_evidence(
                    combined
                )
                row["raw"]["whitebox_discriminator"] = scored
                row["raw"]["deep_fusion"] = deep
                row["channels"]["whitebox"] = normalize_channel(
                    "whitebox", scored
                )
                row["channels"]["deep_fusion"] = normalize_channel(
                    "deep_fusion", deep
                )
                row["channels"]["map_only_blind_learned"] = (
                    _blind_learned_map_only(row["channels"])
                )
                row["audit"]["whitebox_required_checkpoints"] = sorted(
                    checkpoint_rows
                )
                row["audit"]["whitebox_observed_checkpoints"] = sorted(
                    str(entry.get("checkpoint"))
                    for entry in combined.get("checkpoints", [])
                    if isinstance(entry, Mapping)
                    and isinstance(entry.get("checkpoint_identity"), Mapping)
                )
                row["audit"]["whitebox_search_protocol_sha256"] = combined.get(
                    "search_protocol_sha256"
                )
                row["audit"]["whitebox_checkpoint_workers"] = checkpoint_workers
                row["audit"]["whitebox_sample_shards_per_checkpoint"] = (
                    sample_shards_raw
                )
                row["audit"]["whitebox_parallel_workers"] = parallel_workers
                row["audit"]["whitebox_known_ranges_controlled_scoring"] = False
                row["audit"]["map_only_and_deep_combined_with_or"] = False
                if completed_row_sink is not None:
                    completed_row_sink(row_index, row)
            for checkpoint, handle in handles.items():
                if handle.readline():
                    raise FreezeError(
                        f"white-box checkpoint transport has extra rows: {checkpoint}"
                    )
        finally:
            for handle in handles.values():
                handle.close()


def verify_public_revision_semantics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    exact_hits = 0
    replacement_mismatches: list[dict[str, Any]] = []
    non_exact_revision_mismatches: list[dict[str, Any]] = []
    for row in rows:
        sample = row["sample"]
        cohort = sample["cohort"]
        registry = row["raw"]["map_only_report"].get("analysis_channels", {}).get(
            "public_revision_registry", {}
        )
        registry = registry if isinstance(registry, Mapping) else {}
        if cohort == "public_exact_positive":
            if not (
                registry.get("known_exact_positive") is True
                and registry.get("exact_match")
                and registry.get("status") == "exact_verified_public_positive"
            ):
                raise FreezeError(
                    f"production revision registry missed a frozen exact positive: {sample['sample_id']}"
                )
            exact_hits += 1
        else:
            exact_match = registry.get("exact_match")
            exact_match_is_positive = (
                isinstance(exact_match, Mapping)
                and exact_match.get("exact_verified_positive") is True
            )
            if (
                registry.get("known_exact_positive") is True
                or exact_match_is_positive
                or registry.get("status") == "exact_verified_public_positive"
            ):
                raise FreezeError(
                    f"non-exact evaluation row inherited an exact-positive label: {sample['sample_id']}"
                )
            status = str(registry.get("status") or "")
            if cohort == "replacement_revision" or status in {
                "exact_context_revision",
                "identity_seen_but_checksum_not_matched",
            }:
                audit = {
                    "sample_id": sample["sample_id"],
                    "cohort": cohort,
                    "set_id": sample["set_id"],
                    "beatmap_id": sample["beatmap_id"],
                    "sha256": sample["chart_sha256"],
                    "registry_status": status,
                    "known_exact_positive": False,
                    "positive_inheritance": "explicitly_forbidden_and_not_observed",
                }
                non_exact_revision_mismatches.append(audit)
                if cohort == "replacement_revision":
                    replacement_mismatches.append(audit)
    return {
        "exact_registry_hits": exact_hits,
        "replacement_revision_mismatches": replacement_mismatches,
        "all_non_exact_identity_or_replacement_audits": non_exact_revision_mismatches,
    }


def verify_final_human_semantics(rows: Sequence[Mapping[str, Any]]) -> None:
    for row in rows:
        sample = row.get("sample")
        if not isinstance(sample, Mapping) or sample.get("cohort") != "human_final_test":
            raise FreezeError("final scored rows contain an external/non-human label")
        registry = row.get("raw", {}).get("map_only_report", {}).get(
            "analysis_channels", {}
        ).get("public_revision_registry", {})
        if isinstance(registry, Mapping) and (
            registry.get("known_exact_positive") is True or registry.get("exact_match")
        ):
            raise FreezeError(
                f"final human split contains a registered exact public positive: {sample.get('sample_id')}"
            )


def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    # Modified Lentz algorithm (Numerical Recipes), with enough iterations for
    # n=3000 Clopper-Pearson endpoints.
    maximum_iterations = 300
    epsilon = 3e-14
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    result = d
    for iteration in range(1, maximum_iterations + 1):
        even = 2 * iteration
        coefficient = iteration * (b - iteration) * x / ((qam + even) * (a + even))
        d = 1.0 + coefficient * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + coefficient / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        result *= d * c
        coefficient = -(a + iteration) * (qab + iteration) * x / (
            (a + even) * (qap + even)
        )
        d = 1.0 + coefficient * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + coefficient / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        result *= delta
        if abs(delta - 1.0) <= epsilon:
            return result
    raise ArithmeticError("incomplete beta continued fraction did not converge")


def _regularized_beta(x: float, a: float, b: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _beta_continued_fraction(a, b, x) / a
    return 1.0 - front * _beta_continued_fraction(b, a, 1.0 - x) / b


def _beta_ppf(probability: float, a: float, b: float) -> float:
    if probability <= 0.0:
        return 0.0
    if probability >= 1.0:
        return 1.0
    lower, upper = 0.0, 1.0
    for _ in range(110):
        middle = (lower + upper) / 2.0
        if _regularized_beta(middle, a, b) < probability:
            lower = middle
        else:
            upper = middle
    return (lower + upper) / 2.0


def clopper_pearson(successes: int, total: int, confidence: float = 0.95) -> dict[str, Any]:
    """Exact binomial interval with both requested 95% presentations."""

    if not isinstance(successes, int) or not isinstance(total, int):
        raise ValueError("successes and total must be integers")
    if total < 0 or successes < 0 or successes > total:
        raise ValueError("binomial counts must satisfy 0 <= successes <= total")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if total == 0:
        return {
            "events": successes,
            "total": total,
            "rate": None,
            "confidence": confidence,
            "two_sided": {"lower": None, "upper": None},
            "one_sided_upper": None,
            "method": "Clopper-Pearson exact binomial",
        }
    alpha = 1.0 - confidence
    lower = 0.0 if successes == 0 else _beta_ppf(alpha / 2, successes, total - successes + 1)
    upper = 1.0 if successes == total else _beta_ppf(
        1.0 - alpha / 2, successes + 1, total - successes
    )
    one_sided = 1.0 if successes == total else _beta_ppf(
        confidence, successes + 1, total - successes
    )
    return {
        "events": successes,
        "total": total,
        "rate": successes / total,
        "confidence": confidence,
        "two_sided": {"lower": lower, "upper": upper},
        "one_sided_upper": one_sided,
        "method": "Clopper-Pearson exact binomial",
    }


def _channel_metric(rows: Sequence[Mapping[str, Any]], channel: str) -> dict[str, Any]:
    values = [row["channels"][channel] for row in rows]
    total = len(values)
    usable = [value for value in values if value.get("decision_usable") is True]
    high = sum(value.get("high") is True for value in values)
    elevated = sum(value.get("elevated") is True for value in values)
    abstain = sum(value.get("abstain") is True for value in values)
    high_usable = sum(value.get("high") is True for value in usable)
    elevated_usable = sum(value.get("elevated") is True for value in usable)
    reasons = Counter(
        reason
        for value in values
        if value.get("abstain") is True
        for reason in value.get("abstention_reasons", [])
    )
    return {
        "maps": total,
        "usable_maps": len(usable),
        "high": {
            "operational_all_maps": clopper_pearson(high, total),
            "conditional_on_usable": clopper_pearson(high_usable, len(usable)),
        },
        "elevated_or_higher": {
            "operational_all_maps": clopper_pearson(elevated, total),
            "conditional_on_usable": clopper_pearson(elevated_usable, len(usable)),
        },
        "abstention": clopper_pearson(abstain, total),
        "abstention_reasons": [
            {"reason": reason, "maps": count}
            for reason, count in sorted(reasons.items(), key=lambda item: (-item[1], item[0]))
        ],
    }


def channel_metrics(
    rows: Sequence[Mapping[str, Any]], channels: Sequence[str] = CHANNELS
) -> dict[str, Any]:
    return {channel: _channel_metric(rows, channel) for channel in channels}


def _quantile(values: Sequence[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _cluster_bootstrap(
    clusters: Sequence[tuple[int, int]], *, seed: int, replicates: int = BOOTSTRAP_REPLICATES
) -> dict[str, Any]:
    if not clusters:
        return {
            "replicates": replicates,
            "confidence": BOOTSTRAP_CONFIDENCE,
            "lower": None,
            "median": None,
            "upper": None,
            "seed": seed,
        }
    rng = random.Random(seed)
    cluster_count = len(clusters)
    rates: list[float] = []
    for _ in range(replicates):
        events = maps = 0
        for _ in range(cluster_count):
            cluster_events, cluster_maps = clusters[rng.randrange(cluster_count)]
            events += cluster_events
            maps += cluster_maps
        rates.append(events / maps if maps else 0.0)
    alpha = (1.0 - BOOTSTRAP_CONFIDENCE) / 2
    return {
        "replicates": replicates,
        "confidence": BOOTSTRAP_CONFIDENCE,
        "lower": _quantile(rates, alpha),
        "median": _quantile(rates, 0.5),
        "upper": _quantile(rates, 1.0 - alpha),
        "seed": seed,
        "method": "nonparametric creator-cluster bootstrap; sample creators with replacement",
    }


def creator_cluster_audit(
    rows: Sequence[Mapping[str, Any]], *, freeze_payload_sha256: str
) -> dict[str, Any]:
    by_creator: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        creator = str(row.get("creator") or "").strip()
        if not creator:
            raise FreezeError("final human map lacks Creator metadata for the cluster audit")
        by_creator[creator.casefold()].append(row)
    sizes = sorted((len(values) for values in by_creator.values()), reverse=True)
    metrics: dict[str, Any] = {}
    for channel in CHANNELS:
        channel_out: dict[str, Any] = {}
        for outcome, field in (
            ("high", "high"),
            ("elevated_or_higher", "elevated"),
            ("abstention", "abstain"),
        ):
            clusters = [
                (
                    sum(row["channels"][channel].get(field) is True for row in members),
                    len(members),
                )
                for members in by_creator.values()
            ]
            cluster_any = sum(events > 0 for events, _ in clusters)
            seed = int(
                hashlib.sha256(
                    f"{freeze_payload_sha256}:{channel}:{outcome}:creator-bootstrap-v1".encode()
                ).hexdigest()[:16],
                16,
            )
            channel_out[outcome] = {
                "creators_with_any_event": clopper_pearson(cluster_any, len(clusters)),
                "map_rate_cluster_bootstrap": _cluster_bootstrap(clusters, seed=seed),
            }
        metrics[channel] = channel_out
    return {
        "unique_creators": len(by_creator),
        "maps": len(rows),
        "maximum_creator_cluster": sizes[0] if sizes else 0,
        "creator_cluster_size_distribution": {
            "minimum": sizes[-1] if sizes else 0,
            "median": _quantile([float(value) for value in sizes], 0.5),
            "maximum": sizes[0] if sizes else 0,
        },
        "metrics": metrics,
        "np_assumption": (
            "The frozen NP thresholds assume exchangeability of calibration and target human maps. "
            "Repeated creators can violate map-level independence; cluster summaries audit that dependence "
            "but do not repair a failed exchangeability assumption."
        ),
    }


def _bag_rows(
    rows: Sequence[Mapping[str, Any]], *, key: Callable[[Mapping[str, Any]], Any], channels: Sequence[str]
) -> list[dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(key(row))].append(row)
    bags: list[dict[str, Any]] = []
    for group, members in sorted(grouped.items()):
        outcomes: dict[str, Any] = {}
        for channel in channels:
            values = [member["channels"][channel] for member in members]
            usable = [value for value in values if value.get("decision_usable") is True]
            outcomes[channel] = {
                "channel": channel,
                "status": "ok" if usable else "abstain",
                "decision_usable": bool(usable),
                "score": max(
                    (value["score"] for value in usable if value.get("score") is not None),
                    default=None,
                ),
                "human_null_p_value": min(
                    (
                        value["human_null_p_value"]
                        for value in usable
                        if value.get("human_null_p_value") is not None
                    ),
                    default=None,
                ),
                "high": any(value.get("high") is True for value in usable),
                "elevated": any(value.get("elevated") is True for value in usable),
                "abstain": not usable,
                "abstention_reasons": (
                    ["all members of this multiple-instance bag abstained"] if not usable else []
                ),
                "members": len(values),
            }
        bags.append(
            {
                "sample": {
                    "sample_id": f"bag:{group}",
                    "cohort": "multiple_instance_bag",
                    "set_id": group,
                },
                "channels": outcomes,
                "members": [member["sample"]["sample_id"] for member in members],
            }
        )
    return bags


def _stratified(
    rows: Sequence[Mapping[str, Any]], field: str, channels: Sequence[str]
) -> dict[str, Any]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        value = row["sample"].get(field)
        grouped[str(value if value is not None else "<missing>")].append(row)
    return {
        value: {
            "raw_map_metrics": channel_metrics(members, channels),
            "source_song_cluster_metrics": channel_metrics(
                _bag_rows(members, key=lambda item: item["sample"]["set_id"], channels=channels),
                channels,
            ),
            "maps": len(members),
            "source_song_clusters": len({member["sample"]["set_id"] for member in members}),
        }
        for value, members in sorted(grouped.items())
    }


def _public_bag_details(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    bags = _bag_rows(rows, key=lambda row: row["sample"]["set_id"], channels=LEARNED_BLIND_CHANNELS)
    details: list[dict[str, Any]] = []
    by_id = {row["sample"]["sample_id"]: row for row in rows}
    for bag in bags:
        members = [by_id[sample_id] for sample_id in bag["members"]]
        details.append(
            {
                "set_id": members[0]["sample"]["set_id"],
                "candidate_difficulties": len(members),
                "member_exact_revisions": [
                    {
                        "sample_id": member["sample"]["sample_id"],
                        "beatmap_id": member["sample"]["beatmap_id"],
                        "sha256": member["sample"]["chart_sha256"],
                    }
                    for member in members
                ],
                "bag_channels": bag["channels"],
                "interpretation": (
                    "one actioned set is one multiple-instance candidate bag; no member difficulty "
                    "inherits an individual positive label"
                ),
            }
        )
    return details


def whitebox_coverage_audit(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    required = sorted(
        {
            str(name)
            for row in rows
            for name in row.get("audit", {}).get("whitebox_required_checkpoints", [])
        }
    )
    per_checkpoint = Counter()
    complete = 0
    for row in rows:
        observed = {
            str(name)
            for name in row.get("audit", {}).get("whitebox_observed_checkpoints", [])
        }
        per_checkpoint.update(observed)
        complete += bool(required and observed == set(required))
    return {
        "maps": len(rows),
        "required_checkpoints": required,
        "maps_with_exact_complete_checkpoint_coverage": complete,
        "maps_without_exact_complete_checkpoint_coverage": len(rows) - complete,
        "per_checkpoint_observed_maps": {
            name: per_checkpoint.get(name, 0) for name in required
        },
        "identity_policy": (
            "every observed checkpoint identity was canonicalized and matched to the frozen "
            "logical repo/revision plus snapshot/weights/tokenizer byte identity"
        ),
    }


_AUDIO_DEEP_REQUIRED_COHORTS = frozenset(
    {"generated_holdout", "stress_variant", "lora_robustness", "human_final_test"}
)
_AUDIO_DEEP_REQUIRED_CHANNELS = ("whitebox", "deep_fusion")


def require_audio_deep_semantic_viability(
    rows: Sequence[Mapping[str, Any]], *, phase: str
) -> dict[str, Any]:
    """Fail closed when a nominally complete audio/deep phase is unusable.

    Raw shard/seal coverage proves that the frozen checkpoints ran, but it does
    not prove that the discriminator and deep-fusion layers accepted their
    outputs.  The production incident that motivated this gate had exact 5/5
    checkpoint coverage while both learned channels abstained on every map.
    Audio-backed cohorts must therefore have exact checkpoint coverage and a
    usable white-box decision for every row before a receipt or completion
    seal can be published. Deep fusion is a calibrated two-input statistic, so
    it must be usable for every row where cheap fusion is itself inside its
    calibrated support. A strict upstream calibrated-support abstention is
    retained and audited rather than misclassified as a scoring failure.
    """

    if phase not in {"external", "final"}:
        raise ValueError(f"unsupported semantic viability phase: {phase}")
    selected = [
        row
        for row in rows
        if str(row.get("sample", {}).get("cohort")) in _AUDIO_DEEP_REQUIRED_COHORTS
    ]
    if phase == "final" and len(selected) != len(rows):
        raise FreezeError("final semantic viability gate received a non-final cohort")
    if not selected:
        raise FreezeError(f"{phase} semantic viability gate has no audio-backed rows")

    by_cohort: dict[str, dict[str, Any]] = {}
    failures: Counter[tuple[str, str]] = Counter()
    deep_eligible_maps = 0
    calibrated_upstream_abstentions = 0
    for row in selected:
        cohort = str(row["sample"]["cohort"])
        audit = row.get("audit")
        audit = audit if isinstance(audit, Mapping) else {}
        required = {
            str(name) for name in audit.get("whitebox_required_checkpoints", [])
        }
        observed = {
            str(name) for name in audit.get("whitebox_observed_checkpoints", [])
        }
        if not required or observed != required:
            failures[(cohort, "checkpoint_coverage")] += 1

        channels = row.get("channels")
        channels = channels if isinstance(channels, Mapping) else {}
        cohort_entry = by_cohort.setdefault(
            cohort,
            {
                "maps": 0,
                "exact_checkpoint_coverage_maps": 0,
                "usable_maps": {name: 0 for name in _AUDIO_DEEP_REQUIRED_CHANNELS},
                "deep_eligible_maps": 0,
                "calibrated_upstream_abstention_maps": 0,
            },
        )
        cohort_entry["maps"] += 1
        cohort_entry["exact_checkpoint_coverage_maps"] += bool(
            required and observed == required
        )
        whitebox = channels.get("whitebox")
        whitebox = whitebox if isinstance(whitebox, Mapping) else {}
        whitebox_usable = (
            whitebox.get("status") == "ok"
            and whitebox.get("decision_usable") is True
            and whitebox.get("abstain") is not True
        )
        cohort_entry["usable_maps"]["whitebox"] += bool(whitebox_usable)
        if not whitebox_usable:
            failures[(cohort, "whitebox")] += 1

        raw = row.get("raw")
        raw = raw if isinstance(raw, Mapping) else {}
        map_report = raw.get("map_only_report")
        map_report = map_report if isinstance(map_report, Mapping) else {}
        analysis = map_report.get("analysis_channels")
        analysis = analysis if isinstance(analysis, Mapping) else {}
        cheap = analysis.get("cheap_fusion_v1")
        cheap = cheap if isinstance(cheap, Mapping) else {}
        cheap_score = cheap.get("score")
        cheap_eligible = (
            cheap.get("status") == "ok"
            and cheap.get("available") is True
            and cheap.get("decision_usable") is True
            and cheap.get("calibrated") is True
            and isinstance(cheap_score, (int, float))
            and not isinstance(cheap_score, bool)
            and math.isfinite(float(cheap_score))
        )
        cheap_reasons = cheap.get("abstention_reasons")
        if isinstance(cheap_reasons, str):
            cheap_reasons = [cheap_reasons]
        cheap_reasons = (
            list(cheap_reasons)
            if isinstance(cheap_reasons, Sequence)
            and not isinstance(cheap_reasons, (str, bytes))
            else []
        )
        supported_upstream_abstention = (
            cheap.get("status") == "abstain"
            and cheap.get("available") is True
            and cheap.get("decision_usable") is False
            and cheap.get("calibrated") is False
            and cheap.get("score") is None
            and cheap_reasons
            and all(
                str(reason) == "content_v2 is outside its calibrated representation support"
                for reason in cheap_reasons
            )
        )

        deep = channels.get("deep_fusion")
        deep = deep if isinstance(deep, Mapping) else {}
        deep_usable = (
            deep.get("status") == "ok"
            and deep.get("decision_usable") is True
            and deep.get("abstain") is not True
        )
        cohort_entry["usable_maps"]["deep_fusion"] += bool(deep_usable)
        if cheap_eligible:
            deep_eligible_maps += 1
            cohort_entry["deep_eligible_maps"] += 1
            if not deep_usable:
                failures[(cohort, "deep_fusion")] += 1
        else:
            expected_deep_abstention = (
                supported_upstream_abstention
                and deep.get("status") == "abstain"
                and deep.get("decision_usable") is False
                and deep.get("abstain") is True
                and deep.get("score") is None
            )
            if not expected_deep_abstention:
                failures[(cohort, "deep_fusion_upstream_contract")] += 1
            else:
                calibrated_upstream_abstentions += 1
                cohort_entry["calibrated_upstream_abstention_maps"] += 1

    if deep_eligible_maps == 0:
        failures[(phase, "deep_fusion_no_eligible_maps")] += 1

    if failures:
        detail = ", ".join(
            f"{cohort}/{kind}={count}"
            for (cohort, kind), count in sorted(failures.items())
        )
        raise FreezeError(
            f"{phase} semantic viability gate rejected unusable required learned channels: "
            f"{detail}"
        )
    return {
        "status": "passed",
        "phase": phase,
        "required_channels": list(_AUDIO_DEEP_REQUIRED_CHANNELS),
        "audio_backed_maps": len(selected),
        "deep_eligible_maps": deep_eligible_maps,
        "calibrated_upstream_abstention_maps": calibrated_upstream_abstentions,
        "cohorts": dict(sorted(by_cohort.items())),
        "policy": (
            "every audio-backed row has exact checkpoint coverage and usable whitebox; "
            "deep_fusion is usable for every calibrated two-input eligible row; exact "
            "content_v2 calibrated-support abstentions remain explicit and audited"
        ),
    }


def summarize_system(
    *,
    external_rows: Sequence[Mapping[str, Any]],
    final_rows: Sequence[Mapping[str, Any]],
    external_audit: Mapping[str, Any],
    freeze_payload_sha256: str,
    revision_audit: Mapping[str, Any],
) -> dict[str, Any]:
    by_cohort: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in external_rows:
        by_cohort[str(row["sample"]["cohort"])].append(row)
    generated = by_cohort["generated_holdout"]
    lora = by_cohort["lora_robustness"]
    stress = by_cohort["stress_variant"]
    public_exact = by_cohort["public_exact_positive"]
    public_bags = by_cohort["public_set_candidate"]
    replacements = by_cohort["replacement_revision"]
    hard = by_cohort["verified_human_hard_negative"]

    generated_bags = _bag_rows(
        generated, key=lambda row: row["sample"]["set_id"], channels=CHANNELS
    )
    stress_by_variant: dict[str, Any] = {}
    for variant in sorted(REQUIRED_STRESS_VARIANTS):
        members = [row for row in stress if row["sample"].get("variant") == variant]
        stress_by_variant[variant] = {
            "maps": len(members),
            "source_song_clusters": len({row["sample"]["set_id"] for row in members}),
            "raw_map_metrics": channel_metrics(members),
            "source_song_cluster_metrics": channel_metrics(
                _bag_rows(members, key=lambda row: row["sample"]["set_id"], channels=CHANNELS)
            ),
        }

    lora_by_adapter: dict[str, Any] = {}
    for adapter in sorted(
        {str(row["sample"].get("adapter_name") or "") for row in lora}
    ):
        members = [row for row in lora if row["sample"].get("adapter_name") == adapter]
        set_bags = _bag_rows(
            members, key=lambda row: row["sample"]["set_id"], channels=CHANNELS
        )
        lora_by_adapter[adapter] = {
            "maps": len(members),
            "source_set_clusters": len(set_bags),
            "adapter_repository": members[0]["sample"].get("adapter_repository"),
            "adapter_revision": members[0]["sample"].get("adapter_revision"),
            "adapter_weight_sha256": members[0]["sample"].get(
                "adapter_weight_sha256"
            ),
            "config": members[0]["sample"].get("generator_config"),
            "base_model_repository": members[0]["sample"].get(
                "base_model_repository"
            ),
            "base_model_revision": members[0]["sample"].get("base_model_revision"),
            "raw_map_metrics": channel_metrics(members),
            "source_set_cluster_metrics": channel_metrics(set_bags),
            "by_seed": _stratified(members, "seed", CHANNELS),
            "by_difficulty": _stratified(members, "difficulty", CHANNELS),
        }

    def lora_cluster_strata(field: str) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for value in sorted({str(row["sample"].get(field)) for row in lora}):
            members = [row for row in lora if str(row["sample"].get(field)) == value]
            result[value] = {
                "maps": len(members),
                "source_set_clusters": len(
                    {row["sample"]["set_id"] for row in members}
                ),
                "raw_map_metrics": channel_metrics(members),
                "source_set_cluster_metrics": channel_metrics(
                    _bag_rows(
                        members,
                        key=lambda row: row["sample"]["set_id"],
                        channels=CHANNELS,
                    )
                ),
            }
        return result

    registry_hits = int(revision_audit.get("exact_registry_hits", 0))
    summary = {
        "human_final_test": {
            "maps": len(final_rows),
            "unique_set_ids": len({row["sample"]["set_id"] for row in final_rows}),
            "interpretation": "false-positive and abstention rates on the one-shot human split",
            "channel_metrics": channel_metrics(final_rows),
            "creator_cluster_audit": creator_cluster_audit(
                final_rows, freeze_payload_sha256=freeze_payload_sha256
            ),
        },
        "generated_heldout": {
            "maps": len(generated),
            "source_song_clusters": len(generated_bags),
            "interpretation": (
                "Raw map sensitivity is descriptive. Main independence unit is source song/BeatmapSetID; "
                "repeated seeds are dependent members, not extra independent samples."
            ),
            "raw_map_metrics": channel_metrics(generated),
            "source_song_cluster_metrics": channel_metrics(generated_bags),
            "by_generator_version": _stratified(generated, "generator_version", CHANNELS),
            "by_checkpoint_revision": _stratified(
                generated, "checkpoint_revision", CHANNELS
            ),
            "by_source_revision": _stratified(generated, "source_revision", CHANNELS),
            "by_difficulty": _stratified(generated, "difficulty", CHANNELS),
            "by_seed": _stratified(generated, "seed", CHANNELS),
            "by_version_checkpoint_source_difficulty_seed": _stratified(
                [
                    {
                        **row,
                        "sample": {
                            **row["sample"],
                            "joint_stratum": "|".join(
                                str(row["sample"].get(field))
                                for field in (
                                    "generator_version",
                                    "checkpoint_revision",
                                    "source_revision",
                                    "difficulty",
                                    "seed",
                                )
                            ),
                        },
                    }
                    for row in generated
                ],
                "joint_stratum",
                CHANNELS,
            ),
            "seed_audit": {
                "unique_seed_values": len({row["sample"].get("seed") for row in generated}),
                "seed_reuse_counts": dict(
                    sorted(Counter(str(row["sample"].get("seed")) for row in generated).items())
                ),
                "independence_claim": "none; seed repeats do not count as independent evidence",
            },
            "training_leakage_audit": external_audit.get("training_leakage"),
        },
        "lora_robustness_external_never_fit": {
            "configured": bool(lora),
            "maps": len(lora),
            "source_set_clusters": len({row["sample"]["set_id"] for row in lora}),
            "interpretation": (
                "Official V30/V32 style-LoRA robustness cohort preregistered before generation. "
                "The 80 map rows are repeated adapter/seed draws over ten source songs; raw rows "
                "are descriptive and source-set clustered metrics are primary. This cohort was "
                "not used for fitting, feature/threshold selection, calibration or model choice."
            ),
            "raw_map_metrics": channel_metrics(lora),
            "source_set_cluster_metrics": channel_metrics(
                _bag_rows(lora, key=lambda row: row["sample"]["set_id"], channels=CHANNELS)
            ),
            "adapter_set_clusters_treated_as_independent": False,
            "by_adapter": lora_by_adapter,
            "by_config": lora_cluster_strata("generator_config"),
            "by_base_model_revision": lora_cluster_strata("base_model_revision"),
            "lineage_and_preregistration_audit": external_audit.get("lora_robustness"),
            "never_fit_training_audit": external_audit.get("training_leakage"),
            "independence_warning": (
                "Adapter × set clusters still reuse the same ten songs across adapters; they are "
                "not 40 exchangeable independent songs."
            ),
        },
        "stress_variants": {
            "required_variants": sorted(REQUIRED_STRESS_VARIANTS),
            "coverage_complete": all(stress_by_variant[name]["maps"] > 0 for name in REQUIRED_STRESS_VARIANTS),
            "variants": stress_by_variant,
        },
        "public_exact_revision_positives": {
            "maps": len(public_exact),
            "incident_set_clusters": len({row["sample"]["set_id"] for row in public_exact}),
            "production_revision_registry": {
                "exact_hits": clopper_pearson(registry_hits, len(public_exact)),
                "interpretation": "exact frozen SHA lookup; not an algorithm-generalization result",
            },
            "blind_learned_channels": {
                "metrics": channel_metrics(public_exact, LEARNED_BLIND_CHANNELS),
                "incident_set_cluster_metrics": channel_metrics(
                    _bag_rows(
                        public_exact,
                        key=lambda row: row["sample"]["set_id"],
                        channels=LEARNED_BLIND_CHANNELS,
                    ),
                    LEARNED_BLIND_CHANNELS,
                ),
                "interpretation": (
                    "registry identity and explicit declaration are ignored; only learned-channel results "
                    "are counted. 'Blind' here means identity-blind scoring, not that these public cases "
                    "were unseen during method research."
                ),
            },
        },
        "public_set_level_candidates": {
            "sets": len({row["sample"]["set_id"] for row in public_bags}),
            "individual_positive_metrics_emitted": False,
            "bags": _public_bag_details(public_bags),
        },
        "reported_but_missing_revisions": {
            "count": len(external_audit.get("missing_reported_revisions", [])),
            "rows": list(external_audit.get("missing_reported_revisions", [])),
            "replacement_substitution": "forbidden",
        },
        "replacement_new_revisions": {
            "maps": len(replacements),
            "false_positive_and_abstention_metrics": channel_metrics(replacements),
            "set_cluster_metrics": channel_metrics(
                _bag_rows(
                    replacements,
                    key=lambda row: row["sample"]["set_id"],
                    channels=CHANNELS,
                )
            ),
            "revision_mismatch_audit": list(
                revision_audit.get("replacement_revision_mismatches", [])
            ),
            "positive_inheritance": "forbidden by exact SHA policy",
        },
        "verified_human_hard_negatives": {
            "maps": len(hard),
            "sets": len({row["sample"]["set_id"] for row in hard}),
            "false_positive_and_abstention_metrics": channel_metrics(hard),
            "set_cluster_metrics": channel_metrics(
                _bag_rows(
                    hard,
                    key=lambda row: row["sample"]["set_id"],
                    channels=CHANNELS,
                )
            ),
        },
        "decision_policy": {
            "map_only_reported_separately": True,
            "audio_deep_reported_separately": True,
            "map_or_deep_statistic_computed": False,
            "reason": (
                "OR-combining separately calibrated thresholds would create a new search statistic and "
                "invalidate the stated FPR guarantees"
            ),
        },
        "whitebox_checkpoint_coverage": {
            "human_final_test": whitebox_coverage_audit(final_rows),
            **{
                cohort: whitebox_coverage_audit(members)
                for cohort, members in sorted(by_cohort.items())
            },
        },
    }
    return summary


def _combine_phase_summaries(
    external: Mapping[str, Any], final: Mapping[str, Any]
) -> dict[str, Any]:
    """Combine summaries computed with only one large phase resident at a time."""

    result = dict(external)
    result["human_final_test"] = final["human_final_test"]
    external_coverage = external.get("whitebox_checkpoint_coverage")
    final_coverage = final.get("whitebox_checkpoint_coverage")
    if not isinstance(external_coverage, Mapping) or not isinstance(
        final_coverage, Mapping
    ):
        raise FreezeError("phase summary lacks white-box checkpoint coverage")
    coverage = dict(external_coverage)
    coverage["human_final_test"] = final_coverage["human_final_test"]
    result["whitebox_checkpoint_coverage"] = coverage
    return result


def build_lineage(root: Path, gate: Mapping[str, Any]) -> dict[str, Any]:
    payload = gate["payload"]
    artifacts = payload["artifacts"]
    model_rows: dict[str, Any] = {}
    for descriptor in artifacts["production_models"]:
        role = str(descriptor["role"])
        entry: dict[str, Any] = {
            "token": descriptor["token"],
            "sha256": descriptor["sha256"],
            "bytes": descriptor["bytes"],
        }
        path = resolve_project_token(root, descriptor["token"])
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            value = {}
        if isinstance(value, Mapping):
            calibration = value.get("calibration")
            calibration = calibration if isinstance(calibration, Mapping) else {}
            scores = calibration.get("human_scores")
            entry.update(
                {
                    "schema_version": value.get("schema_version"),
                    "model_id": value.get("model_id", value.get("registry_id")),
                    "calibration_maps": len(scores) if isinstance(scores, list) else calibration.get("maps"),
                    "minimum_conformal_p": calibration.get("minimum_conformal_p"),
                    "thresholds": calibration.get("thresholds", {}),
                    "required_checkpoints": calibration.get("required_checkpoints"),
                    "required_checkpoint_settings": calibration.get(
                        "required_checkpoint_settings"
                    ),
                    "required_checkpoint_settings_sha256": calibration.get(
                        "required_checkpoint_settings_sha256"
                    ),
                    "required_checkpoint_identities": calibration.get(
                        "required_checkpoint_identities"
                    ),
                    "required_checkpoint_identities_sha256": calibration.get(
                        "required_checkpoint_identities_sha256"
                    ),
                    "required_search_protocol": calibration.get(
                        "required_search_protocol"
                    ),
                    "required_search_protocol_sha256": calibration.get(
                        "required_search_protocol_sha256"
                    ),
                }
            )
        model_rows[role] = entry
    return {
        "freeze": {
            "payload_sha256": gate["payload_sha256"],
            "file_sha256": gate["freeze_file_sha256"],
            "schema": gate["envelope"]["schema"],
        },
        "production_models": model_rows,
        "training_reports": {
            row["role"]: {key: row[key] for key in ("token", "sha256", "bytes")}
            for row in artifacts["training_reports"]
        },
        "calibration_reports": {
            row["role"]: {key: row[key] for key in ("token", "sha256", "bytes")}
            for row in artifacts["calibration_reports"]
        },
        "input_manifests": {
            category: {
                row["role"]: {key: row[key] for key in ("token", "sha256", "bytes")}
                for row in artifacts[category]
            }
            for category in (
                "generated_heldout_manifests",
                "incident_manifests",
                "hard_negative_manifests",
            )
        }
        | (
            {
                "lora_robustness_manifests": {
                    row["role"]: {
                        key: row[key] for key in ("token", "sha256", "bytes")
                    }
                    for row in artifacts["lora_robustness_manifests"]
                }
            }
            if "lora_robustness_manifests" in artifacts
            else {}
        )
        | {
            "human_preregistered_manifest": {
                key: artifacts["human_preregistered_manifest"][key]
                for key in ("token", "sha256", "bytes")
            }
        },
        "critical_sources": {
            row["role"]: {key: row[key] for key in ("token", "sha256", "bytes")}
            for row in artifacts["critical_sources"]
        },
        "whitebox": payload["whitebox"],
        "whitebox_extraction": payload["protocol"]["whitebox_extraction"],
        "coverage": {
            "channels": list(CHANNELS),
            "blind_public_channels": list(LEARNED_BLIND_CHANNELS),
            "stress_variants": sorted(REQUIRED_STRESS_VARIANTS),
            "human_expected_maps": payload["protocol"]["expected_maps"],
        },
    }


def _gzip_jsonl_bytes(rows: Sequence[Mapping[str, Any]]) -> bytes:
    target = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=target, mtime=0, compresslevel=9) as zipped:
        for row in rows:
            line = json.dumps(
                row,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8") + b"\n"
            zipped.write(line)
    return target.getvalue()


def _same_file_bytes(left: Path, right: Path) -> bool:
    return (
        left.is_file()
        and right.is_file()
        and left.stat().st_size == right.stat().st_size
        and sha256_path(left) == sha256_path(right)
    )


def _write_gzip_jsonl_once(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    description: str,
) -> bool:
    """Stream deterministic JSONL.gz and publish it with write-once semantics."""

    destination = path.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with temporary.open("wb") as raw:
            with gzip.GzipFile(
                filename="",
                mode="wb",
                fileobj=raw,
                mtime=0,
                compresslevel=9,
            ) as zipped:
                for row in rows:
                    zipped.write(canonical_json_bytes(row))
                    zipped.write(b"\n")
            raw.flush()
            os.fsync(raw.fileno())
        if destination.exists():
            if not _same_file_bytes(temporary, destination):
                raise FreezeError(
                    f"refusing to replace a different {description}: {destination}"
                )
            return False
        try:
            os.link(temporary, destination)
            return True
        except FileExistsError:
            if not _same_file_bytes(temporary, destination):
                raise FreezeError(
                    f"a different {description} was concurrently created"
                )
            return False
        except OSError as exc:
            raise FreezeError(
                f"cannot atomically publish {description} on this filesystem: "
                f"{destination}"
            ) from exc
    finally:
        temporary.unlink(missing_ok=True)


def _write_gzip_jsonl_sources_once(
    path: Path,
    sources: Sequence[Path],
    description: str,
) -> bool:
    """Atomically concatenate sealed gzip JSONL sources with bounded memory."""

    destination = path.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with temporary.open("wb") as raw:
            with gzip.GzipFile(
                filename="",
                mode="wb",
                fileobj=raw,
                mtime=0,
                compresslevel=9,
            ) as zipped:
                for source in sources:
                    with gzip.open(source, "rb") as handle:
                        shutil.copyfileobj(handle, zipped, length=1024 * 1024)
            raw.flush()
            os.fsync(raw.fileno())
        if destination.exists():
            if not _same_file_bytes(temporary, destination):
                raise FreezeError(
                    f"refusing to replace a different {description}: {destination}"
                )
            return False
        try:
            os.link(temporary, destination)
            return True
        except FileExistsError:
            if not _same_file_bytes(temporary, destination):
                raise FreezeError(
                    f"a different {description} was concurrently created"
                )
            return False
        except OSError as exc:
            raise FreezeError(
                f"cannot atomically publish {description} on this filesystem: "
                f"{destination}"
            ) from exc
    finally:
        temporary.unlink(missing_ok=True)


def _spec_sequence_sha256(specs: Sequence[SampleSpec]) -> str:
    identities = [
        {
            "sample_id": spec.sample_id,
            "cohort": spec.cohort,
            "set_id": spec.set_id,
            "beatmap_id": spec.beatmap_id,
            "chart_sha256": spec.chart_sha256,
            "audio_sha256": spec.audio_sha256,
        }
        for spec in specs
    ]
    return _sha256_bytes(canonical_json_bytes(identities))


def _summary_memory_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Keep only fields needed for gates/statistics after detailed evidence is sealed."""

    raw = row.get("raw")
    raw = raw if isinstance(raw, Mapping) else {}
    return {
        "sample": row.get("sample"),
        "creator": row.get("creator"),
        "channels": row.get("channels"),
        "raw": {"map_only_report": raw.get("map_only_report")},
        "audit": row.get("audit"),
    }


def _read_checkpoint_rows(
    path: Path, *, compact_deep_evidence: bool = False
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise FreezeError("phase checkpoint contains a non-object row")
                rows.append(
                    _summary_memory_row(value) if compact_deep_evidence else value
                )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise FreezeError(f"phase checkpoint is unreadable: {path}") from exc
    return rows


def _phase_checkpoint_payload(
    *,
    root: Path,
    gate: Mapping[str, Any],
    phase: str,
    stage: str,
    specs: Sequence[SampleSpec],
    rows_path: Path,
) -> dict[str, Any]:
    return {
        "freeze_payload_sha256": gate["payload_sha256"],
        "freeze_file_sha256": gate["freeze_file_sha256"],
        "phase": phase,
        "stage": stage,
        "sample_count": len(specs),
        "sample_sequence_sha256": _spec_sequence_sha256(specs),
        "rows": _file_descriptor(root, rows_path),
    }


def _validate_checkpoint_rows(
    rows: Sequence[Mapping[str, Any]], specs: Sequence[SampleSpec], phase: str
) -> None:
    if len(rows) != len(specs):
        raise FreezeError(f"{phase} checkpoint row count differs from frozen samples")
    for row, spec in zip(rows, specs, strict=True):
        sample = row.get("sample")
        if not isinstance(sample, Mapping) or (
            sample.get("sample_id") != spec.sample_id
            or sample.get("cohort") != spec.cohort
            or sample.get("set_id") != spec.set_id
            or sample.get("beatmap_id") != spec.beatmap_id
            or sample.get("chart_sha256") != spec.chart_sha256
        ):
            raise FreezeError(f"{phase} checkpoint sample identity differs from freeze")


def _phase_checkpoint_paths(
    output: Path, freeze_payload_sha256: str, phase: str, stage: str
) -> tuple[Path, Path]:
    root = output.resolve() / ".checkpoints" / freeze_payload_sha256 / phase
    return root / f"{stage}.rows.jsonl.gz", root / f"{stage}.seal.json"


def _write_phase_checkpoint(
    *,
    root: Path,
    output: Path,
    gate: Mapping[str, Any],
    phase: str,
    stage: str,
    specs: Sequence[SampleSpec],
    rows: Sequence[Mapping[str, Any]],
) -> None:
    _validate_checkpoint_rows(rows, specs, phase)
    rows_path, seal_path = _phase_checkpoint_paths(
        output, str(gate["payload_sha256"]), phase, stage
    )
    _write_gzip_jsonl_once(rows_path, rows, f"{phase} {stage} checkpoint rows")
    payload = _phase_checkpoint_payload(
        root=root,
        gate=gate,
        phase=phase,
        stage=stage,
        specs=specs,
        rows_path=rows_path,
    )
    _write_json_once(
        seal_path,
        _canonical_envelope(PHASE_CHECKPOINT_SCHEMA, payload),
        f"{phase} {stage} checkpoint seal",
    )


def _load_phase_checkpoint(
    *,
    root: Path,
    output: Path,
    gate: Mapping[str, Any],
    phase: str,
    stage: str,
    specs: Sequence[SampleSpec],
    compact_deep_evidence: bool = False,
) -> list[dict[str, Any]] | None:
    rows_path, seal_path = _phase_checkpoint_paths(
        output, str(gate["payload_sha256"]), phase, stage
    )
    if not seal_path.is_file():
        if rows_path.exists():
            rows = _read_checkpoint_rows(
                rows_path, compact_deep_evidence=compact_deep_evidence
            )
            _validate_checkpoint_rows(rows, specs, phase)
            _write_json_once(
                seal_path,
                _canonical_envelope(
                    PHASE_CHECKPOINT_SCHEMA,
                    _phase_checkpoint_payload(
                        root=root,
                        gate=gate,
                        phase=phase,
                        stage=stage,
                        specs=specs,
                        rows_path=rows_path,
                    ),
                ),
                f"{phase} {stage} checkpoint seal",
            )
            print(
                f"recovered and sealed {phase} {stage} checkpoint "
                f"{len(rows)}/{len(specs)}",
                flush=True,
            )
            return rows
        return None
    seal = _load_canonical_envelope(
        seal_path, PHASE_CHECKPOINT_SCHEMA, f"{phase} {stage} checkpoint"
    )
    payload = seal["payload"]
    if (
        payload.get("freeze_payload_sha256") != gate.get("payload_sha256")
        or payload.get("freeze_file_sha256") != gate.get("freeze_file_sha256")
        or payload.get("phase") != phase
        or payload.get("stage") != stage
        or payload.get("sample_count") != len(specs)
        or payload.get("sample_sequence_sha256") != _spec_sequence_sha256(specs)
    ):
        raise FreezeError(f"{phase} {stage} checkpoint lineage differs from freeze")
    descriptor = payload.get("rows")
    if not isinstance(descriptor, Mapping):
        raise FreezeError(f"{phase} {stage} checkpoint rows descriptor is missing")
    observed_path = _verify_descriptor(root, descriptor)
    if observed_path != rows_path.resolve():
        raise FreezeError(f"{phase} {stage} checkpoint path differs from expected")
    rows = _read_checkpoint_rows(
        rows_path, compact_deep_evidence=compact_deep_evidence
    )
    _validate_checkpoint_rows(rows, specs, phase)
    print(f"reused {phase} {stage} checkpoint {len(rows)}/{len(specs)}", flush=True)
    return rows


def _write_gzip_jsonl_source_once(
    destination: Path, source: Path, description: str
) -> bool:
    """Deterministically gzip an append-only JSONL source and publish atomically."""

    destination = destination.resolve()
    source = source.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with source.open("rb") as rows, temporary.open("wb") as raw:
            with gzip.GzipFile(
                filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9
            ) as zipped:
                for line in rows:
                    if not line.endswith(b"\n"):
                        raise FreezeError(f"{description} progress has a partial row")
                    zipped.write(line)
            raw.flush()
            os.fsync(raw.fileno())
        if destination.exists():
            if not _same_file_bytes(temporary, destination):
                raise FreezeError(f"refusing to replace a different {description}")
            return False
        try:
            os.link(temporary, destination)
            return True
        except FileExistsError:
            if not _same_file_bytes(temporary, destination):
                raise FreezeError(f"a different {description} was concurrently created")
            return False
        except OSError as exc:
            raise FreezeError(f"cannot atomically publish {description}") from exc
    finally:
        temporary.unlink(missing_ok=True)


def _score_deep_with_durable_checkpoint(
    rows: list[dict[str, Any]],
    *,
    root: Path,
    output: Path,
    gate: Mapping[str, Any],
    phase: str,
    specs: Sequence[SampleSpec],
    checkpoint_snapshots: Mapping[str, Path],
    detector: Detector,
    whitebox_model_path: Path,
    checkpoint_dir: Path,
) -> list[dict[str, Any]]:
    """Score deep evidence row-by-row with an fsync'd, resumable progress log."""

    rows_path, seal_path = _phase_checkpoint_paths(
        output, str(gate["payload_sha256"]), phase, "deep_scored"
    )
    progress = rows_path.parent / ".deep_scored.rows.progress.jsonl"
    rows_path.parent.mkdir(parents=True, exist_ok=True)
    completed = 0
    if progress.is_file():
        try:
            with progress.open("rb") as handle:
                for line in handle:
                    if completed >= len(specs) or not line.endswith(b"\n"):
                        raise FreezeError(f"{phase} deep progress is not a valid prefix")
                    value = json.loads(line)
                    if not isinstance(value, dict):
                        raise FreezeError(f"{phase} deep progress contains a non-object")
                    _validate_checkpoint_rows([value], [specs[completed]], phase)
                    rows[completed] = _summary_memory_row(value)
                    completed += 1
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise FreezeError(f"{phase} deep progress is unreadable") from exc
        print(
            f"resumed {phase} deep-scored progress {completed}/{len(specs)}",
            flush=True,
        )

    with progress.open("ab") as sink:
        def completed_row(index: int, value: Mapping[str, Any]) -> None:
            if index != completed_row.next_index:
                raise FreezeError(f"{phase} deep progress order is not contiguous")
            sink.write(canonical_json_bytes(value))
            sink.write(b"\n")
            sink.flush()
            os.fsync(sink.fileno())
            rows[index] = _summary_memory_row(value)
            completed_row.next_index += 1
            if completed_row.next_index % 100 == 0 or completed_row.next_index == len(specs):
                print(
                    f"{phase} deep-scored {completed_row.next_index}/{len(specs)} persisted",
                    flush=True,
                )

        completed_row.next_index = completed  # type: ignore[attr-defined]
        score_audio_deep(
            rows,
            root=root,
            gate=gate,
            checkpoint_snapshots=checkpoint_snapshots,
            detector=detector,
            whitebox_model_path=whitebox_model_path,
            checkpoint_dir=checkpoint_dir,
            completed_row_sink=completed_row,
            completed_prefix=completed,
        )
    if completed_row.next_index != len(specs):  # type: ignore[attr-defined]
        raise FreezeError(f"{phase} deep progress ended before all rows were persisted")
    _validate_checkpoint_rows(rows, specs, phase)
    _write_gzip_jsonl_source_once(
        rows_path, progress, f"{phase} deep-scored checkpoint rows"
    )
    _write_json_once(
        seal_path,
        _canonical_envelope(
            PHASE_CHECKPOINT_SCHEMA,
            _phase_checkpoint_payload(
                root=root,
                gate=gate,
                phase=phase,
                stage="deep_scored",
                specs=specs,
                rows_path=rows_path,
            ),
        ),
        f"{phase} deep-scored checkpoint seal",
    )
    progress.unlink(missing_ok=True)
    return rows


def _publish_existing_file_once(source: Path, destination: Path, description: str) -> None:
    """Publish an immutable checkpoint file without decoding/re-encoding its rows."""

    source = source.resolve()
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if not _same_file_bytes(source, destination):
            raise FreezeError(f"refusing to replace a different {description}")
        return
    try:
        os.link(source, destination)
        return
    except FileExistsError:
        if not _same_file_bytes(source, destination):
            raise FreezeError(f"a different {description} was concurrently created")
        return
    except OSError:
        pass
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with source.open("rb") as incoming, temporary.open("wb") as outgoing:
            shutil.copyfileobj(incoming, outgoing, length=8 * 1024 * 1024)
            outgoing.flush()
            os.fsync(outgoing.fileno())
        os.link(temporary, destination)
    except FileExistsError:
        if not _same_file_bytes(source, destination):
            raise FreezeError(f"a different {description} was concurrently created")
    finally:
        temporary.unlink(missing_ok=True)


def _score_map_with_checkpoints(
    *,
    root: Path,
    output: Path,
    gate: Mapping[str, Any],
    phase: str,
    specs: Sequence[SampleSpec],
    detector: Detector,
    score_map: Callable[..., list[dict[str, Any]]],
    chunk_size: int = 100,
) -> list[dict[str, Any]]:
    """Score map-only features in small, independently sealed chunks."""

    if chunk_size < 1:
        raise FreezeError("map-only checkpoint chunk size must be positive")
    rows: list[dict[str, Any]] = []
    for chunk_index, offset in enumerate(range(0, len(specs), chunk_size)):
        chunk_specs = list(specs[offset : offset + chunk_size])
        stage = f"map_only_chunk_{chunk_index:04d}"
        chunk_rows = _load_phase_checkpoint(
            root=root,
            output=output,
            gate=gate,
            phase=phase,
            stage=stage,
            specs=chunk_specs,
        )
        if chunk_rows is None:
            chunk_rows = score_map(chunk_specs, detector=detector)
            _write_phase_checkpoint(
                root=root,
                output=output,
                gate=gate,
                phase=phase,
                stage=stage,
                specs=chunk_specs,
                rows=chunk_rows,
            )
            print(
                f"checkpointed {phase} map-only "
                f"{offset + len(chunk_specs)}/{len(specs)}",
                flush=True,
            )
        rows.extend(chunk_rows)
    _validate_checkpoint_rows(rows, specs, phase)
    _write_phase_checkpoint(
        root=root,
        output=output,
        gate=gate,
        phase=phase,
        stage="map_only",
        specs=specs,
        rows=rows,
    )
    return rows


def _csv_bytes(rows: Sequence[Mapping[str, Any]]) -> bytes:
    target = io.StringIO(newline="")
    fields = [
        "phase",
        "cohort",
        "sample_id",
        "set_id",
        "beatmap_id",
        "sha256",
        "creator",
        "generator_version",
        "checkpoint_revision",
        "source_revision",
        "difficulty",
        "seed",
        "variant",
        "adapter_name",
        "generator_config",
        "adapter_revision",
        "base_model_revision",
        "never_fit",
        "label",
        "revision_verdict",
        "channel",
        "status",
        "decision_usable",
        "score",
        "human_null_p_value",
        "high",
        "elevated_or_higher",
        "abstain",
        "abstention_reasons",
        "registry_status",
        "registry_exact_match",
        "manifest_known_range_ms",
        "manifest_known_range_usage",
        "whitebox_search_protocol_sha256",
        "whitebox_selected_intervals_ms",
        "whitebox_content_model_id",
        "whitebox_content_model_sha256",
        "whitebox_selection_policy",
        "whitebox_settings",
    ]
    writer = csv.DictWriter(target, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        sample = row["sample"]
        registry = row["raw"]["map_only_report"].get("analysis_channels", {}).get(
            "public_revision_registry", {}
        )
        registry = registry if isinstance(registry, Mapping) else {}
        whitebox_result = row["raw"].get("whitebox_result")
        whitebox_result = (
            whitebox_result if isinstance(whitebox_result, Mapping) else {}
        )
        selection = whitebox_result.get("candidate_interval_selection")
        selection = selection if isinstance(selection, Mapping) else {}
        audit = row.get("audit")
        audit = audit if isinstance(audit, Mapping) else {}
        for channel in CHANNELS:
            outcome = row["channels"][channel]
            writer.writerow(
                {
                    "phase": "final" if sample["cohort"] == "human_final_test" else "external",
                    "cohort": sample["cohort"],
                    "sample_id": sample["sample_id"],
                    "set_id": sample["set_id"],
                    "beatmap_id": sample.get("beatmap_id"),
                    "sha256": sample["chart_sha256"],
                    "creator": row.get("creator"),
                    "generator_version": sample.get("generator_version"),
                    "checkpoint_revision": sample.get("checkpoint_revision"),
                    "source_revision": sample.get("source_revision"),
                    "difficulty": sample.get("difficulty"),
                    "seed": sample.get("seed"),
                    "variant": sample.get("variant"),
                    "adapter_name": sample.get("adapter_name"),
                    "generator_config": sample.get("generator_config"),
                    "adapter_revision": sample.get("adapter_revision"),
                    "base_model_revision": sample.get("base_model_revision"),
                    "never_fit": sample.get("never_fit"),
                    "label": sample.get("label"),
                    "revision_verdict": sample.get("revision_verdict"),
                    "channel": channel,
                    "status": outcome.get("status"),
                    "decision_usable": outcome.get("decision_usable"),
                    "score": outcome.get("score"),
                    "human_null_p_value": outcome.get("human_null_p_value"),
                    "high": outcome.get("high"),
                    "elevated_or_higher": outcome.get("elevated"),
                    "abstain": outcome.get("abstain"),
                    "abstention_reasons": " | ".join(outcome.get("abstention_reasons", [])),
                    "registry_status": registry.get("status"),
                    "registry_exact_match": registry.get("exact_match"),
                    "manifest_known_range_ms": json.dumps(
                        audit.get("manifest_known_range_ms"),
                        separators=(",", ":"),
                    ),
                    "manifest_known_range_usage": audit.get(
                        "manifest_known_range_usage"
                    ),
                    "whitebox_search_protocol_sha256": whitebox_result.get(
                        "search_protocol_sha256"
                    ),
                    "whitebox_selected_intervals_ms": json.dumps(
                        selection.get("intervals_ms"),
                        separators=(",", ":"),
                    ),
                    "whitebox_content_model_id": selection.get("content_model_id"),
                    "whitebox_content_model_sha256": selection.get(
                        "content_model_sha256"
                    ),
                    "whitebox_selection_policy": json.dumps(
                        selection.get("selection_policy"),
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                    "whitebox_settings": json.dumps(
                        whitebox_result.get("settings"),
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                }
            )
    return target.getvalue().encode("utf-8-sig")


def _write_csv_gzip_sources_once(
    path: Path,
    sources: Sequence[Path],
    description: str,
) -> bool:
    """Write the evaluation CSV from sealed JSONL.gz sources in bounded batches."""

    destination = path.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    first = True
    batch: list[dict[str, Any]] = []

    def flush(handle: Any) -> None:
        nonlocal first
        if not batch:
            return
        data = _csv_bytes(batch)
        if not first:
            newline = data.find(b"\n")
            if newline < 0:
                raise FreezeError("evaluation CSV batch lacks a header line")
            data = data[newline + 1 :]
        handle.write(data)
        first = False
        batch.clear()

    try:
        with os.fdopen(descriptor, "wb") as handle:
            for source in sources:
                try:
                    with gzip.open(source, "rt", encoding="utf-8") as rows:
                        for line in rows:
                            value = json.loads(line)
                            if not isinstance(value, dict):
                                raise FreezeError(
                                    "evaluation row source contains a non-object"
                                )
                            batch.append(value)
                            if len(batch) >= 4:
                                flush(handle)
                except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                    raise FreezeError(
                        f"evaluation row source is unreadable: {source}"
                    ) from exc
            flush(handle)
            handle.flush()
            os.fsync(handle.fileno())
        if destination.exists():
            if not _same_file_bytes(temporary, destination):
                raise FreezeError(
                    f"refusing to replace a different {description}: {destination}"
                )
            return False
        try:
            os.link(temporary, destination)
            return True
        except FileExistsError:
            if not _same_file_bytes(temporary, destination):
                raise FreezeError(
                    f"a different {description} was concurrently created"
                )
            return False
        except OSError as exc:
            raise FreezeError(
                f"cannot atomically publish {description} on this filesystem: "
                f"{destination}"
            ) from exc
    finally:
        temporary.unlink(missing_ok=True)


def _percent(interval: Mapping[str, Any] | None) -> str:
    if not interval or interval.get("rate") is None:
        return "n/a"
    rate = 100 * float(interval["rate"])
    low = 100 * float(interval["two_sided"]["lower"])
    high = 100 * float(interval["two_sided"]["upper"])
    upper = 100 * float(interval["one_sided_upper"])
    return f"{rate:.3f}% (95% CP {low:.3f}–{high:.3f}%; one-sided upper {upper:.3f}%)"


def render_markdown(report: Mapping[str, Any]) -> str:
    summary = report["summary"]
    lineage = report["lineage"]
    final = summary["human_final_test"]
    lines = [
        "# 冻结系统一次性评估报告",
        "",
        f"- Freeze payload SHA-256: `{lineage['freeze']['payload_sha256']}`",
        f"- Final human maps / unique sets: {final['maps']} / {final['unique_set_ids']}",
        "- map-only 与 audio/deep 始终分栏；本报告没有计算二者的 OR。",
        "- 分数是冻结统计量，不是 AI 作者概率。弃权不等于判定为人类。",
        "",
        "## Final human：误报与弃权",
        "",
        "| 通道 | High FPR（全部 map） | Elevated-or-higher FPR（全部 map） | 弃权率 |",
        "|---|---:|---:|---:|",
    ]
    for channel in CHANNELS:
        metric = final["channel_metrics"][channel]
        lines.append(
            "| {channel} | {high} | {elevated} | {abstain} |".format(
                channel=channel,
                high=_percent(metric["high"]["operational_all_maps"]),
                elevated=_percent(metric["elevated_or_higher"]["operational_all_maps"]),
                abstain=_percent(metric["abstention"]),
            )
        )
    cluster = final["creator_cluster_audit"]
    lines.extend(
        [
            "",
            "## Creator 依赖审计",
            "",
            f"Unique creators: {cluster['unique_creators']}；最大 creator cluster: {cluster['maximum_creator_cluster']} maps。",
            "",
            cluster["np_assumption"],
            "",
            "## Generated heldout（source-song cluster 为主）",
            "",
            "| 通道 | High cluster sensitivity | Elevated-or-higher cluster sensitivity | Cluster abstention |",
            "|---|---:|---:|---:|",
        ]
    )
    generated = summary["generated_heldout"]["source_song_cluster_metrics"]
    for channel in CHANNELS:
        metric = generated[channel]
        lines.append(
            f"| {channel} | {_percent(metric['high']['operational_all_maps'])} | "
            f"{_percent(metric['elevated_or_higher']['operational_all_maps'])} | "
            f"{_percent(metric['abstention'])} |"
        )
    leakage = summary["generated_heldout"].get("training_leakage_audit") or {}
    if leakage:
        lines.extend(["", f"Training leakage audit: {leakage.get('outcome')}。"]) 
    lora = summary["lora_robustness_external_never_fit"]
    lines.extend(["", "## Official V30/V32 LoRA external never-fit robustness", ""])
    if not lora["configured"]:
        lines.append("该可选 cohort 未配置；生产 freeze 必须配置后才能形成完整最终报告。")
    else:
        lines.extend(
            [
                f"{lora['maps']} maps / {lora['source_set_clusters']} source-song clusters。"
                "四种 V30/V32 adapter 和两个 seed 重复使用同十首歌，因此主读数按 set 聚类；"
                "原始 80 行不是 80 个独立 song。",
                "",
                "| Config | Adapter | 通道 | High set-cluster sensitivity | Elevated-or-higher | Cluster abstention |",
                "|---|---|---|---:|---:|---:|",
            ]
        )
        for adapter, adapter_entry in lora["by_adapter"].items():
            for channel in CHANNELS:
                metric = adapter_entry["source_set_cluster_metrics"][channel]
                lines.append(
                    f"| {adapter_entry.get('config')} | {adapter} | {channel} | "
                    f"{_percent(metric['high']['operational_all_maps'])} | "
                    f"{_percent(metric['elevated_or_higher']['operational_all_maps'])} | "
                    f"{_percent(metric['abstention'])} |"
                )
        lora_audit = lora.get("lineage_and_preregistration_audit") or {}
        lines.extend(
            [
                "",
                "Never-fit audit: preregistration、四份 adapter manifest、80 个 output/audio/reference "
                "SHA、base/adapter revision 与 frozen training row overlap 均需通过；"
                f"configured={lora_audit.get('configured')}。",
                "",
                lora["independence_warning"],
            ]
        )
    lines.extend(
        [
            "",
            "## Stress variants",
            "",
            "| Variant | Maps | Source-song clusters | map-only high | deep high |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for variant, entry in summary["stress_variants"]["variants"].items():
        map_metric = entry["raw_map_metrics"]["map_only_complete"]
        deep_metric = entry["raw_map_metrics"]["deep_fusion"]
        lines.append(
            f"| {variant} | {entry['maps']} | {entry['source_song_clusters']} | "
            f"{_percent(map_metric['high']['operational_all_maps'])} | "
            f"{_percent(deep_metric['high']['operational_all_maps'])} |"
        )
    public = summary["public_exact_revision_positives"]
    lines.extend(
        [
            "",
            "## Public positives：registry 与 blind learned 分离",
            "",
            f"Production exact-revision registry: {_percent(public['production_revision_registry']['exact_hits'])}。",
            "",
            "Blind learned-channel 指标完全忽略 registry 与声明，但这里只表示 identity-blind；这些公开案例在方法研究期可见，并非统计意义上的未见盲测。逐通道原始结果见 JSON/JSONL。",
            "",
            "## Missing / replacement / hard negatives",
            "",
            f"- Reported-but-missing revisions: {summary['reported_but_missing_revisions']['count']}（没有用 replacement 替补）。",
            f"- Replacement/new revisions: {summary['replacement_new_revisions']['maps']}；精确 SHA 不继承阳性。",
            f"- Verified-human hard negatives: {summary['verified_human_hard_negatives']['maps']} maps。",
            "",
            "## 冻结模型与校准 lineage",
            "",
            "| Role | Model ID | Artifact SHA-256 | Calibration maps | Minimum conformal p |",
            "|---|---|---|---:|---:|",
        ]
    )
    for role, model in sorted(lineage["production_models"].items()):
        lines.append(
            f"| {role} | {model.get('model_id')} | `{model['sha256']}` | "
            f"{model.get('calibration_maps')} | {model.get('minimum_conformal_p')} |"
        )
    whitebox_extraction = lineage.get("whitebox_extraction")
    whitebox_extraction = (
        whitebox_extraction if isinstance(whitebox_extraction, Mapping) else {}
    )
    search_protocol = whitebox_extraction.get("required_search_protocol", {})
    search_candidate = (
        search_protocol.get("candidate_interval_selection", {})
        if isinstance(search_protocol, Mapping)
        else {}
    )
    search_execution = (
        search_protocol.get("execution", {})
        if isinstance(search_protocol, Mapping)
        else {}
    )
    lines.extend(
        [
            "",
            "## Frozen white-box searched statistic",
            "",
            "All audio cohorts use this same label-free candidate proposal. "
            "Manifest known ranges are retained only for localization audit and never control scoring.",
            "",
            f"- Search protocol SHA-256: `"
            f"{whitebox_extraction.get('required_search_protocol_sha256')}`",
            f"- Content model: `{search_candidate.get('content_model_id')}` / "
            f"`{search_candidate.get('content_model_sha256')}`",
            f"- Candidate parameters: `"
            f"{json.dumps(search_candidate.get('parameters', {}), sort_keys=True)}`",
            f"- Window policy: `"
            f"{json.dumps(search_candidate.get('selection_policy', {}), sort_keys=True)}`",
            f"- Execution: `{json.dumps(search_execution, sort_keys=True)}`",
        ]
    )
    lines.extend(
        [
            "",
            "## 文件说明",
            "",
            "- `evaluation_summary.json`: 机器可读汇总、全部区间、分层、identity 与 audit lineage。",
            "- `evaluation_rows.jsonl.gz`: 每张图的完整 map report、逐通道阈值/p-value/弃权原因、whitebox/deep 明细。",
            "- `evaluation_rows.csv`: 便于筛选的人类审计表（每张图 × 每通道）。",
            "- `completion.seal.json`: 将以上文件、authorization、claim 与 freeze SHA 不可变绑定。",
            "",
        ]
    )
    return "\n".join(lines)


def _output_paths(output_dir: Path) -> dict[str, Path]:
    root = output_dir.resolve()
    return {
        "external_rows": root / "external_rows.jsonl.gz",
        "external_summary": root / "external_summary.json",
        "external_receipt": root / "external.receipt.json",
        "rows": root / "evaluation_rows.jsonl.gz",
        "summary": root / "evaluation_summary.json",
        "csv": root / "evaluation_rows.csv",
        "markdown": root / "EVALUATION_REPORT.md",
        "completion": root / "completion.seal.json",
    }


def _verify_completion(
    *, root: Path, path: Path, gate: Mapping[str, Any], authorization_path: Path
) -> dict[str, Any]:
    envelope = _load_canonical_envelope(
        path, COMPLETION_SEAL_SCHEMA, "evaluation completion seal"
    )
    payload = envelope["payload"]
    if payload.get("freeze_payload_sha256") != gate.get("payload_sha256"):
        raise FreezeError("completion seal belongs to a different freeze")
    if payload.get("authorization_sha256") != sha256_path(authorization_path):
        raise FreezeError("completion seal belongs to a different authorization")
    authorization = _load_canonical_envelope(
        authorization_path,
        AUTHORIZATION_SCHEMA,
        "final-evaluation authorization",
    )
    authorization_freeze_token = authorization["payload"].get("freeze_token")
    if payload.get("freeze_token") != authorization_freeze_token:
        raise FreezeError("completion seal freeze path lineage does not match authorization")
    files = payload.get("files")
    if not isinstance(files, Mapping) or set(files) != {
        "evaluation_rows_jsonl_gz",
        "evaluation_summary_json",
        "evaluation_rows_csv",
        "evaluation_report_markdown",
        "external_receipt",
        "one_shot_claim",
    }:
        raise FreezeError("completion seal has incomplete output coverage")
    for descriptor in files.values():
        if not isinstance(descriptor, Mapping):
            raise FreezeError("completion seal contains a malformed file descriptor")
        _verify_descriptor(root, descriptor)
    viability = payload.get("semantic_viability")
    viability = viability if isinstance(viability, Mapping) else {}
    external_viability = viability.get("external")
    final_viability = viability.get("final")
    if (
        not isinstance(external_viability, Mapping)
        or external_viability.get("status") != "passed"
        or not isinstance(final_viability, Mapping)
        or final_viability.get("status") != "passed"
    ):
        raise FreezeError("completion seal lacks passed external/final semantic viability gates")
    claim_path = _verify_descriptor(root, files["one_shot_claim"])
    expected_claim_path = global_claim_path(root, str(gate.get("payload_sha256") or ""))
    if claim_path != expected_claim_path:
        raise FreezeError("completion seal does not reference the global one-shot claim")
    claim = _load_canonical_envelope(
        claim_path, CLAIM_SCHEMA, "one-shot evaluation claim"
    )
    claim_authorization = claim["payload"].get("authorization")
    claim_authorization = (
        claim_authorization if isinstance(claim_authorization, Mapping) else {}
    )
    if (
        claim["payload"].get("freeze_payload_sha256") != gate.get("payload_sha256")
        or claim["payload"].get("freeze_token") != authorization_freeze_token
        or claim_authorization.get("sha256") != sha256_path(authorization_path)
    ):
        raise FreezeError("completion claim lineage does not match freeze/authorization")
    receipt_path = _verify_descriptor(root, files["external_receipt"])
    if canonical_json_bytes(claim["payload"].get("external_receipt")) != canonical_json_bytes(
        files["external_receipt"]
    ):
        raise FreezeError("completion external receipt differs from the one-shot claim")
    receipt = _load_canonical_envelope(
        receipt_path, EXTERNAL_RECEIPT_SCHEMA, "external evaluation receipt"
    )
    if receipt["payload"].get("freeze_payload_sha256") != gate.get("payload_sha256"):
        raise FreezeError("external receipt belongs to a different freeze")
    receipt_viability = receipt["payload"].get("semantic_viability")
    if not isinstance(receipt_viability, Mapping) or receipt_viability.get("status") != "passed":
        raise FreezeError("external receipt lacks a passed semantic viability gate")
    receipt_files = receipt["payload"].get("files")
    if not isinstance(receipt_files, Mapping) or set(receipt_files) != {"rows", "summary"}:
        raise FreezeError("external receipt has incomplete file coverage")
    for descriptor in receipt_files.values():
        if not isinstance(descriptor, Mapping):
            raise FreezeError("external receipt contains a malformed descriptor")
        _verify_descriptor(root, descriptor)
    return envelope


def verify_claim_bindings(
    *,
    root: Path,
    claim: Mapping[str, Any],
    gate: Mapping[str, Any],
    authorization_path: Path,
    external_receipt_path: Path,
) -> None:
    payload = claim.get("payload")
    if not isinstance(payload, Mapping):
        raise FreezeError("one-shot claim payload is absent")
    if payload.get("freeze_payload_sha256") != gate.get("payload_sha256"):
        raise FreezeError("one-shot claim belongs to a different freeze")
    authorization = _load_canonical_envelope(
        authorization_path,
        AUTHORIZATION_SCHEMA,
        "final-evaluation authorization",
    )
    if payload.get("freeze_token") != authorization["payload"].get("freeze_token"):
        raise FreezeError("one-shot claim freeze path lineage differs from authorization")
    if canonical_json_bytes(payload.get("authorization")) != canonical_json_bytes(
        _file_descriptor(root, authorization_path)
    ):
        raise FreezeError("authorization changed after one-shot consumption")
    if canonical_json_bytes(payload.get("external_receipt")) != canonical_json_bytes(
        _file_descriptor(root, external_receipt_path)
    ):
        raise FreezeError("external receipt changed after one-shot consumption")


def consume_authorization_once(
    *,
    root: Path,
    claim_path: Path,
    gate: Mapping[str, Any],
    authorization_path: Path,
    authorization: Mapping[str, Any],
    external_receipt_path: Path,
) -> dict[str, Any]:
    if claim_path.exists():
        raise FreezeError("one-shot authorization has already been consumed")
    payload = {
        "action": "final_human_opening_authorized_after_external_receipt",
        "freeze_token": authorization["payload"]["freeze_token"],
        "freeze_payload_sha256": gate["payload_sha256"],
        "freeze_file_sha256": gate["freeze_file_sha256"],
        "authorization": _file_descriptor(root, authorization_path),
        "authorization_payload_sha256": authorization["payload_sha256"],
        "external_receipt": _file_descriptor(root, external_receipt_path),
        "final_audio_manifest": dict(authorization["payload"]["final_audio_manifest"]),
        "final_audio_manifest_seal": dict(
            authorization["payload"]["final_audio_manifest_seal"]
        ),
        "irreversible": True,
        "interrupted_run_policy": (
            "resume is permitted only with the same verified claim/freeze and the frozen, "
            "hash-bound phase checkpoints; completed runs remain read-only"
        ),
    }
    envelope = _canonical_envelope(CLAIM_SCHEMA, payload)
    created = _write_json_once(claim_path, envelope, "one-shot evaluation claim")
    if not created:
        raise FreezeError("one-shot authorization was concurrently consumed")
    return envelope


def _external_summary(
    rows: Sequence[Mapping[str, Any]], audit: Mapping[str, Any], gate: Mapping[str, Any]
) -> dict[str, Any]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["sample"]["cohort"]].append(row)
    return {
        "schema": "osu-ai-detector.external-evaluation-phase/v1",
        "freeze_payload_sha256": gate["payload_sha256"],
        "final_data_opened": False,
        "phase_complete": True,
        "cohorts": {
            cohort: {"maps": len(members), "channel_metrics": channel_metrics(members)}
            for cohort, members in sorted(grouped.items())
        },
        "audit": dict(audit),
        "map_or_deep_statistic_computed": False,
    }


def _assert_no_final_external_overlap(
    external_specs: Sequence[SampleSpec], final_specs: Sequence[SampleSpec]
) -> None:
    external_hashes = {spec.chart_sha256 for spec in external_specs}
    final_hashes = {spec.chart_sha256 for spec in final_specs}
    overlap = sorted(external_hashes & final_hashes)
    if overlap:
        raise FreezeError(f"final exact revisions leaked into external cohorts: {overlap[:5]}")
    set_overlap = sorted(
        {spec.set_id for spec in external_specs} & {spec.set_id for spec in final_specs}
    )
    if set_overlap:
        raise FreezeError(f"final BeatmapSetIDs leaked into external cohorts: {set_overlap[:5]}")
    external_ids = {
        (spec.set_id, spec.beatmap_id)
        for spec in external_specs
        if spec.beatmap_id is not None
    }
    final_ids = {(spec.set_id, spec.beatmap_id) for spec in final_specs}
    identity_overlap = sorted(external_ids & final_ids)
    if identity_overlap:
        raise FreezeError(
            f"final set/map identities leaked into external cohorts: {identity_overlap[:5]}"
        )


def run_evaluation(
    *,
    root: Path,
    freeze_path: Path,
    checkpoint_snapshots: Mapping[str, Path],
    final_audio_manifest: Path,
    authorization_path: Path,
    output_dir: Path,
    evaluator_path: Path | None = None,
    score_map: Callable[..., list[dict[str, Any]]] = score_map_only,
    score_deep: Callable[..., None] = score_audio_deep,
) -> dict[str, Any]:
    """Execute external-first then exactly one final-human phase."""

    root = root.resolve()
    evaluator = (evaluator_path or Path(__file__)).resolve()
    output = output_dir.expanduser().resolve()
    project_token(root, output)
    paths = _output_paths(output)
    gate = verify_freeze(
        freeze_path,
        root=root,
        consumer_role="final_evaluator",
        consumer_path=evaluator,
        checkpoint_snapshots=checkpoint_snapshots,
        require_checkpoint_snapshots=True,
    )
    require_production_lora_profile(gate)
    paths["claim"] = global_claim_path(root, gate["payload_sha256"])
    authorization = verify_authorization(
        root=root,
        freeze_path=freeze_path,
        authorization_path=authorization_path,
        gate=gate,
        final_audio_manifest=final_audio_manifest,
        output_dir=output,
    )

    # Completed reruns are read-only seal verification.  In particular, this
    # path never parses the final manifest or opens a final chart/audio file.
    if paths["completion"].is_file():
        completion = _verify_completion(
            root=root,
            path=paths["completion"],
            gate=gate,
            authorization_path=authorization_path,
        )
        return {
            "status": "already_complete_verified_read_only",
            "completion": completion,
            "final_data_reopened": False,
        }
    if paths["claim"].is_file() and not paths["external_receipt"].is_file():
        raise FreezeError(
            "one-shot authorization was consumed for another or incomplete output "
            "directory; verified resume checkpoints are unavailable"
        )
    # Phase 1: every external input is parsed and byte-verified before any
    # final record is opened.  Scoring itself is deterministic and frozen.
    external_specs, external_audit = load_external_specs(root=root, gate=gate)
    detector, whitebox_model_path = _detector(root, gate)
    external_rows = _load_phase_checkpoint(
        root=root,
        output=output,
        gate=gate,
        phase="external",
        stage="deep_scored",
        specs=external_specs,
        compact_deep_evidence=(score_deep is score_audio_deep),
    )
    if external_rows is None:
        external_rows = _load_phase_checkpoint(
            root=root,
            output=output,
            gate=gate,
            phase="external",
            stage="map_only",
            specs=external_specs,
        )
        if external_rows is None:
            external_rows = _score_map_with_checkpoints(
                root=root,
                output=output,
                gate=gate,
                phase="external",
                specs=external_specs,
                detector=detector,
                score_map=score_map,
            )
        external_whitebox_dir = (
            output
            / ".checkpoints"
            / str(gate["payload_sha256"])
            / "external"
            / "whitebox"
        )
        if score_deep is score_audio_deep:
            external_rows = _score_deep_with_durable_checkpoint(
                external_rows,
                root=root,
                output=output,
                gate=gate,
                phase="external",
                specs=external_specs,
                checkpoint_snapshots=checkpoint_snapshots,
                detector=detector,
                whitebox_model_path=whitebox_model_path,
                checkpoint_dir=external_whitebox_dir,
            )
        else:
            score_deep(
                external_rows,
                root=root,
                gate=gate,
                checkpoint_snapshots=checkpoint_snapshots,
                detector=detector,
                whitebox_model_path=whitebox_model_path,
                checkpoint_dir=external_whitebox_dir,
            )
            _write_phase_checkpoint(
                root=root,
                output=output,
                gate=gate,
                phase="external",
                stage="deep_scored",
                specs=external_specs,
                rows=external_rows,
            )
    external_revision_audit = verify_public_revision_semantics(external_rows)
    external_viability = require_audio_deep_semantic_viability(
        external_rows, phase="external"
    )
    external_audit = dict(external_audit) | {
        "revision_identity": external_revision_audit,
        "semantic_viability": external_viability,
        "phase_order": 1,
        "final_data_opened": False,
    }
    external_checkpoint_rows, _ = _phase_checkpoint_paths(
        output, str(gate["payload_sha256"]), "external", "deep_scored"
    )
    if score_deep is score_audio_deep:
        _publish_existing_file_once(
            external_checkpoint_rows, paths["external_rows"], "external evaluation rows"
        )
    else:
        _write_gzip_jsonl_once(
            paths["external_rows"], external_rows, "external evaluation rows"
        )
    _write_json_once(
        paths["external_summary"],
        _external_summary(external_rows, external_audit, gate),
        "external evaluation summary",
    )
    external_receipt_payload = {
        "freeze_payload_sha256": gate["payload_sha256"],
        "freeze_file_sha256": gate["freeze_file_sha256"],
        "phase": "generated_public_hard_negative_complete_before_final",
        "final_data_opened": False,
        "files": {
            "rows": _file_descriptor(root, paths["external_rows"]),
            "summary": _file_descriptor(root, paths["external_summary"]),
        },
        "cohort_counts": external_audit["cohort_counts"],
        "semantic_viability": external_viability,
    }
    external_receipt = _canonical_envelope(
        EXTERNAL_RECEIPT_SCHEMA, external_receipt_payload
    )
    _write_json_once(
        paths["external_receipt"], external_receipt, "external evaluation receipt"
    )
    # The external deep rows are several GiB once decoded.  Compute every
    # external-only statistic now, then release them before opening/scoring the
    # final phase.  The immutable external checkpoint and published rows remain
    # the canonical detailed evidence.
    external_system_summary = summarize_system(
        external_rows=external_rows,
        final_rows=[],
        external_audit=external_audit,
        freeze_payload_sha256=gate["payload_sha256"],
        revision_audit=external_revision_audit,
    )
    del external_rows
    gc.collect()

    # Re-hash every frozen file and both opaque final inputs after external
    # results exist.  No threshold/model/report rule can be changed in between.
    gate = verify_freeze(
        freeze_path,
        root=root,
        consumer_role="final_evaluator",
        consumer_path=evaluator,
        checkpoint_snapshots=checkpoint_snapshots,
        require_checkpoint_snapshots=True,
    )
    require_production_lora_profile(gate)
    authorization = verify_authorization(
        root=root,
        freeze_path=freeze_path,
        authorization_path=authorization_path,
        gate=gate,
        final_audio_manifest=final_audio_manifest,
        output_dir=output,
    )
    # Reload every pure-Python production artifact after the second hash pass;
    # final scoring never reuses model objects instantiated for the external
    # phase.
    detector, whitebox_model_path = _detector(root, gate)
    if paths["claim"].is_file():
        claim = _load_canonical_envelope(
            paths["claim"], CLAIM_SCHEMA, "one-shot evaluation claim"
        )
        verify_claim_bindings(
            root=root,
            claim=claim,
            gate=gate,
            authorization_path=authorization_path,
            external_receipt_path=paths["external_receipt"],
        )
        print("resuming verified final phase after existing one-shot claim", flush=True)
    else:
        claim = consume_authorization_once(
            root=root,
            claim_path=paths["claim"],
            gate=gate,
            authorization_path=authorization_path,
            authorization=authorization,
            external_receipt_path=paths["external_receipt"],
        )

    # Phase 2: this is the first evaluator operation that parses the final
    # manifest/preregistration and opens final chart/audio bytes.
    validated_final = validate_final_audio_manifest(
        final_audio_manifest, root=root, gate=gate
    )
    final_specs = final_specs_from_validated(validated_final)
    expected = int(gate["payload"]["protocol"]["expected_maps"])
    validate_final_specs(final_specs, expected=expected)
    _assert_no_final_external_overlap(external_specs, final_specs)
    final_training_leakage = audit_final_training_overlap(
        root=root, gate=gate, final_specs=final_specs
    )
    final_rows = _load_phase_checkpoint(
        root=root,
        output=output,
        gate=gate,
        phase="final",
        stage="deep_scored",
        specs=final_specs,
        compact_deep_evidence=(score_deep is score_audio_deep),
    )
    if final_rows is None:
        final_rows = _load_phase_checkpoint(
            root=root,
            output=output,
            gate=gate,
            phase="final",
            stage="map_only",
            specs=final_specs,
        )
        if final_rows is None:
            final_rows = _score_map_with_checkpoints(
                root=root,
                output=output,
                gate=gate,
                phase="final",
                specs=final_specs,
                detector=detector,
                score_map=score_map,
            )
            verify_final_human_semantics(final_rows)
        else:
            verify_final_human_semantics(final_rows)
        final_whitebox_dir = (
            output
            / ".checkpoints"
            / str(gate["payload_sha256"])
            / "final"
            / "whitebox"
        )
        if score_deep is score_audio_deep:
            final_rows = _score_deep_with_durable_checkpoint(
                final_rows,
                root=root,
                output=output,
                gate=gate,
                phase="final",
                specs=final_specs,
                checkpoint_snapshots=checkpoint_snapshots,
                detector=detector,
                whitebox_model_path=whitebox_model_path,
                checkpoint_dir=final_whitebox_dir,
            )
        else:
            score_deep(
                final_rows,
                root=root,
                gate=gate,
                checkpoint_snapshots=checkpoint_snapshots,
                detector=detector,
                whitebox_model_path=whitebox_model_path,
                checkpoint_dir=final_whitebox_dir,
            )
            _write_phase_checkpoint(
                root=root,
                output=output,
                gate=gate,
                phase="final",
                stage="deep_scored",
                specs=final_specs,
                rows=final_rows,
            )
    verify_final_human_semantics(final_rows)
    final_viability = require_audio_deep_semantic_viability(final_rows, phase="final")
    final_maps = len(final_rows)
    final_unique_set_ids = len(
        {row["sample"]["set_id"] for row in final_rows}
    )
    final_system_summary = summarize_system(
        external_rows=[],
        final_rows=final_rows,
        external_audit={},
        freeze_payload_sha256=gate["payload_sha256"],
        revision_audit={},
    )
    summary = _combine_phase_summaries(
        external_system_summary, final_system_summary
    )
    final_checkpoint_rows, final_checkpoint_seal = _phase_checkpoint_paths(
        output, str(gate["payload_sha256"]), "final", "deep_scored"
    )
    if not final_checkpoint_rows.is_file() or not final_checkpoint_seal.is_file():
        raise FreezeError("final deep-scored checkpoint was not durably sealed")
    del final_rows
    gc.collect()
    report = {
        "schema": REPORT_SCHEMA,
        "status": "complete",
        "freeze_payload_sha256": gate["payload_sha256"],
        "authorization": {
            "token": project_token(root, authorization_path),
            "sha256": sha256_path(authorization_path),
            "payload_sha256": authorization["payload_sha256"],
        },
        "claim": {
            "token": project_token(root, paths["claim"]),
            "sha256": sha256_path(paths["claim"]),
            "payload_sha256": claim["payload_sha256"],
        },
        "lineage": build_lineage(root, gate),
        "summary": summary,
        "audit": {
            "phase_order": [
                "verify_all_frozen_and_external_inputs",
                "score_generated_public_hard_negative",
                "publish_external_receipt",
                "reverify_freeze_and_authorization",
                "atomically_consume_one_shot_authorization",
                "open_and_score_final_human_once",
                "seal_outputs",
            ],
            "external_receipt": _file_descriptor(root, paths["external_receipt"]),
            "external": external_audit,
            "final_maps": final_maps,
            "final_unique_set_ids": final_unique_set_ids,
            "final_training_leakage": final_training_leakage,
            "semantic_viability": {
                "external": external_viability,
                "final": final_viability,
            },
            "all_exact_chart_hashes_reverified": True,
            "all_scored_manifest_bound_audio_hashes_reverified": True,
            "map_only_and_deep_combined_with_or": False,
            "thresholds_models_windows_checkpoints_or_report_rules_changed_after_freeze": False,
        },
        "row_file": "evaluation_rows.jsonl.gz",
        "csv_file": "evaluation_rows.csv",
        "markdown_file": "EVALUATION_REPORT.md",
    }
    verify_claim_bindings(
        root=root,
        claim=claim,
        gate=gate,
        authorization_path=authorization_path,
        external_receipt_path=paths["external_receipt"],
    )
    row_sources = [paths["external_rows"], final_checkpoint_rows]
    _write_gzip_jsonl_sources_once(
        paths["rows"], row_sources, "complete evaluation rows"
    )
    _write_json_once(paths["summary"], report, "complete evaluation summary")
    _write_csv_gzip_sources_once(
        paths["csv"], row_sources, "evaluation CSV"
    )
    _write_once(
        paths["markdown"],
        render_markdown(report).encode("utf-8"),
        "evaluation Markdown report",
    )
    completion_payload = {
        "freeze_token": authorization["payload"]["freeze_token"],
        "freeze_payload_sha256": gate["payload_sha256"],
        "freeze_file_sha256": gate["freeze_file_sha256"],
        "authorization_sha256": sha256_path(authorization_path),
        "authorization_payload_sha256": authorization["payload_sha256"],
        "claim_payload_sha256": claim["payload_sha256"],
        "one_shot_complete": True,
        "semantic_viability": {
            "external": external_viability,
            "final": final_viability,
        },
        "final_data_may_be_reopened_on_rerun": True,
        "final_data_reopen_policy": (
            "only after verifying the existing one-shot claim and freeze-bound "
            "phase checkpoints; completed runs remain read-only"
        ),
        "files": {
            "evaluation_rows_jsonl_gz": _file_descriptor(root, paths["rows"]),
            "evaluation_summary_json": _file_descriptor(root, paths["summary"]),
            "evaluation_rows_csv": _file_descriptor(root, paths["csv"]),
            "evaluation_report_markdown": _file_descriptor(root, paths["markdown"]),
            "external_receipt": _file_descriptor(root, paths["external_receipt"]),
            "one_shot_claim": _file_descriptor(root, paths["claim"]),
        },
    }
    completion = _canonical_envelope(COMPLETION_SEAL_SCHEMA, completion_payload)
    _write_json_once(paths["completion"], completion, "evaluation completion seal")
    return {
        "status": "complete",
        "summary": paths["summary"],
        "rows": paths["rows"],
        "csv": paths["csv"],
        "markdown": paths["markdown"],
        "completion": paths["completion"],
    }


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument(
        "--checkpoint-snapshot",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help=(
            "Exact local snapshot for every checkpoint frozen by create_evaluation_freeze.py; "
            "the production set includes distinct v29, v30, v31, v32 (full), and v32-mini "
            "entries when all five were frozen."
        ),
    )
    parser.add_argument("--final-audio-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "External-first, one-shot evaluation of every frozen map-only and optional audio/deep channel."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    authorize = subparsers.add_parser(
        "authorize",
        help="Create an explicit immutable authorization without parsing final-test records.",
    )
    _common(authorize)
    authorize.add_argument("--authorization", type=Path, required=True)
    authorize.add_argument("--nonce", required=True, help="Fresh 64-hex-character nonce.")
    authorize.add_argument(
        "--acknowledge",
        required=True,
        help=f"Must equal exactly: {AUTHORIZATION_PHRASE}",
    )
    run = subparsers.add_parser(
        "run",
        help="Evaluate external cohorts, consume authorization, then evaluate final humans once.",
    )
    _common(run)
    run.add_argument("--authorization", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        snapshots = _checkpoint_paths(args.checkpoint_snapshot)
        if args.command == "authorize":
            result = create_authorization(
                root=ROOT,
                freeze_path=args.freeze,
                checkpoint_snapshots=snapshots,
                final_audio_manifest=args.final_audio_manifest,
                output_dir=args.output_dir,
                authorization_path=args.authorization,
                nonce=args.nonce,
                acknowledgement=args.acknowledge,
            )
            output: dict[str, Any] = {
                "status": "authorized_not_consumed",
                "authorization": str(args.authorization.resolve()),
                "payload_sha256": result["payload_sha256"],
                "final_manifest_parsed": False,
                "next": "run the same frozen evaluator with the run subcommand",
            }
        else:
            result = run_evaluation(
                root=ROOT,
                freeze_path=args.freeze,
                checkpoint_snapshots=snapshots,
                final_audio_manifest=args.final_audio_manifest,
                authorization_path=args.authorization,
                output_dir=args.output_dir,
            )
            output = {key: str(value) if isinstance(value, Path) else value for key, value in result.items()}
    except (FreezeError, OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
