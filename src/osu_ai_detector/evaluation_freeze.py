"""Fail-closed protocol freeze for the one-shot blind evaluation.

The final human split is deliberately more valuable than an ordinary test
fixture.  This module makes the point at which it may first be inspected
explicit and auditable:

* the freeze is a deterministic, immutable, hash-bound envelope;
* every project file is addressed by a portable ``project://`` token;
* every trained model, report, preregistration and evaluator source is hashed;
* Mapperatorinator source and local Hugging Face snapshots are independently
  identified; and
* callers must pass the complete gate before parsing a final-test record.

Nothing in this module selects or parses the human manifest.  In particular,
``create_freeze`` only hashes that file as opaque bytes.  Selection belongs to
the dedicated final-audio builder and happens only after ``verify_freeze``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from .corpus_integrity import CorpusIntegrityError, verify_generation_manifests
from .whitebox_protocol import canonical_search_protocol, search_protocol_sha256


SCHEMA = "osu-ai-detector.evaluation-freeze/v1"
AUDIO_MANIFEST_SEAL_SCHEMA = "osu-ai-detector.final-audio-manifest-seal/v1"
FINAL_SPLIT = "final_test"
EXPECTED_FINAL_MAPS = 3000
PROJECT_TOKEN_PREFIX = "project://"

LEARNED_CHANNELS = frozenset(
    {"content", "forensic", "fusion", "whitebox", "deep_fusion"}
)
PRODUCTION_MODEL_ROLES = LEARNED_CHANNELS | {"revision_registry"}
OPTIONAL_EXTERNAL_ROLES = frozenset({"lora_robustness"})
LORA_ROBUSTNESS_ADAPTERS = 4
LORA_ROBUSTNESS_SETS = 10
LORA_ROBUSTNESS_SEEDS = 2
LORA_ROBUSTNESS_ROWS = 80
CRITICAL_SOURCE_ROLES = frozenset(
    {
        "advanced_features_engine",
        "canonical_engine",
        "corpus_integrity_engine",
        "content_engine",
        "deep_fusion_engine",
        "detector_engine",
        "evaluation_freeze_helper",
        "features_engine",
        "forensic_engine",
        "freeze_creator",
        "fusion_engine",
        "shared_audio_builder",
        "final_audio_builder",
        "whitebox_extractor",
        "whitebox_engine",
        "whitebox_discriminator",
        "whitebox_protocol",
        "interval_selection",
        "package_init",
        "parser_engine",
        "revision_registry_engine",
        "statistical_engine",
        "final_evaluator",
        "train_content_detector",
        "calibrate_content_detector",
        "train_forensic_detector",
        "calibrate_forensic_detector",
        "train_fusion_detector",
        "calibrate_fusion_detector",
        "train_whitebox_detector",
        "calibrate_whitebox_detector",
        "train_deep_fusion_detector",
        "calibrate_deep_fusion_detector",
        "generate_paired_corpus",
        "make_paired_v3_stress_variants",
        "split_paired_v3_manifest",
        "build_revision_registry",
    }
)
VENDOR_REQUIRED_FILES = (
    "inference.py",
    "config.py",
    "osuT5/osuT5/tokenizer.py",
    "osuT5/osuT5/inference/processor.py",
    "osuT5/osuT5/inference/preprocessor.py",
)
HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX_REVISION = re.compile(r"^[0-9a-f]{40}(?:[0-9a-f]{24})?$")


class FreezeError(RuntimeError):
    """The blind-evaluation protocol is absent, incomplete or no longer exact."""


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _inside(root: Path, path: Path) -> Path:
    root = root.resolve()
    resolved = path.expanduser().resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise FreezeError(f"path is outside the evaluation workspace: {path}") from exc
    return resolved


def project_token(root: Path, path: Path) -> str:
    """Return a canonical, machine-independent token for a project file."""

    root = root.resolve()
    resolved = _inside(root, path)
    relative = resolved.relative_to(root)
    if not relative.parts:
        raise FreezeError("the workspace root itself is not a valid file token")
    token = PROJECT_TOKEN_PREFIX + relative.as_posix()
    # Round-trip through the strict decoder so there is exactly one spelling.
    if resolve_project_token(root, token) != resolved:
        raise FreezeError(f"non-canonical project path: {path}")
    return token


def resolve_project_token(root: Path, token: str) -> Path:
    """Resolve only canonical ``project://`` tokens contained by ``root``."""

    if not isinstance(token, str) or not token.startswith(PROJECT_TOKEN_PREFIX):
        raise FreezeError("frozen paths must use project:// tokens")
    raw = token[len(PROJECT_TOKEN_PREFIX) :]
    if (
        not raw
        or "\\" in raw
        or "\x00" in raw
        or raw.startswith("/")
        or "//" in raw
        or any(ord(character) < 32 for character in raw)
    ):
        raise FreezeError(f"unsafe project path token: {token!r}")
    relative = PurePosixPath(raw)
    if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
        raise FreezeError(f"unsafe project path token: {token!r}")
    # A colon is never needed in a project-relative path and would make drive
    # or alternate-stream spellings ambiguous on Windows.
    if any(":" in part for part in relative.parts):
        raise FreezeError(f"unsafe project path token: {token!r}")
    root = root.resolve()
    candidate = root.joinpath(*relative.parts).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise FreezeError(f"project token escapes the workspace: {token!r}") from exc
    if project_token_unchecked(root, candidate) != token:
        raise FreezeError(f"non-canonical project path token: {token!r}")
    return candidate


def project_token_unchecked(root: Path, resolved: Path) -> str:
    """Internal non-recursive token formatter for an already resolved path."""

    return PROJECT_TOKEN_PREFIX + resolved.relative_to(root.resolve()).as_posix()


def describe_file(root: Path, path: Path, role: str) -> dict[str, Any]:
    resolved = _inside(root, path)
    if not resolved.is_file():
        raise FreezeError(f"frozen {role!r} file does not exist: {path}")
    return {
        "role": _role(role),
        "token": project_token(root, resolved),
        "bytes": resolved.stat().st_size,
        "sha256": sha256_path(resolved),
    }


def _role(value: str) -> str:
    role = str(value).strip()
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", role):
        raise FreezeError(f"invalid artifact role: {value!r}")
    return role


def _checkpoint_name(value: str) -> str:
    """Validate a Mapperatorinator inference-config/checkpoint name.

    Checkpoint names are filesystem-safe config stems and, unlike artifact
    roles, legitimately contain hyphens (for example ``v32-mini``).  Keep
    this namespace separate from artifact roles so loosening checkpoint
    validation cannot broaden any artifact-category contract.
    """

    name = str(value).strip()
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", name):
        raise FreezeError(f"invalid white-box checkpoint name: {value!r}")
    return name


def _descriptors(root: Path, values: Mapping[str, Path]) -> list[dict[str, Any]]:
    return [describe_file(root, values[role], role) for role in sorted(values)]


def _role_map(rows: Any, *, category: str) -> dict[str, Mapping[str, Any]]:
    if not isinstance(rows, list) or not rows:
        raise FreezeError(f"freeze category {category!r} must be a non-empty list")
    result: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise FreezeError(f"freeze category {category!r} contains a non-object")
        role = _role(str(row.get("role") or ""))
        if role in result:
            raise FreezeError(f"duplicate role {role!r} in {category}")
        result[role] = row
    return result


def _validate_descriptor(root: Path, row: Mapping[str, Any], *, verify_file: bool) -> Path:
    _role(str(row.get("role") or ""))
    token = row.get("token")
    path = resolve_project_token(root, str(token))
    sha256 = str(row.get("sha256") or "").casefold()
    if not HEX64.fullmatch(sha256):
        raise FreezeError(f"invalid SHA-256 for {row.get('role')!r}")
    try:
        size = int(row.get("bytes"))
    except (TypeError, ValueError) as exc:
        raise FreezeError(f"invalid byte count for {row.get('role')!r}") from exc
    if size < 0:
        raise FreezeError(f"negative byte count for {row.get('role')!r}")
    if verify_file:
        if not path.is_file():
            raise FreezeError(f"frozen file is missing: {token}")
        if path.stat().st_size != size or sha256_path(path) != sha256:
            raise FreezeError(f"frozen file changed: {token}")
    return path


def _optional_role_map(rows: Any, *, category: str) -> dict[str, Mapping[str, Any]]:
    if rows is None:
        return {}
    result = _role_map(rows, category=category)
    unknown = set(result) - set(OPTIONAL_EXTERNAL_ROLES)
    if unknown:
        raise FreezeError(f"unsupported optional external roles: {sorted(unknown)}")
    return result


def _manifest_local_path(root: Path, raw: Any, *, label: str) -> Path:
    if not isinstance(raw, (str, Path)) or not str(raw).strip():
        raise FreezeError(f"{label} path is absent")
    text = str(raw)
    path = resolve_project_token(root, text) if text.startswith(PROJECT_TOKEN_PREFIX) else Path(text)
    if not path.is_absolute():
        path = root / path
    resolved = path.expanduser().resolve()
    project_token(root, resolved)
    return resolved


def _manifest_bound_file(
    root: Path,
    *,
    raw_path: Any,
    raw_sha256: Any,
    raw_bytes: Any = None,
    label: str,
) -> Path:
    path = _manifest_local_path(root, raw_path, label=label)
    digest = str(raw_sha256 or "").casefold()
    if not HEX64.fullmatch(digest):
        raise FreezeError(f"{label} SHA-256 is absent or malformed")
    if not path.is_file() or sha256_path(path) != digest:
        raise FreezeError(f"{label} file is missing or changed: {path}")
    if raw_bytes is not None:
        try:
            expected_bytes = int(raw_bytes)
        except (TypeError, ValueError) as exc:
            raise FreezeError(f"{label} byte count is malformed") from exc
        if expected_bytes < 0 or path.stat().st_size != expected_bytes:
            raise FreezeError(f"{label} byte count changed")
    return path


def _manifest_json(path: Path, *, label: str) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise FreezeError(f"cannot parse {label}: {path}") from exc
    if not isinstance(value, Mapping):
        raise FreezeError(f"{label} must be a JSON object")
    return value


def _lora_adapter_identity(value: Mapping[str, Any]) -> dict[str, Any]:
    nested = value.get("adapter")
    nested = nested if isinstance(nested, Mapping) else {}
    name = str(
        value.get("adapter_name")
        or value.get("lora_adapter_name")
        or nested.get("name")
        or value.get("name")
        or ""
    ).strip().casefold()
    repository = str(
        value.get("adapter_repository")
        or value.get("lora_path")
        or nested.get("repository")
        or value.get("repository")
        or ""
    ).strip()
    revision = str(
        value.get("adapter_revision")
        or value.get("lora_revision")
        or nested.get("revision")
        or value.get("revision")
        or ""
    ).strip().casefold()
    weight_sha256 = str(
        value.get("adapter_weight_sha256")
        or value.get("lora_weight_sha256")
        or nested.get("adapter_weight_sha256")
        or nested.get("weight_sha256")
        or value.get("weight_sha256")
        or ""
    ).strip().casefold()
    config = str(value.get("config") or nested.get("config") or "").strip().casefold()
    base_repository = str(
        value.get("base_model_repository")
        or nested.get("base_model_repository")
        or ""
    ).strip()
    base_revision = str(
        value.get("base_model_revision")
        or nested.get("base_model_revision")
        or ""
    ).strip().casefold()
    return {
        "name": name,
        "repository": repository,
        "revision": revision,
        "adapter_weight_sha256": weight_sha256,
        "config": config,
        "base_model_repository": base_repository,
        "base_model_revision": base_revision,
    }


def validate_lora_robustness_manifest(
    root: Path, descriptor: Mapping[str, Any] | Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Fully verify the optional preregistered 80-map official-LoRA cohort.

    The production freeze supplies four per-adapter child manifests directly.
    Nothing is inferred from adjacent files: preregistration, child manifests,
    charts, audio and source charts all require exact SHA-256 bindings.
    """

    root = root.resolve()
    direct_children: list[tuple[Mapping[str, Any], Mapping[str, Any], str]] | None = None
    manifest_paths: list[Path] = []
    snapshot_weight_bytes: dict[str, int] = {}
    children_values: list[Mapping[str, Any]] = []
    if isinstance(descriptor, Sequence) and not isinstance(descriptor, Mapping):
        descriptors = list(descriptor)
        if len(descriptors) != LORA_ROBUSTNESS_ADAPTERS or any(
            not isinstance(row, Mapping) for row in descriptors
        ):
            raise FreezeError("LoRA robustness requires exactly four frozen child manifests")
        roles = {str(row.get("role") or "") for row in descriptors}
        if roles != {
            f"lora_robustness_child_{index}"
            for index in range(1, LORA_ROBUSTNESS_ADAPTERS + 1)
        }:
            raise FreezeError("LoRA child descriptor roles are incomplete or duplicated")
        for index, child_descriptor in enumerate(descriptors):
            child_path = _validate_descriptor(root, child_descriptor, verify_file=True)
            manifest_paths.append(child_path)
            children_values.append(
                _manifest_json(child_path, label=f"LoRA child manifest {index}")
            )
        try:
            verified_generation_rows = verify_generation_manifests(
                manifest_paths, project_root=root
            )
        except (CorpusIntegrityError, FileNotFoundError, OSError, KeyError, TypeError) as exc:
            raise FreezeError(f"LoRA child corpus integrity failed: {exc}") from exc
        if len(verified_generation_rows) != LORA_ROBUSTNESS_ROWS:
            raise FreezeError(
                "LoRA shared corpus verifier did not return the required 80 rows"
            )
        prereg_paths = {
            str(
                value.get("preregistration_manifest")
                or value.get("preregistered_manifest")
                or ""
            )
            for value in children_values
        }
        prereg_hashes = {
            str(
                value.get("preregistration_manifest_sha256")
                or value.get("preregistered_manifest_sha256")
                or ""
            ).casefold()
            for value in children_values
        }
        if len(prereg_paths) != 1 or len(prereg_hashes) != 1:
            raise FreezeError("LoRA child manifests do not share one preregistration binding")
        wrapper = {
            "preregistration_manifest": next(iter(prereg_paths)),
            "preregistration_manifest_sha256": next(iter(prereg_hashes)),
            "split": "external_never_fit",
            "never_fit": True,
            "evaluation_only": True,
        }
        direct_children = []
        for child in children_values:
            rows = child.get("records")
            if not isinstance(rows, list) or not rows or any(
                not isinstance(row, Mapping) for row in rows
            ):
                raise FreezeError("LoRA child manifest has no complete records list")
            bound_name = _lora_adapter_identity(child)["name"]
            if not bound_name:
                raise FreezeError("LoRA child manifest lacks lora_adapter_name")
            snapshot_raw = child.get("lora_snapshot_path")
            if not isinstance(snapshot_raw, str) or not snapshot_raw.strip():
                raise FreezeError("LoRA child manifest lacks lora_snapshot_path")
            snapshot_path = Path(snapshot_raw).expanduser()
            snapshot = (
                snapshot_path.resolve()
                if snapshot_path.is_absolute()
                else (root / snapshot_path).resolve()
            )
            project_token(root, snapshot)
            adapter_weights = snapshot / "adapter_model.safetensors"
            expected_weight = _lora_adapter_identity(child)["adapter_weight_sha256"]
            if (
                not adapter_weights.is_file()
                or not HEX64.fullmatch(expected_weight)
                or sha256_path(adapter_weights) != expected_weight
            ):
                raise FreezeError("LoRA snapshot adapter_model.safetensors identity changed")
            snapshot_weight_bytes[bound_name] = adapter_weights.stat().st_size
            direct_children.extend((row, child, bound_name) for row in rows)
    else:
        raise FreezeError("LoRA robustness must be supplied as exactly four child descriptors")
    prereg_path = _manifest_bound_file(
        root,
        raw_path=wrapper.get("preregistration_manifest")
        or wrapper.get("preregistered_manifest"),
        raw_sha256=wrapper.get("preregistration_manifest_sha256")
        or wrapper.get("preregistered_manifest_sha256"),
        raw_bytes=wrapper.get("preregistration_manifest_bytes"),
        label="LoRA robustness preregistration",
    )
    prereg = _manifest_json(prereg_path, label="LoRA robustness preregistration")
    if prereg.get("created_before_any_lora_output_generation_or_detector_score_review") is not True:
        raise FreezeError("LoRA cohort lacks the required pre-generation preregistration assertion")
    if prereg.get("source_role") != "heldout_generated_test":
        raise FreezeError("LoRA preregistration is not bound to heldout_generated_test")
    policy = prereg.get("evaluation_policy")
    if not isinstance(policy, Mapping) or "Never tune" not in str(policy.get("decision_rule") or ""):
        raise FreezeError("LoRA preregistration lacks a frozen never-tune decision rule")
    generator_contract = prereg.get("generator")
    if not isinstance(generator_contract, Mapping):
        raise FreezeError("LoRA preregistration generator contract is absent")
    if children_values:
        for index, child in enumerate(children_values):
            expected_repository = str(generator_contract.get("repository") or "").strip()
            observed_repository = str(child.get("generator_repository") or "").strip()
            if expected_repository and observed_repository != expected_repository:
                raise FreezeError(f"LoRA child {index} generator repository lineage mismatch")
            for field in ("source_revision", "duration_ms", "precision"):
                if child.get(field) != generator_contract.get(field):
                    raise FreezeError(f"LoRA child {index} generator {field} lineage mismatch")

    base_rows = prereg.get("base_models")
    if not isinstance(base_rows, Mapping) or set(base_rows) != {"v30", "v32"}:
        raise FreezeError("LoRA preregistration must contain exact V30 and V32 base models")
    base_models: dict[str, dict[str, str]] = {}
    for raw_config, raw_base in base_rows.items():
        config = str(raw_config).casefold()
        if not isinstance(raw_base, Mapping):
            raise FreezeError(f"LoRA {config} base-model identity is malformed")
        repository = str(raw_base.get("repository") or "").strip()
        revision = str(raw_base.get("revision") or "").strip().casefold()
        if not repository or not HEX_REVISION.fullmatch(revision):
            raise FreezeError(f"LoRA {config} base-model revision is not immutable")
        base_models[config] = {"repository": repository, "revision": revision}

    adapter_rows = prereg.get("adapters")
    if not isinstance(adapter_rows, list) or len(adapter_rows) != LORA_ROBUSTNESS_ADAPTERS:
        raise FreezeError("LoRA preregistration must contain exactly four adapters")
    adapters: dict[str, dict[str, Any]] = {}
    for raw in adapter_rows:
        if not isinstance(raw, Mapping):
            raise FreezeError("LoRA preregistration contains a malformed adapter")
        identity = _lora_adapter_identity(raw)
        name = identity["name"]
        try:
            weight_bytes = int(raw.get("adapter_weight_bytes"))
        except (TypeError, ValueError) as exc:
            raise FreezeError(f"LoRA adapter {name!r} byte identity is malformed") from exc
        if (
            not name
            or name in adapters
            or not identity["repository"]
            or not HEX_REVISION.fullmatch(identity["revision"])
            or not HEX64.fullmatch(identity["adapter_weight_sha256"])
            or identity["config"] not in base_models
            or identity["base_model_repository"]
            != base_models.get(identity["config"], {}).get("repository")
            or identity["base_model_revision"]
            != base_models.get(identity["config"], {}).get("revision")
            or weight_bytes < 1
        ):
            raise FreezeError(f"LoRA adapter identity is incomplete or duplicated: {name!r}")
        adapters[name] = identity | {"adapter_weight_bytes": weight_bytes}
    if children_values:
        for index, child in enumerate(children_values):
            identity = _lora_adapter_identity(child)
            expected = adapters.get(identity["name"])
            if expected is None:
                raise FreezeError(f"LoRA child {index} names an unregistered adapter")
            if (
                identity["repository"] != expected["repository"]
                or identity["revision"] != expected["revision"]
                or identity["adapter_weight_sha256"]
                != expected["adapter_weight_sha256"]
                or str(child.get("config") or "").casefold() != expected["config"]
                or str(child.get("model_path") or "").strip()
                != expected["base_model_repository"]
                or str(child.get("model_revision") or "").casefold()
                != expected["base_model_revision"]
            ):
                raise FreezeError(f"LoRA child {index} adapter/base/config lineage mismatch")
    if snapshot_weight_bytes and (
        set(snapshot_weight_bytes) != set(adapters)
        or any(
            snapshot_weight_bytes[name] != adapters[name]["adapter_weight_bytes"]
            for name in adapters
        )
    ):
        raise FreezeError("LoRA snapshot adapter weight byte identity differs from preregistration")

    try:
        set_ids = [int(value) for value in prereg.get("set_ids", [])]
    except (TypeError, ValueError) as exc:
        raise FreezeError("LoRA preregistration set IDs are malformed") from exc
    if (
        len(set_ids) != LORA_ROBUSTNESS_SETS
        or len(set(set_ids)) != LORA_ROBUSTNESS_SETS
        or any(value <= 0 for value in set_ids)
    ):
        raise FreezeError("LoRA preregistration must contain ten unique positive source sets")
    seed_rows = prereg.get("seed_difficulties")
    if not isinstance(seed_rows, list) or len(seed_rows) != LORA_ROBUSTNESS_SEEDS:
        raise FreezeError("LoRA preregistration must contain exactly two seed settings")
    seeds: dict[int, tuple[float, bool]] = {}
    for raw in seed_rows:
        if not isinstance(raw, Mapping) or not isinstance(raw.get("hitsounded"), bool):
            raise FreezeError("LoRA preregistration seed setting is malformed")
        try:
            seed = int(raw["seed"])
            difficulty = float(raw["difficulty"])
        except (KeyError, TypeError, ValueError) as exc:
            raise FreezeError("LoRA preregistration seed/difficulty is malformed") from exc
        if seed in seeds or seed < 0 or not math.isfinite(difficulty):
            raise FreezeError("LoRA preregistration seed settings are invalid or duplicated")
        seeds[seed] = (difficulty, bool(raw["hitsounded"]))
    if (
        prereg.get("expected_outputs_per_adapter")
        != LORA_ROBUSTNESS_SETS * LORA_ROBUSTNESS_SEEDS
        or prereg.get("expected_outputs_total") != LORA_ROBUSTNESS_ROWS
    ):
        raise FreezeError("LoRA preregistration row-count contract must be 20 per adapter / 80 total")

    split_path = _manifest_bound_file(
        root,
        raw_path=prereg.get("source_split_manifest"),
        raw_sha256=prereg.get("source_split_manifest_sha256"),
        label="LoRA source split preregistration",
    )
    split_manifest = _manifest_json(split_path, label="LoRA source split preregistration")
    try:
        heldout_sets = {
            int(value) for value in split_manifest.get("heldout_generated_test_set_ids", [])
        }
    except (TypeError, ValueError) as exc:
        raise FreezeError("LoRA source split heldout IDs are malformed") from exc
    if heldout_sets != set(set_ids):
        raise FreezeError("LoRA source sets differ from the hash-bound heldout split")

    wrapper_split = str(wrapper.get("split") or "").casefold()
    if (
        wrapper_split != "external_never_fit"
        or wrapper.get("never_fit") is not True
        or wrapper.get("evaluation_only") is not True
    ):
        raise FreezeError("LoRA cohort binding must be explicit external_never_fit/evaluation_only")
    if direct_children is None:
        raise FreezeError("LoRA child records were not established")
    bundled_records = list(direct_children)

    if len(bundled_records) != LORA_ROBUSTNESS_ROWS:
        raise FreezeError(
            f"LoRA robustness cohort requires exactly 80 rows, got {len(bundled_records)}"
        )
    expected_keys = {
        (adapter, set_id, seed)
        for adapter in adapters
        for set_id in set_ids
        for seed in seeds
    }
    seen_keys: set[tuple[str, int, int]] = set()
    chart_hashes: set[str] = set()
    normalized: list[dict[str, Any]] = []
    for index, (row, child, bound_name) in enumerate(bundled_records):
        if row.get("status") not in {"generated", "cached"}:
            raise FreezeError(f"LoRA row {index} is incomplete")
        row_split = str(row.get("split") or child.get("split") or wrapper_split).casefold()
        if row_split not in {"external_never_fit", "test"}:
            raise FreezeError(
                f"LoRA row {index} is not on a heldout test/external_never_fit split"
            )
        identity = _lora_adapter_identity(row)
        child_identity = _lora_adapter_identity(child)
        name = identity["name"] or child_identity["name"] or bound_name
        expected_adapter = adapters.get(name)
        if expected_adapter is None:
            raise FreezeError(f"LoRA row {index} names an unregistered adapter: {name!r}")
        for field in ("repository", "revision", "adapter_weight_sha256"):
            observed = identity[field] or child_identity[field]
            if observed != expected_adapter[field]:
                raise FreezeError(f"LoRA row {index} adapter {field} lineage mismatch")
        observed_config = str(row.get("config") or child.get("config") or "").casefold()
        if observed_config != expected_adapter["config"]:
            raise FreezeError(f"LoRA row {index} adapter config lineage mismatch")
        try:
            set_id = int(row["set_id"])
            seed = int(row["seed"])
            difficulty = float(row["difficulty"])
        except (KeyError, TypeError, ValueError) as exc:
            raise FreezeError(f"LoRA row {index} identity is incomplete") from exc
        key = (name, set_id, seed)
        if key not in expected_keys or key in seen_keys:
            raise FreezeError(f"LoRA row cross-product is unexpected or duplicated: {key}")
        seen_keys.add(key)
        expected_difficulty, expected_hitsounded = seeds[seed]
        if (
            not math.isclose(difficulty, expected_difficulty, rel_tol=0.0, abs_tol=1e-9)
            or row.get("hitsounded") is not expected_hitsounded
        ):
            raise FreezeError(f"LoRA row {index} differs from its preregistered seed setting")
        child_base = child.get("base_model")
        observed_base_repository = (
            child_base.get("repository") if isinstance(child_base, Mapping) else None
        ) or child.get("model_path") or row.get("base_model_repository") or row.get("model_path")
        observed_base_revision = (
            child_base.get("revision") if isinstance(child_base, Mapping) else None
        ) or child.get("model_revision") or row.get("base_model_revision") or row.get("model_revision")
        if (
            str(observed_base_repository or "").strip()
            != expected_adapter["base_model_repository"]
            or str(observed_base_revision or "").casefold()
            != expected_adapter["base_model_revision"]
        ):
            raise FreezeError(f"LoRA row {index} base-model lineage mismatch")
        generator_commit = str(
            row.get("generator_commit")
            or child.get("generator_commit")
            or wrapper.get("generator_commit")
            or ""
        ).casefold()
        if not HEX_REVISION.fullmatch(generator_commit):
            raise FreezeError(f"LoRA row {index} lacks an immutable generator source commit")
        chart = _manifest_bound_file(
            root,
            raw_path=row.get("output") or row.get("chart_path"),
            raw_sha256=row.get("output_sha256") or row.get("chart_sha256"),
            raw_bytes=row.get("output_bytes") or row.get("chart_bytes"),
            label=f"LoRA row {index} chart",
        )
        chart_sha = str(row.get("output_sha256") or row.get("chart_sha256")).casefold()
        if chart_sha in chart_hashes:
            raise FreezeError("LoRA output chart hashes must be unique across all 80 rows")
        chart_hashes.add(chart_sha)
        audio = _manifest_bound_file(
            root,
            raw_path=row.get("audio") or row.get("audio_path"),
            raw_sha256=row.get("audio_sha256"),
            raw_bytes=row.get("audio_bytes"),
            label=f"LoRA row {index} audio",
        )
        reference = _manifest_bound_file(
            root,
            raw_path=row.get("reference") or row.get("reference_path"),
            raw_sha256=row.get("reference_sha256"),
            raw_bytes=row.get("reference_bytes"),
            label=f"LoRA row {index} source chart",
        )
        normalized.append(
            {
                "adapter_name": name,
                "adapter_repository": expected_adapter["repository"],
                "adapter_revision": expected_adapter["revision"],
                "adapter_weight_sha256": expected_adapter["adapter_weight_sha256"],
                "config": expected_adapter["config"],
                "base_model_repository": expected_adapter["base_model_repository"],
                "base_model_revision": expected_adapter["base_model_revision"],
                "generator_commit": generator_commit,
                "set_id": set_id,
                "seed": seed,
                "difficulty": difficulty,
                "hitsounded": expected_hitsounded,
                "chart_path": chart,
                "chart_sha256": chart_sha,
                "audio_path": audio,
                "audio_sha256": str(row.get("audio_sha256")).casefold(),
                "reference_path": reference,
                "reference_sha256": str(row.get("reference_sha256")).casefold(),
                "range_ms": row.get("range_ms") or row.get("interval_ms"),
            }
        )
    if seen_keys != expected_keys:
        raise FreezeError("LoRA rows do not exactly cover adapter × set × seed preregistration")
    return {
        "manifest_paths": manifest_paths,
        "preregistration_path": prereg_path,
        "preregistration_sha256": sha256_path(prereg_path),
        "source_split_path": split_path,
        "source_split_sha256": sha256_path(split_path),
        "base_models": base_models,
        "adapters": adapters,
        "records": normalized,
        "never_fit": True,
        "evaluation_only": True,
        "expected_rows": LORA_ROBUSTNESS_ROWS,
    }


def _validate_lora_checkpoint_bindings(
    lora_identity: Mapping[str, Any],
    checkpoints: Mapping[str, Mapping[str, Any]],
) -> None:
    base_models = lora_identity.get("base_models")
    if not isinstance(base_models, Mapping) or set(base_models) != {"v30", "v32"}:
        raise FreezeError("LoRA robustness base-model table is incomplete")
    for config, base in base_models.items():
        if not isinstance(base, Mapping):
            raise FreezeError(f"LoRA {config} base-model identity is malformed")
        matching = [
            row
            for name, row in checkpoints.items()
            if name.casefold() == config
            and row.get("model_id") == base.get("repository")
            and str(row.get("revision") or "").casefold() == base.get("revision")
        ]
        if len(matching) != 1:
            raise FreezeError(
                f"LoRA robustness base model must match frozen {config.upper()} full "
                "checkpoint identity"
            )


def describe_tree(path: Path) -> dict[str, Any]:
    """Hash a snapshot by logical relative filename and file bytes.

    Hugging Face snapshots often use symlinks to a shared blob cache.  The
    link target is intentionally not identity; the bytes exposed by each
    logical snapshot filename are.
    """

    root = path.expanduser().resolve()
    if not root.is_dir():
        raise FreezeError(f"checkpoint snapshot is not a directory: {path}")
    rows: list[dict[str, Any]] = []
    total = 0
    for candidate in sorted(root.rglob("*"), key=lambda item: item.relative_to(root).as_posix()):
        if candidate.is_dir():
            continue
        if not candidate.is_file():
            raise FreezeError(f"checkpoint snapshot contains a non-file: {candidate}")
        relative = candidate.relative_to(root).as_posix()
        if any(part in {"", ".", ".."} for part in PurePosixPath(relative).parts):
            raise FreezeError(f"unsafe checkpoint snapshot member: {relative!r}")
        size = candidate.stat().st_size
        total += size
        rows.append({"path": relative, "bytes": size, "sha256": sha256_path(candidate)})
    if not rows:
        raise FreezeError(f"checkpoint snapshot is empty: {path}")
    return {
        "file_count": len(rows),
        "bytes": total,
        "tree_sha256": hashlib.sha256(canonical_json_bytes(rows)).hexdigest(),
    }


def describe_whitebox_runtime_snapshot(path: Path) -> dict[str, Any]:
    """Reproduce WhiteboxEngine's immutable model/tokenizer byte identity."""

    snapshot = path.expanduser().resolve()
    if not snapshot.is_dir():
        raise FreezeError(f"checkpoint snapshot is not a directory: {path}")
    files = sorted(
        (item for item in snapshot.rglob("*") if item.is_file()),
        key=lambda item: item.relative_to(snapshot).as_posix(),
    )
    if not files:
        raise FreezeError(f"checkpoint snapshot is empty: {path}")
    manifest: dict[str, dict[str, Any]] = {}
    tokenizer_files: dict[str, str] = {}
    weight_files: dict[str, str] = {}
    for item in files:
        relative = item.relative_to(snapshot).as_posix()
        resolved_name = item.resolve().name.casefold()
        if item.is_symlink() and HEX64.fullmatch(resolved_name):
            digest = resolved_name
        else:
            digest = sha256_path(item)
        # Match WhiteboxEngine v2: transport (HF symlink versus copied local
        # file) is deliberately excluded from the semantic byte identity.
        identity = {"sha256": digest, "bytes": item.stat().st_size}
        manifest[relative] = identity
        lower = relative.casefold()
        if lower.endswith("tokenizer.json") or lower.endswith("custom_checkpoint_0.pkl"):
            tokenizer_files[relative] = digest
        if lower.endswith((".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".pkl")):
            weight_files[relative] = digest

    def encoded(value: Mapping[str, Any]) -> bytes:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")

    def digest(value: Mapping[str, Any]) -> str | None:
        return hashlib.sha256(encoded(value)).hexdigest() if value else None

    return {
        "resolved_snapshot_sha256": hashlib.sha256(encoded(manifest)).hexdigest(),
        "resolved_model_weights_sha256": digest(weight_files),
        "resolved_tokenizer_sha256": digest(tokenizer_files),
        "snapshot_file_count": len(manifest),
        "model_weight_file_count": len(weight_files),
        "tokenizer_file_count": len(tokenizer_files),
    }


def _git_output(root: Path, *arguments: str) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), *arguments],
            text=True,
            encoding="utf-8",
            errors="strict",
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise FreezeError(f"cannot audit vendored git checkout: {' '.join(arguments)}") from exc


def describe_vendor(root: Path, vendor_root: Path, checkpoints: Iterable[str]) -> dict[str, Any]:
    vendor_root = _inside(root, vendor_root)
    if not vendor_root.is_dir():
        raise FreezeError(f"Mapperatorinator vendor root is missing: {vendor_root}")
    commit = _git_output(vendor_root, "rev-parse", "HEAD").casefold()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise FreezeError("Mapperatorinator checkout does not have a full commit identity")
    tracked = [line for line in _git_output(vendor_root, "ls-files").splitlines() if line]
    if not tracked:
        raise FreezeError("Mapperatorinator checkout has no tracked files")
    tree_rows = []
    for relative in sorted(tracked):
        member = vendor_root.joinpath(*PurePosixPath(relative).parts)
        if not member.is_file():
            raise FreezeError(f"tracked Mapperatorinator file is missing: {relative}")
        tree_rows.append(
            {"path": relative, "bytes": member.stat().st_size, "sha256": sha256_path(member)}
        )
    identity_files = list(VENDOR_REQUIRED_FILES) + [
        f"configs/inference/{name}.yaml" for name in sorted(set(checkpoints))
    ]
    files = []
    for relative in identity_files:
        member = vendor_root.joinpath(*PurePosixPath(relative).parts)
        if not member.is_file():
            raise FreezeError(f"required Mapperatorinator identity file is missing: {relative}")
        files.append(
            {"path": relative, "bytes": member.stat().st_size, "sha256": sha256_path(member)}
        )
    value = {
        "root_token": project_token(root, vendor_root),
        "git_commit": commit,
        "tracked_file_count": len(tree_rows),
        "tracked_tree_sha256": hashlib.sha256(canonical_json_bytes(tree_rows)).hexdigest(),
        "identity_files": files,
    }
    value["identity_sha256"] = hashlib.sha256(canonical_json_bytes(value)).hexdigest()
    return value


def _verify_vendor(root: Path, frozen: Mapping[str, Any]) -> Path:
    vendor_root = resolve_project_token(root, str(frozen.get("root_token") or ""))
    checkpoints = [
        PurePosixPath(str(item.get("path"))).stem
        for item in frozen.get("identity_files", [])
        if str(item.get("path", "")).startswith("configs/inference/")
    ]
    observed = describe_vendor(root, vendor_root, checkpoints)
    if canonical_json_bytes(observed) != canonical_json_bytes(dict(frozen)):
        raise FreezeError("frozen Mapperatorinator source/vendor identity changed")
    return vendor_root


def describe_checkpoint(
    name: str,
    model_id: str,
    revision: str,
    snapshot_path: Path,
) -> dict[str, Any]:
    name = _checkpoint_name(name)
    model_id = str(model_id).strip()
    revision = str(revision).strip().casefold()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", model_id):
        raise FreezeError(f"invalid Hugging Face model ID for checkpoint {name!r}")
    if not HEX_REVISION.fullmatch(revision):
        raise FreezeError(
            f"checkpoint {name!r} must use an immutable 40- or 64-hex revision"
        )
    resolved_snapshot = snapshot_path.expanduser().resolve()
    if resolved_snapshot.name.casefold() != revision:
        raise FreezeError(
            f"checkpoint {name!r} snapshot directory must be named by its immutable revision"
        )
    tree = describe_tree(resolved_snapshot)
    runtime_snapshot = describe_whitebox_runtime_snapshot(resolved_snapshot)
    identity = {
        "name": name,
        "model_id": model_id,
        "revision": revision,
        **tree,
        "runtime_snapshot": runtime_snapshot,
    }
    identity["identity_sha256"] = hashlib.sha256(canonical_json_bytes(identity)).hexdigest()
    return identity


def _validate_checkpoint_shape(row: Mapping[str, Any]) -> None:
    _checkpoint_name(str(row.get("name") or ""))
    if not re.fullmatch(
        r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", str(row.get("model_id") or "")
    ):
        raise FreezeError("invalid frozen checkpoint model ID")
    if not HEX_REVISION.fullmatch(str(row.get("revision") or "")):
        raise FreezeError("frozen checkpoint is not pinned to an immutable revision")
    for field in ("tree_sha256", "identity_sha256"):
        if not HEX64.fullmatch(str(row.get(field) or "")):
            raise FreezeError(f"invalid frozen checkpoint {field}")
    if int(row.get("file_count", 0)) < 1 or int(row.get("bytes", 0)) < 1:
        raise FreezeError("frozen checkpoint snapshot is empty")
    runtime = row.get("runtime_snapshot")
    if not isinstance(runtime, Mapping):
        raise FreezeError("frozen checkpoint lacks its WhiteboxEngine runtime identity")
    if not HEX64.fullmatch(str(runtime.get("resolved_snapshot_sha256") or "")):
        raise FreezeError("frozen checkpoint runtime snapshot digest is invalid")
    for field in ("snapshot_file_count", "model_weight_file_count", "tokenizer_file_count"):
        try:
            value = int(runtime.get(field, -1))
        except (TypeError, ValueError) as exc:
            raise FreezeError(f"invalid checkpoint runtime count: {field}") from exc
        if value < 0:
            raise FreezeError(f"invalid checkpoint runtime count: {field}")
    if int(runtime["model_weight_file_count"]) < 1 or int(runtime["tokenizer_file_count"]) < 1:
        raise FreezeError("frozen checkpoint must include model weights and tokenizer.json")
    identity = dict(row)
    claimed = str(identity.pop("identity_sha256"))
    if hashlib.sha256(canonical_json_bytes(identity)).hexdigest() != claimed:
        raise FreezeError("frozen checkpoint identity digest is inconsistent")


def _verify_checkpoints(
    rows: Any,
    snapshot_paths: Mapping[str, Path] | None,
    *,
    require_snapshots: bool,
) -> dict[str, Mapping[str, Any]]:
    if not isinstance(rows, list) or not rows:
        raise FreezeError("white-box checkpoint freeze is empty")
    result: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise FreezeError("white-box checkpoint freeze contains a non-object")
        _validate_checkpoint_shape(row)
        name = str(row["name"])
        if name in result:
            raise FreezeError(f"duplicate frozen checkpoint: {name}")
        result[name] = row
    supplied = dict(snapshot_paths or {})
    if require_snapshots and set(supplied) != set(result):
        raise FreezeError(
            "checkpoint snapshot paths must exactly match the frozen checkpoints; "
            f"expected={sorted(result)} supplied={sorted(supplied)}"
        )
    for name, path in supplied.items():
        if name not in result:
            raise FreezeError(f"unfrozen checkpoint snapshot supplied: {name}")
        tree = describe_tree(path)
        frozen = result[name]
        if any(tree[field] != frozen[field] for field in ("file_count", "bytes", "tree_sha256")):
            raise FreezeError(f"local checkpoint snapshot changed: {name}")
        runtime = describe_whitebox_runtime_snapshot(path)
        if canonical_json_bytes(runtime) != canonical_json_bytes(frozen["runtime_snapshot"]):
            raise FreezeError(f"local checkpoint WhiteboxEngine identity changed: {name}")
    return result


def _whitebox_checkpoint_identity_sha256(identity: Mapping[str, Any]) -> str:
    from .whitebox_model import checkpoint_identity_sha256

    return checkpoint_identity_sha256(identity)


def _whitebox_checkpoint_identities_sha256(
    identities: Mapping[str, Mapping[str, Any]]
) -> str:
    from .whitebox_model import checkpoint_identities_sha256

    return checkpoint_identities_sha256(identities)


def _validate_whitebox_checkpoint_identities(
    calibration: Mapping[str, Any],
    report: Mapping[str, Any],
    checkpoints: Mapping[str, Mapping[str, Any]],
) -> dict[str, Mapping[str, Any]]:
    from .whitebox_model import canonical_checkpoint_identity

    identities = calibration.get("required_checkpoint_identities")
    if not isinstance(identities, Mapping) or set(identities) != set(checkpoints):
        raise FreezeError("whitebox calibration lacks exact immutable checkpoint identities")
    canonical: dict[str, Mapping[str, Any]] = {}
    for name, frozen_checkpoint in checkpoints.items():
        identity = identities.get(name)
        if not isinstance(identity, Mapping):
            raise FreezeError(f"whitebox checkpoint identity is missing: {name}")
        try:
            identity = canonical_checkpoint_identity(identity, name)
        except ValueError as exc:
            raise FreezeError(f"whitebox checkpoint identity is malformed: {name}") from exc
        runtime = frozen_checkpoint["runtime_snapshot"]
        for field in (
            "resolved_snapshot_sha256",
            "resolved_model_weights_sha256",
            "resolved_tokenizer_sha256",
            "snapshot_file_count",
            "model_weight_file_count",
            "tokenizer_file_count",
        ):
            if identity.get(field) != runtime.get(field):
                raise FreezeError(
                    f"whitebox calibrated identity differs from frozen snapshot: {name}/{field}"
                )
        if (
            identity.get("repo_id") != frozen_checkpoint["model_id"]
            or str(identity.get("resolved_revision") or "").casefold()
            != frozen_checkpoint["revision"]
        ):
            raise FreezeError(f"whitebox logical repo/revision provenance changed: {name}")
        canonical[name] = identity
    identities_hash = _whitebox_checkpoint_identities_sha256(canonical)
    if calibration.get("required_checkpoint_identities_sha256") != identities_hash:
        raise FreezeError("whitebox checkpoint identity set digest is inconsistent")
    if report.get("required_checkpoint_identities") != identities:
        raise FreezeError("whitebox model/report checkpoint identities differ")
    if report.get("required_checkpoint_identities_sha256") != identities_hash:
        raise FreezeError("whitebox calibration report checkpoint identity digest differs")
    return canonical


def _validate_protocol(protocol: Any) -> Mapping[str, Any]:
    if not isinstance(protocol, Mapping):
        raise FreezeError("evaluation protocol is absent")
    if protocol.get("split") != FINAL_SPLIT:
        raise FreezeError("evaluation freeze is not for final_test")
    if int(protocol.get("expected_maps", 0)) != EXPECTED_FINAL_MAPS:
        raise FreezeError(f"final evaluation must contain exactly {EXPECTED_FINAL_MAPS} maps")
    if int(protocol.get("expected_unique_set_ids", 0)) != EXPECTED_FINAL_MAPS:
        raise FreezeError("final evaluation independence unit must be 3000 unique BeatmapSetIDs")
    if protocol.get("one_shot") is not True or protocol.get("thresholds_frozen") is not True:
        raise FreezeError("final evaluation protocol is not explicitly one-shot and threshold-frozen")
    extraction = protocol.get("whitebox_extraction")
    if not isinstance(extraction, Mapping):
        raise FreezeError("white-box extraction protocol is missing")
    windows_per_candidate_interval = extraction.get(
        "windows_per_candidate_interval"
    )
    if (
        isinstance(windows_per_candidate_interval, bool)
        or not isinstance(windows_per_candidate_interval, int)
        or windows_per_candidate_interval < 1
    ):
        raise FreezeError("white-box window selection count must be positive")
    forward_batch_size = extraction.get("forward_batch_size")
    if (
        isinstance(forward_batch_size, bool)
        or not isinstance(forward_batch_size, int)
        or forward_batch_size < 1
    ):
        raise FreezeError("white-box forward_batch_size must be a positive integer")
    checkpoint_workers = extraction.get("checkpoint_workers", 1)
    if (
        isinstance(checkpoint_workers, bool)
        or not isinstance(checkpoint_workers, int)
        or not 1 <= checkpoint_workers <= 5
    ):
        raise FreezeError("white-box checkpoint_workers must be an integer in [1, 5]")
    sample_shards = extraction.get("sample_shards_per_checkpoint", 1)
    if (
        isinstance(sample_shards, bool)
        or not isinstance(sample_shards, int)
        or not 1 <= sample_shards <= 8
    ):
        raise FreezeError(
            "white-box sample_shards_per_checkpoint must be an integer in [1, 8]"
        )
    parallel_workers = extraction.get(
        "max_parallel_whitebox_workers", checkpoint_workers
    )
    if (
        isinstance(parallel_workers, bool)
        or not isinstance(parallel_workers, int)
        or not 1 <= parallel_workers <= 20
    ):
        raise FreezeError(
            "white-box max_parallel_whitebox_workers must be an integer in [1, 20]"
        )
    if extraction.get("label_free_interval_selection") is not True:
        raise FreezeError("final white-box interval selection must be label-free")
    if extraction.get("include_token_details") is not False:
        raise FreezeError("final extraction must not retain token-level details")
    if extraction.get("max_windows_public") is not None:
        raise FreezeError("public-incident window caps are forbidden in final extraction")
    if extraction.get("condition_view") != "symmetric_stripped_v1":
        raise FreezeError("final white-box extraction must use the label-symmetric stripped condition view")
    if extraction.get("precision") not in {"fp32", "bf16", "amp"}:
        raise FreezeError("invalid frozen white-box precision")
    if extraction.get("device") not in {"cpu", "cuda", "mps", "auto"}:
        raise FreezeError("invalid frozen white-box device")
    if (
        not isinstance(extraction.get("temperature"), (int, float))
        or float(extraction["temperature"]) <= 0
        or not isinstance(extraction.get("top_p"), (int, float))
        or not 0 < float(extraction["top_p"]) <= 1
        or extraction.get("attention_implementation") not in {"sdpa", "eager", "flash_attention_2"}
        or int(extraction.get("seed", -1)) < 0
        or not str(extraction.get("result_schema_version") or "")
    ):
        raise FreezeError("white-box numerical/checkpoint settings are incomplete")
    try:
        search_protocol = canonical_search_protocol(
            extraction.get("required_search_protocol")
        )
        search_protocol_hash = search_protocol_sha256(search_protocol)
    except ValueError as exc:
        raise FreezeError(
            f"frozen white-box search protocol is invalid: {exc}"
        ) from exc
    if extraction.get("required_search_protocol") != search_protocol:
        raise FreezeError("frozen white-box search protocol is not canonical")
    if extraction.get("required_search_protocol_sha256") != search_protocol_hash:
        raise FreezeError("frozen white-box search protocol digest is inconsistent")
    candidate = search_protocol["candidate_interval_selection"]
    execution = search_protocol["execution"]
    if extraction.get("content_model_id") != candidate["content_model_id"]:
        raise FreezeError(
            "frozen extraction/content-model ID differs from its search protocol"
        )
    if extraction.get("content_model_sha256") != candidate["content_model_sha256"]:
        raise FreezeError(
            "frozen extraction/content-model SHA differs from its search protocol"
        )
    for extraction_field, execution_field in (
        ("result_schema_version", "result_schema_version"),
        ("precision", "precision"),
        ("attention_implementation", "attention_implementation"),
        ("windows_per_candidate_interval", "windows_per_interval"),
        ("forward_batch_size", "forward_batch_size"),
    ):
        if extraction.get(extraction_field) != execution.get(execution_field):
            raise FreezeError(
                "frozen white-box extraction differs from its search protocol: "
                f"{extraction_field}"
            )
    return protocol


def _validate_whitebox_search_protocol_lineage(
    calibration: Mapping[str, Any], report: Mapping[str, Any]
) -> tuple[dict[str, Any], str]:
    """Validate the calibrated searched statistic shared by model and report."""

    try:
        model_protocol = canonical_search_protocol(
            calibration.get("required_search_protocol")
        )
        report_protocol = canonical_search_protocol(
            report.get("required_search_protocol")
        )
        digest = search_protocol_sha256(model_protocol)
    except ValueError as exc:
        raise FreezeError(
            f"whitebox calibrated search protocol is invalid: {exc}"
        ) from exc
    if calibration.get("required_search_protocol") != model_protocol:
        raise FreezeError("whitebox model search protocol is not canonical")
    if report.get("required_search_protocol") != report_protocol:
        raise FreezeError("whitebox calibration report search protocol is not canonical")
    if report_protocol != model_protocol:
        raise FreezeError("whitebox model/report search protocols differ")
    if calibration.get("required_search_protocol_sha256") != digest:
        raise FreezeError("whitebox model search protocol digest is inconsistent")
    if report.get("required_search_protocol_sha256") != digest:
        raise FreezeError("whitebox calibration report search protocol digest differs")
    return model_protocol, digest


def _validate_checkpoint_vendor_binding(
    vendor_root: Path, checkpoint_rows: Iterable[Mapping[str, Any]]
) -> None:
    for row in checkpoint_rows:
        name = str(row.get("name") or "")
        config = vendor_root / "configs" / "inference" / f"{name}.yaml"
        try:
            text = config.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise FreezeError(f"cannot read frozen checkpoint config: {name}") from exc
        match = re.search(r"(?m)^\s*model_path\s*:\s*['\"]?([^'\"#\s]+)", text)
        if match is None or match.group(1) != str(row.get("model_id") or ""):
            raise FreezeError(
                f"checkpoint {name!r} model ID does not match its Mapperatorinator config"
            )


def _json_artifact(root: Path, descriptor: Mapping[str, Any], label: str) -> Mapping[str, Any]:
    path = _validate_descriptor(root, descriptor, verify_file=True)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise FreezeError(f"frozen {label} is not valid JSON") from exc
    if not isinstance(value, Mapping):
        raise FreezeError(f"frozen {label} must be a JSON object")
    return value


def _validate_production_semantics(
    root: Path,
    models: Mapping[str, Mapping[str, Any]],
    training: Mapping[str, Mapping[str, Any]],
    calibration_reports: Mapping[str, Mapping[str, Any]],
    human: Mapping[str, Any],
) -> None:
    """Reject a structurally complete freeze containing uncalibrated artifacts."""

    human_sha = str(human.get("sha256") or "")
    for channel in sorted(LEARNED_CHANNELS):
        model = _json_artifact(root, models[channel], f"{channel} production model")
        train_report = _json_artifact(root, training[channel], f"{channel} training report")
        calibration_report = _json_artifact(
            root, calibration_reports[channel], f"{channel} calibration report"
        )
        if not model.get("model_id") or model.get("schema_version") is None:
            raise FreezeError(f"{channel} production model lacks schema/model identity")
        calibration = model.get("calibration")
        if not isinstance(calibration, Mapping):
            raise FreezeError(f"{channel} production model is not calibrated")
        scores = calibration.get("human_scores")
        if not isinstance(scores, list) or len(scores) != EXPECTED_FINAL_MAPS:
            raise FreezeError(
                f"{channel} calibration must contain exactly 3000 independent human-null scores"
            )
        try:
            numeric_scores = [float(value) for value in scores]
        except (TypeError, ValueError) as exc:
            raise FreezeError(f"{channel} calibration scores are not numeric") from exc
        if any(not math.isfinite(value) for value in numeric_scores) or numeric_scores != sorted(
            numeric_scores
        ):
            raise FreezeError(f"{channel} calibration scores must be finite and sorted")
        minimum = calibration.get("minimum_conformal_p")
        if not isinstance(minimum, (int, float)) or not math.isclose(
            float(minimum), 1.0 / (EXPECTED_FINAL_MAPS + 1), rel_tol=1e-12, abs_tol=1e-15
        ):
            raise FreezeError(f"{channel} calibration has the wrong conformal resolution")
        thresholds = calibration.get("thresholds")
        if not isinstance(thresholds, Mapping):
            raise FreezeError(f"{channel} calibration thresholds are absent")
        for threshold_name in (
            "elevated_np_fpr_1pct_delta_5pct",
            "high_np_fpr_0_1pct_delta_5pct",
        ):
            threshold = thresholds.get(threshold_name)
            if (
                not isinstance(threshold, Mapping)
                or threshold.get("supported") is not True
                or threshold.get("operator") != ">"
                or int(threshold.get("n", 0)) != EXPECTED_FINAL_MAPS
                or not isinstance(threshold.get("threshold"), (int, float))
                or not math.isfinite(float(threshold["threshold"]))
            ):
                raise FreezeError(f"{channel} calibrated threshold is unavailable: {threshold_name}")
        pre_hash = str(calibration.get("pre_calibration_model_sha256") or "").casefold()
        if not HEX64.fullmatch(pre_hash):
            raise FreezeError(f"{channel} calibration lacks its pre-calibration model hash")
        if calibration_report.get("pre_calibration_model_sha256") != pre_hash:
            raise FreezeError(f"{channel} calibration report has another pre-calibration lineage")
        if str(calibration_report.get("calibrated_model_sha256") or "").casefold() != str(
            models[channel].get("sha256") or ""
        ):
            raise FreezeError(f"{channel} calibration report is not bound to the production model")
        if (
            int(calibration_report.get("maps", 0)) != EXPECTED_FINAL_MAPS
            or int(calibration_report.get("independent_sets", 0)) != EXPECTED_FINAL_MAPS
        ):
            raise FreezeError(f"{channel} calibration report does not cover 3000 independent sets")
        if channel == "whitebox":
            if model.get("oof_report") != train_report:
                raise FreezeError("whitebox training report is not embedded in the production artifact")
            _validate_whitebox_search_protocol_lineage(calibration, calibration_report)
            required = calibration.get("required_checkpoints")
            if not isinstance(required, list) or not required:
                raise FreezeError("whitebox calibration does not require exact checkpoint coverage")
            settings = calibration.get("required_checkpoint_settings")
            if not isinstance(settings, Mapping) or sorted(settings) != sorted(required):
                raise FreezeError("whitebox calibration checkpoint settings coverage is incomplete")
            normalized_settings: dict[str, dict[str, Any]] = {}
            for checkpoint, raw_settings in settings.items():
                if not isinstance(raw_settings, Mapping):
                    raise FreezeError("whitebox checkpoint settings contain a non-object")
                temperature = raw_settings.get("temperature")
                top_p = raw_settings.get("top_p")
                schema = str(raw_settings.get("schema_version") or "")
                condition_view = str(raw_settings.get("condition_view") or "")
                if (
                    not isinstance(temperature, (int, float))
                    or not math.isfinite(float(temperature))
                    or float(temperature) <= 0
                    or not isinstance(top_p, (int, float))
                    or not math.isfinite(float(top_p))
                    or not 0 < float(top_p) <= 1
                    or not schema
                    or condition_view != "symmetric_stripped_v1"
                ):
                    raise FreezeError("whitebox checkpoint settings are malformed")
                normalized_settings[str(checkpoint).strip().casefold()] = {
                    "temperature": float(temperature),
                    "top_p": float(top_p),
                    "schema_version": schema,
                    "condition_view": condition_view,
                }
            settings_hash = hashlib.sha256(canonical_json_bytes(normalized_settings)).hexdigest()
            if settings_hash != str(
                calibration.get("required_checkpoint_settings_sha256") or ""
            ):
                raise FreezeError("whitebox calibration does not freeze checkpoint settings")
        else:
            if str(train_report.get("model_sha256") or "").casefold() != pre_hash:
                raise FreezeError(f"{channel} training report is not the calibrated model lineage")

        # Content/forensic/fusion/deep all retain the original preregistered
        # human manifest identity. White-box binds a derived exact-audio
        # manifest; deep fusion independently reconciles both.
        if channel != "whitebox" and str(
            calibration.get("human_manifest_sha256") or ""
        ).casefold() != human_sha:
            raise FreezeError(f"{channel} calibration used another human preregistration")

    registry = _json_artifact(root, models["revision_registry"], "revision registry")
    exact = registry.get("exact_revisions")
    if int(registry.get("schema_version", 0)) != 1 or not isinstance(exact, list) or not exact:
        raise FreezeError("production revision registry is empty or has the wrong schema")
    seen: set[str] = set()
    positives = 0
    for row in exact:
        if not isinstance(row, Mapping):
            raise FreezeError("revision registry contains a non-object exact revision")
        sha256 = str(row.get("sha256") or "").casefold()
        md5 = str(row.get("md5") or "").casefold()
        if (
            not HEX64.fullmatch(sha256)
            or not re.fullmatch(r"[0-9a-f]{32}", md5)
            or int(row.get("bytes", 0)) < 1
            or sha256 in seen
        ):
            raise FreezeError("revision registry exact identities are malformed or duplicated")
        seen.add(sha256)
        positives += row.get("exact_verified_positive") is True
    if positives < 1:
        raise FreezeError("revision registry contains no exact verified public positive")


def build_payload(
    *,
    root: Path,
    production_models: Mapping[str, Path],
    training_reports: Mapping[str, Path],
    calibration_reports: Mapping[str, Path],
    human_manifest: Path,
    generated_heldout_manifests: Mapping[str, Path],
    incident_manifests: Mapping[str, Path],
    hard_negative_manifests: Mapping[str, Path],
    critical_sources: Mapping[str, Path],
    vendor_root: Path,
    checkpoints: Iterable[Mapping[str, Any]],
    whitebox_extraction: Mapping[str, Any],
    lora_robustness_manifests: Iterable[Path] | None = None,
    production_profile: bool = False,
) -> dict[str, Any]:
    """Build a deterministic payload without parsing the human manifest."""

    root = root.resolve()
    checkpoint_rows = [dict(row) for row in checkpoints]
    checkpoint_names = [str(row.get("name") or "") for row in checkpoint_rows]
    _validate_checkpoint_vendor_binding(vendor_root.resolve(), checkpoint_rows)
    lora_manifests = sorted(
        (Path(path).expanduser() for path in (lora_robustness_manifests or ())),
        key=lambda path: project_token(root, path).casefold(),
    )
    if lora_manifests and len(lora_manifests) != LORA_ROBUSTNESS_ADAPTERS:
        raise FreezeError("LoRA robustness freeze input requires exactly four child manifests")
    if production_profile and len(lora_manifests) != LORA_ROBUSTNESS_ADAPTERS:
        raise FreezeError("production freeze requires all four LoRA robustness child manifests")
    payload = {
        "kind": "one_shot_blind_human_evaluation",
        "protocol": {
            "split": FINAL_SPLIT,
            "expected_maps": EXPECTED_FINAL_MAPS,
            "expected_unique_set_ids": EXPECTED_FINAL_MAPS,
            "independence_unit": "unique BeatmapSetID/source song",
            "one_shot": True,
            "thresholds_frozen": True,
            "human_manifest_parsed_before_freeze": False,
            "external_robustness_profile": (
                "production_required_4x20_lora"
                if production_profile
                else "synthetic_compatibility_optional_lora"
            ),
            "whitebox_extraction": dict(whitebox_extraction),
        },
        "artifacts": {
            "production_models": _descriptors(root, production_models),
            "training_reports": _descriptors(root, training_reports),
            "calibration_reports": _descriptors(root, calibration_reports),
            "human_preregistered_manifest": describe_file(
                root, human_manifest, "human_preregistered_manifest"
            ),
            "generated_heldout_manifests": _descriptors(root, generated_heldout_manifests),
            "incident_manifests": _descriptors(root, incident_manifests),
            "hard_negative_manifests": _descriptors(root, hard_negative_manifests),
            "critical_sources": _descriptors(root, critical_sources),
        },
        "whitebox": {
            "vendor": describe_vendor(root, vendor_root, checkpoint_names),
            "checkpoints": sorted(checkpoint_rows, key=lambda row: str(row.get("name"))),
        },
    }
    if lora_manifests:
        payload["artifacts"]["lora_robustness_manifests"] = [
            describe_file(root, path, f"lora_robustness_child_{index}")
            for index, path in enumerate(lora_manifests, 1)
        ]
    validate_payload(payload, root=root, verify_files=True, require_checkpoint_snapshots=False)
    return payload


def validate_payload(
    payload: Any,
    *,
    root: Path,
    verify_files: bool,
    checkpoint_snapshots: Mapping[str, Path] | None = None,
    require_checkpoint_snapshots: bool = False,
) -> dict[str, Any]:
    if not isinstance(payload, Mapping) or payload.get("kind") != "one_shot_blind_human_evaluation":
        raise FreezeError("not an osu! AI detector blind-evaluation freeze payload")
    protocol = _validate_protocol(payload.get("protocol"))
    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, Mapping):
        raise FreezeError("frozen artifacts are absent")

    models = _role_map(artifacts.get("production_models"), category="production_models")
    training = _role_map(artifacts.get("training_reports"), category="training_reports")
    calibration = _role_map(artifacts.get("calibration_reports"), category="calibration_reports")
    sources = _role_map(artifacts.get("critical_sources"), category="critical_sources")
    heldout = _role_map(
        artifacts.get("generated_heldout_manifests"), category="generated_heldout_manifests"
    )
    incidents = _role_map(artifacts.get("incident_manifests"), category="incident_manifests")
    hard_negatives = _role_map(
        artifacts.get("hard_negative_manifests"), category="hard_negative_manifests"
    )
    lora_raw = artifacts.get("lora_robustness_manifests")
    lora_manifests: dict[str, Mapping[str, Any]] = {}
    if lora_raw is not None:
        lora_manifests = _role_map(
            lora_raw, category="lora_robustness_manifests"
        )
        if set(lora_manifests) != {
            f"lora_robustness_child_{index}"
            for index in range(1, LORA_ROBUSTNESS_ADAPTERS + 1)
        }:
            raise FreezeError("LoRA robustness requires exactly four frozen child manifests")
    if set(models) != set(PRODUCTION_MODEL_ROLES):
        raise FreezeError(
            f"production model roles must be exactly {sorted(PRODUCTION_MODEL_ROLES)}"
        )
    if set(training) != set(LEARNED_CHANNELS):
        raise FreezeError(f"training report roles must be exactly {sorted(LEARNED_CHANNELS)}")
    if set(calibration) != set(LEARNED_CHANNELS):
        raise FreezeError(f"calibration report roles must be exactly {sorted(LEARNED_CHANNELS)}")
    if not CRITICAL_SOURCE_ROLES.issubset(sources):
        raise FreezeError(
            "critical evaluator sources are incomplete; missing="
            f"{sorted(CRITICAL_SOURCE_ROLES - set(sources))}"
        )
    if not heldout or not incidents or not hard_negatives:
        raise FreezeError("heldout, incident and hard-negative manifest categories must all be non-empty")
    robustness_profile = protocol.get("external_robustness_profile")
    if robustness_profile not in {
        "production_required_4x20_lora",
        "synthetic_compatibility_optional_lora",
    }:
        raise FreezeError("external robustness profile is absent or unsupported")
    if robustness_profile == "production_required_4x20_lora" and not lora_manifests:
        raise FreezeError("production freeze is missing the four LoRA robustness manifests")

    human = artifacts.get("human_preregistered_manifest")
    if not isinstance(human, Mapping) or human.get("role") != "human_preregistered_manifest":
        raise FreezeError("human preregistration descriptor is absent")
    all_descriptors = (
        list(models.values())
        + list(training.values())
        + list(calibration.values())
        + list(sources.values())
        + list(heldout.values())
        + list(incidents.values())
        + list(hard_negatives.values())
        + list(lora_manifests.values())
        + [human]
    )
    for descriptor in all_descriptors:
        _validate_descriptor(root, descriptor, verify_file=verify_files)
    lora_identity: dict[str, Any] | None = None
    if verify_files:
        _validate_production_semantics(root, models, training, calibration, human)
        if lora_manifests:
            lora_identity = validate_lora_robustness_manifest(
                root,
                [
                    lora_manifests[f"lora_robustness_child_{index}"]
                    for index in range(1, LORA_ROBUSTNESS_ADAPTERS + 1)
                ],
            )

    whitebox = payload.get("whitebox")
    if not isinstance(whitebox, Mapping) or not isinstance(whitebox.get("vendor"), Mapping):
        raise FreezeError("white-box vendor identity is absent")
    vendor_root: Path | None = None
    if verify_files:
        vendor_root = _verify_vendor(root, whitebox["vendor"])
    checkpoints = _verify_checkpoints(
        whitebox.get("checkpoints"),
        checkpoint_snapshots,
        require_snapshots=require_checkpoint_snapshots,
    )
    if lora_identity is not None:
        _validate_lora_checkpoint_bindings(lora_identity, checkpoints)
    if vendor_root is not None:
        _validate_checkpoint_vendor_binding(vendor_root, checkpoints.values())
    extraction = protocol["whitebox_extraction"]
    if sorted(extraction.get("checkpoints") or []) != sorted(checkpoints):
        raise FreezeError("extraction checkpoint list does not match frozen checkpoint identities")
    if verify_files:
        whitebox_model = _json_artifact(root, models["whitebox"], "whitebox production model")
        whitebox_calibration = whitebox_model.get("calibration") or {}
        required = whitebox_calibration.get("required_checkpoints")
        if not isinstance(required, list) or sorted(required) != sorted(checkpoints):
            raise FreezeError(
                "whitebox calibrated checkpoint coverage does not exactly match frozen snapshots"
            )
        whitebox_report = _json_artifact(
            root, calibration["whitebox"], "whitebox calibration report"
        )
        if sorted(whitebox_report.get("required_checkpoints") or []) != sorted(checkpoints):
            raise FreezeError("whitebox calibration report has different checkpoint coverage")
        settings_hash = whitebox_calibration.get("required_checkpoint_settings_sha256")
        if whitebox_report.get("required_checkpoint_settings_sha256") != settings_hash:
            raise FreezeError("whitebox checkpoint settings lineage differs between model/report")
        _validate_whitebox_checkpoint_identities(
            whitebox_calibration, whitebox_report, checkpoints
        )
        calibrated_search_protocol, calibrated_search_protocol_hash = (
            _validate_whitebox_search_protocol_lineage(
                whitebox_calibration, whitebox_report
            )
        )
        frozen_search_protocol = canonical_search_protocol(
            extraction.get("required_search_protocol")
        )
        if calibrated_search_protocol != frozen_search_protocol:
            raise FreezeError(
                "frozen extraction search protocol differs from whitebox calibration"
            )
        if (
            extraction.get("required_search_protocol_sha256")
            != calibrated_search_protocol_hash
        ):
            raise FreezeError(
                "frozen extraction search protocol digest differs from whitebox calibration"
            )
        settings_by_checkpoint = whitebox_calibration.get("required_checkpoint_settings") or {}
        for checkpoint in checkpoints:
            settings = settings_by_checkpoint.get(checkpoint)
            if not isinstance(settings, Mapping) or any(
                settings.get(field) != extraction.get(extraction_field)
                for field, extraction_field in (
                    ("temperature", "temperature"),
                    ("top_p", "top_p"),
                    ("schema_version", "result_schema_version"),
                    ("condition_view", "condition_view"),
                )
            ):
                raise FreezeError(
                    f"frozen extraction settings differ from whitebox calibration: {checkpoint}"
                )
    content_hash = models["content"].get("sha256")
    if extraction.get("content_model_sha256") != content_hash:
        raise FreezeError("white-box selection is not bound to the frozen content model")
    candidate_protocol = canonical_search_protocol(
        extraction.get("required_search_protocol")
    )["candidate_interval_selection"]
    if candidate_protocol.get("content_model_sha256") != content_hash:
        raise FreezeError(
            "white-box search protocol is not bound to the frozen content model bytes"
        )
    if verify_files:
        content_model = _json_artifact(root, models["content"], "content production model")
        if candidate_protocol.get("content_model_id") != content_model.get("model_id"):
            raise FreezeError(
                "white-box search protocol is not bound to the frozen content model ID"
            )
    return dict(payload)


def envelope_for_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    digest = hashlib.sha256(canonical_json_bytes(payload)).hexdigest()
    return {"schema": SCHEMA, "payload_sha256": digest, "payload": dict(payload)}


def _envelope_bytes(envelope: Mapping[str, Any]) -> bytes:
    return json.dumps(
        envelope,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    ).encode("utf-8") + b"\n"


def _write_bytes_once(destination: Path, candidate: bytes, *, description: str) -> None:
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.read_bytes() != candidate:
            raise FreezeError(f"refusing to replace a different {description}: {destination}")
        return
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "wb") as handle:
            handle.write(candidate)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, destination)
        except FileExistsError:
            if destination.read_bytes() != candidate:
                raise FreezeError(
                    f"a different {description} was concurrently created: {destination}"
                )
        except OSError as exc:
            # Do not fall back to writing the destination directly: another
            # process could observe a partial "freeze". Filesystems without
            # atomic hard-link publication are unsupported for the one-shot
            # protocol and therefore fail closed.
            raise FreezeError(
                f"cannot atomically publish {description} on this filesystem: {destination}"
            ) from exc
    finally:
        temporary.unlink(missing_ok=True)


def write_freeze_once(path: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Atomically create an immutable freeze, or accept an identical rerun."""

    envelope = envelope_for_payload(payload)
    candidate = _envelope_bytes(envelope)
    _write_bytes_once(path, candidate, description="evaluation freeze")
    return envelope


def load_freeze(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FreezeError(f"evaluation freeze is required and missing: {path}")
    try:
        raw = path.read_bytes()
        value = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise FreezeError(f"cannot read evaluation freeze: {path}") from exc
    if not isinstance(value, Mapping) or value.get("schema") != SCHEMA:
        raise FreezeError("unsupported evaluation freeze schema")
    payload = value.get("payload")
    claimed = str(value.get("payload_sha256") or "").casefold()
    observed = hashlib.sha256(canonical_json_bytes(payload)).hexdigest()
    if not HEX64.fullmatch(claimed) or claimed != observed:
        raise FreezeError("evaluation freeze payload digest does not match")
    if raw != _envelope_bytes(value):
        raise FreezeError("evaluation freeze bytes are not the canonical immutable encoding")
    return dict(value)


def verify_freeze(
    path: Path,
    *,
    root: Path,
    consumer_role: str,
    consumer_path: Path,
    checkpoint_snapshots: Mapping[str, Path] | None = None,
    require_checkpoint_snapshots: bool = True,
) -> dict[str, Any]:
    """Verify the complete freeze before a final-test consumer may proceed."""

    project_token(root, path)
    envelope = load_freeze(path)
    payload = validate_payload(
        envelope["payload"],
        root=root,
        verify_files=True,
        checkpoint_snapshots=checkpoint_snapshots,
        require_checkpoint_snapshots=require_checkpoint_snapshots,
    )
    sources = _role_map(payload["artifacts"]["critical_sources"], category="critical_sources")
    role = _role(consumer_role)
    if role not in sources:
        raise FreezeError(f"consumer role is not frozen: {role}")
    observed_token = project_token(root, consumer_path)
    if sources[role].get("token") != observed_token:
        raise FreezeError(f"the running {role} is not the frozen source path")
    _validate_descriptor(root, sources[role], verify_file=True)
    return {
        "envelope": envelope,
        "payload": payload,
        "payload_sha256": envelope["payload_sha256"],
        "freeze_file_sha256": sha256_path(path),
    }


def frozen_role(payload: Mapping[str, Any], category: str, role: str) -> Mapping[str, Any]:
    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, Mapping):
        raise FreezeError("frozen artifacts are absent")
    rows = _role_map(artifacts.get(category), category=category)
    try:
        return rows[role]
    except KeyError as exc:
        raise FreezeError(f"frozen role {category}/{role} is absent") from exc


def _hash_md5_sha256(path: Path) -> tuple[int, str, str]:
    size = 0
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            size += len(block)
            md5.update(block)
            sha256.update(block)
    return size, md5.hexdigest(), sha256.hexdigest()


def final_audio_seal_path(manifest_path: Path) -> Path:
    return manifest_path.with_suffix(manifest_path.suffix + ".seal.json")


def write_final_audio_manifest_seal_once(
    manifest_path: Path,
    *,
    root: Path,
    gate: Mapping[str, Any],
) -> Path:
    """Seal the completed post-freeze manifest without a circular self-hash."""

    manifest_path = _inside(root, manifest_path)
    if not manifest_path.is_file():
        raise FreezeError("cannot seal a missing final audio manifest")
    builder = frozen_role(gate["payload"], "critical_sources", "final_audio_builder")
    payload = {
        "kind": "completed_final_audio_manifest",
        "manifest_token": project_token(root, manifest_path),
        "manifest_bytes": manifest_path.stat().st_size,
        "manifest_sha256": sha256_path(manifest_path),
        "evaluation_freeze_payload_sha256": gate["payload_sha256"],
        "evaluation_freeze_file_sha256": gate["freeze_file_sha256"],
        "final_audio_builder_sha256": builder["sha256"],
        "expected_maps": EXPECTED_FINAL_MAPS,
    }
    envelope = {
        "schema": AUDIO_MANIFEST_SEAL_SCHEMA,
        "payload_sha256": hashlib.sha256(canonical_json_bytes(payload)).hexdigest(),
        "payload": payload,
    }
    seal = final_audio_seal_path(manifest_path)
    _write_bytes_once(seal, _envelope_bytes(envelope), description="final audio manifest seal")
    return seal


def verify_final_audio_manifest_seal(
    manifest_path: Path,
    *,
    root: Path,
    gate: Mapping[str, Any],
) -> dict[str, Any]:
    manifest_path = _inside(root, manifest_path)
    seal_path = final_audio_seal_path(manifest_path)
    if not seal_path.is_file():
        raise FreezeError("completed final audio manifest has no immutable seal")
    try:
        raw = seal_path.read_bytes()
        envelope = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise FreezeError("cannot read final audio manifest seal") from exc
    if not isinstance(envelope, Mapping) or envelope.get("schema") != AUDIO_MANIFEST_SEAL_SCHEMA:
        raise FreezeError("unsupported final audio manifest seal schema")
    payload = envelope.get("payload")
    if not isinstance(payload, Mapping):
        raise FreezeError("final audio manifest seal has no payload")
    claimed = str(envelope.get("payload_sha256") or "")
    if (
        not HEX64.fullmatch(claimed)
        or hashlib.sha256(canonical_json_bytes(payload)).hexdigest() != claimed
        or raw != _envelope_bytes(envelope)
    ):
        raise FreezeError("final audio manifest seal is not canonical or digest-valid")
    builder = frozen_role(gate["payload"], "critical_sources", "final_audio_builder")
    expected = {
        "kind": "completed_final_audio_manifest",
        "manifest_token": project_token(root, manifest_path),
        "manifest_bytes": manifest_path.stat().st_size if manifest_path.is_file() else -1,
        "manifest_sha256": sha256_path(manifest_path) if manifest_path.is_file() else None,
        "evaluation_freeze_payload_sha256": gate["payload_sha256"],
        "evaluation_freeze_file_sha256": gate["freeze_file_sha256"],
        "final_audio_builder_sha256": builder["sha256"],
        "expected_maps": EXPECTED_FINAL_MAPS,
    }
    if canonical_json_bytes(payload) != canonical_json_bytes(expected):
        raise FreezeError("final audio manifest or its freeze/builder binding changed after sealing")
    return dict(envelope)


def validate_final_audio_manifest(
    manifest_path: Path,
    *,
    root: Path,
    gate: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Validate a complete builder-bound final corpus and re-hash every file.

    ``gate`` must be the result of :func:`verify_freeze`.  This function is
    intentionally unavailable as a shortcut around that call: it requires the
    verified payload and binds the post-freeze corpus back to the frozen human
    preregistration and builder source.
    """

    if not isinstance(gate, Mapping) or not isinstance(gate.get("payload"), Mapping):
        raise FreezeError("a verified evaluation gate is required for final audio validation")
    root = root.resolve()
    manifest_path = _inside(root, manifest_path)
    if not manifest_path.is_file():
        raise FreezeError(f"final audio manifest is missing: {manifest_path}")
    verify_final_audio_manifest_seal(manifest_path, root=root, gate=gate)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise FreezeError(f"cannot parse final audio manifest: {manifest_path}") from exc
    payload = gate["payload"]
    human = payload["artifacts"]["human_preregistered_manifest"]
    builder = frozen_role(payload, "critical_sources", "final_audio_builder")
    expected_bindings = {
        "source_split": FINAL_SPLIT,
        "source_manifest": human["token"],
        "source_manifest_sha256": human["sha256"],
        "evaluation_freeze_payload_sha256": gate.get("payload_sha256"),
        "evaluation_freeze_file_sha256": gate.get("freeze_file_sha256"),
        "final_audio_builder": builder["token"],
        "final_audio_builder_sha256": builder["sha256"],
    }
    for field, expected in expected_bindings.items():
        if manifest.get(field) != expected:
            raise FreezeError(f"final audio manifest has an invalid freeze binding: {field}")
    if manifest.get("complete") is not True:
        raise FreezeError("final audio manifest is partial or not final-audited")
    if (
        int(manifest.get("selected_records", 0)) != EXPECTED_FINAL_MAPS
        or int(manifest.get("expected_unique_set_ids", 0)) != EXPECTED_FINAL_MAPS
    ):
        raise FreezeError("final audio manifest is not bound to exactly 3000 independent sets")
    if manifest.get("training_or_calibration_use_forbidden") is not True:
        raise FreezeError("final audio manifest does not forbid training/calibration use")
    if manifest.get("status_counts") != {"verified": EXPECTED_FINAL_MAPS}:
        raise FreezeError("final audio manifest does not contain 3000 verified rows")
    audit = manifest.get("final_file_audit")
    if not isinstance(audit, Mapping) or any(
        audit.get(field) is not True
        for field in ("all_chart_hashes_match_preregistration", "all_audio_hashes_match_manifest")
    ):
        raise FreezeError("final audio manifest lacks the builder's complete file audit")

    output_root = resolve_project_token(root, str(manifest.get("output") or ""))
    rows = manifest.get("records")
    if not isinstance(rows, list) or len(rows) != EXPECTED_FINAL_MAPS:
        raise FreezeError("final audio manifest must contain exactly 3000 rows")

    # Parse the preregistration only after the complete freeze gate was passed.
    source_path = resolve_project_token(root, str(human["token"]))
    try:
        source = json.loads(source_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise FreezeError("cannot parse frozen human preregistration after gate") from exc
    source_rows = source.get("records")
    if not isinstance(source_rows, list):
        raise FreezeError("frozen human preregistration has no records list")
    expected: dict[int, Mapping[str, Any]] = {}
    expected_maps: set[int] = set()
    for source_row in source_rows:
        if not isinstance(source_row, Mapping):
            raise FreezeError("human preregistration contains a non-object record")
        if str(source_row.get("split") or "").strip().casefold() != FINAL_SPLIT:
            continue
        if source_row.get("status") != "verified":
            raise FreezeError("human preregistration contains a non-verified final row")
        try:
            set_id = int(source_row["set_id"])
            beatmap_id = int(source_row["beatmap_id"])
        except (KeyError, TypeError, ValueError) as exc:
            raise FreezeError("human preregistration contains invalid final IDs") from exc
        md5 = str(source_row.get("md5") or "").casefold()
        sha256 = str(source_row.get("sha256") or "").casefold()
        if (
            set_id in expected
            or beatmap_id in expected_maps
            or not re.fullmatch(r"[0-9a-f]{32}", md5)
            or md5 != str(source_row.get("expected_md5") or "").casefold()
            or not HEX64.fullmatch(sha256)
        ):
            raise FreezeError("human preregistration final identities/hashes are not unique and exact")
        expected[set_id] = source_row
        expected_maps.add(beatmap_id)
    if len(expected) != EXPECTED_FINAL_MAPS:
        raise FreezeError("frozen human preregistration is not exactly 3000 unique final sets")

    observed_sets: set[int] = set()
    observed_maps: set[int] = set()
    validated: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise FreezeError("final audio manifest contains a non-object row")
        if row.get("status") != "verified" or str(row.get("split") or "").casefold() != FINAL_SPLIT:
            raise FreezeError("final audio manifest mixes split/status values")
        try:
            set_id = int(row["set_id"])
            beatmap_id = int(row["beatmap_id"])
        except (KeyError, TypeError, ValueError) as exc:
            raise FreezeError("final audio manifest contains invalid IDs") from exc
        source_row = expected.get(set_id)
        if (
            source_row is None
            or beatmap_id != int(source_row["beatmap_id"])
            or set_id in observed_sets
            or beatmap_id in observed_maps
        ):
            raise FreezeError("final audio manifest has duplicate or unregistered sample identities")
        if row.get("sample_id") != f"human-{FINAL_SPLIT}:{set_id}:{beatmap_id}":
            raise FreezeError("final audio manifest sample_id is inconsistent")
        chart = row.get("chart")
        audio = row.get("audio")
        if not isinstance(chart, Mapping) or not isinstance(audio, Mapping):
            raise FreezeError("final audio manifest row lacks chart/audio evidence")
        chart_path = resolve_project_token(root, str(chart.get("path") or ""))
        audio_path = resolve_project_token(root, str(audio.get("path") or ""))
        for retained in (chart_path, audio_path):
            try:
                retained.relative_to(output_root)
            except ValueError as exc:
                raise FreezeError("final retained file is outside the independent output directory") from exc
            if not retained.is_file():
                raise FreezeError("final retained chart/audio file is missing")
        chart_size, chart_md5, chart_sha = _hash_md5_sha256(chart_path)
        audio_size, audio_md5, audio_sha = _hash_md5_sha256(audio_path)
        if (
            chart_size != int(chart.get("bytes", -1))
            or chart_md5 != str(source_row["md5"]).casefold()
            or chart_sha != str(source_row["sha256"]).casefold()
            or chart_md5 != str(chart.get("md5") or "").casefold()
            or chart_sha != str(chart.get("sha256") or "").casefold()
            or chart_md5 != str(row.get("expected_chart_md5") or "").casefold()
            or chart_sha != str(row.get("expected_chart_sha256") or "").casefold()
        ):
            raise FreezeError("final retained chart is not the exact preregistered revision")
        if (
            audio_size != int(audio.get("bytes", -1))
            or audio_md5 != str(audio.get("md5") or "").casefold()
            or audio_sha != str(audio.get("sha256") or "").casefold()
        ):
            raise FreezeError("final retained audio changed after builder audit")
        observed_sets.add(set_id)
        observed_maps.add(beatmap_id)
        validated.append(
            {
                **dict(row),
                "chart_path": chart_path,
                "audio_path": audio_path,
            }
        )
    if observed_sets != set(expected) or len(observed_maps) != EXPECTED_FINAL_MAPS:
        raise FreezeError("final audio manifest is incomplete")
    return validated


def authorize_final_extraction(
    *,
    freeze_path: Path,
    root: Path,
    extractor_path: Path,
    audio_manifest_path: Path,
    checkpoint: str,
    checkpoint_snapshots: Mapping[str, Path],
    vendor_root: Path,
    content_model: Path,
    precision: str,
    device: str,
    temperature: float,
    top_p: float,
    attention_implementation: str,
    seed: int,
    result_schema_version: str,
    condition_view: str,
    windows_per_candidate_interval: int,
    include_token_details: bool,
    max_windows_public: int | None,
    forward_batch_size: int = 1,
) -> dict[str, Any]:
    """Open the sole legal final-test route into white-box extraction."""

    gate = verify_freeze(
        freeze_path,
        root=root,
        consumer_role="whitebox_extractor",
        consumer_path=extractor_path,
        checkpoint_snapshots=checkpoint_snapshots,
        require_checkpoint_snapshots=True,
    )
    extraction = gate["payload"]["protocol"]["whitebox_extraction"]
    checkpoints = _verify_checkpoints(
        gate["payload"]["whitebox"]["checkpoints"],
        checkpoint_snapshots,
        require_snapshots=True,
    )
    if checkpoint not in checkpoints:
        raise FreezeError(f"white-box checkpoint is not frozen: {checkpoint}")
    content_descriptor = frozen_role(gate["payload"], "production_models", "content")
    if project_token(root, content_model) != content_descriptor["token"]:
        raise FreezeError("final interval selection is not using the frozen content model path")
    if sha256_path(content_model) != content_descriptor["sha256"]:
        raise FreezeError("final interval selection content model changed")
    vendor = gate["payload"]["whitebox"]["vendor"]
    if project_token(root, vendor_root) != vendor["root_token"]:
        raise FreezeError("final extraction is not using the frozen Mapperatorinator checkout")
    observed_options = {
        "precision": precision,
        "device": device,
        "temperature": temperature,
        "top_p": top_p,
        "attention_implementation": attention_implementation,
        "seed": seed,
        "result_schema_version": result_schema_version,
        "condition_view": condition_view,
        "windows_per_candidate_interval": windows_per_candidate_interval,
        "forward_batch_size": forward_batch_size,
        "include_token_details": include_token_details,
        "max_windows_public": max_windows_public,
    }
    for field, observed in observed_options.items():
        if extraction.get(field) != observed:
            raise FreezeError(
                f"final white-box extraction option changed: {field}; "
                f"frozen={extraction.get(field)!r} observed={observed!r}"
            )
    whitebox_descriptor = frozen_role(gate["payload"], "production_models", "whitebox")
    whitebox_model = _json_artifact(root, whitebox_descriptor, "whitebox production model")
    expected_identity = (
        (whitebox_model.get("calibration") or {})
        .get("required_checkpoint_identities", {})
        .get(checkpoint)
    )
    if not isinstance(expected_identity, Mapping):
        raise FreezeError(f"whitebox calibrated identity is missing: {checkpoint}")
    checkpoint_snapshot = Path(checkpoint_snapshots[checkpoint]).expanduser().resolve()
    # Identity v2 binds logical repo/revision plus exact bytes but deliberately
    # ignores transport. Always load the already re-hashed local snapshot and
    # pass its logical provenance through WhiteboxCheckpoint; no blind sample
    # can trigger a cache-ref refresh or network lookup.
    checkpoint_model_path = checkpoint_snapshot
    offline_required = True
    rows = validate_final_audio_manifest(audio_manifest_path, root=root, gate=gate)
    return {
        **gate,
        "checkpoint": checkpoints[checkpoint],
        "checkpoint_snapshot": checkpoint_snapshot,
        "checkpoint_model_path": checkpoint_model_path,
        "checkpoint_runtime_identity": dict(expected_identity),
        "offline_required": offline_required,
        "audio_manifest_sha256": sha256_path(audio_manifest_path),
        "records": rows,
    }


__all__ = [
    "AUDIO_MANIFEST_SEAL_SCHEMA",
    "CRITICAL_SOURCE_ROLES",
    "EXPECTED_FINAL_MAPS",
    "FINAL_SPLIT",
    "FreezeError",
    "LEARNED_CHANNELS",
    "OPTIONAL_EXTERNAL_ROLES",
    "PRODUCTION_MODEL_ROLES",
    "SCHEMA",
    "VENDOR_REQUIRED_FILES",
    "build_payload",
    "authorize_final_extraction",
    "canonical_json_bytes",
    "describe_checkpoint",
    "describe_file",
    "describe_tree",
    "describe_vendor",
    "envelope_for_payload",
    "final_audio_seal_path",
    "frozen_role",
    "load_freeze",
    "project_token",
    "resolve_project_token",
    "sha256_path",
    "validate_payload",
    "validate_final_audio_manifest",
    "validate_lora_robustness_manifest",
    "verify_freeze",
    "verify_final_audio_manifest_seal",
    "write_final_audio_manifest_seal_once",
    "write_freeze_once",
]
