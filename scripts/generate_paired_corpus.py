from __future__ import annotations

import argparse
import copy
import functools
import hashlib
import inspect
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VENDORS = {
    "current": ROOT / "vendor" / "Mapperatorinator",
    "pre-halfstep": ROOT / "vendor" / "Mapperatorinator-pre-halfstep",
    "2025-08-27": ROOT / "vendor" / "history" / "2025-08-27",
    "2025-10-31": ROOT / "vendor" / "history" / "2025-10-31",
    "2026-01": ROOT / "vendor" / "history" / "2026-01",
}
PRE_HALFSTEP_MODEL_PATH_COMPAT_COMMIT = "34825ca60f2eba48b7a22ab7ce443c75abe3c22f"
CURRENT_MODEL_PATH_COMPAT_COMMIT = "f345d7dbd5e9fc94741c81e3f08dc2fd0d048a70"
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from osu_ai_detector.parser import Beatmap as ParsedBeatmap  # noqa: E402
from osu_ai_detector.parser import parse_beatmap  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _audio_path(chart: Path, beatmap: ParsedBeatmap) -> Path | None:
    filename = beatmap.properties.get("General", {}).get("AudioFilename", "")
    candidate = chart.parent / filename
    return candidate if filename and candidate.is_file() else None


def _select_reference(set_dir: Path) -> tuple[Path, ParsedBeatmap, Path] | None:
    candidates = []
    for path in set_dir.glob("*.osu"):
        try:
            beatmap = parse_beatmap(path)
        except Exception:
            continue
        audio = _audio_path(path, beatmap)
        if beatmap.mode == 0 and audio is not None and beatmap.hit_objects:
            candidates.append((beatmap.object_count, path, beatmap, audio))
    if not candidates:
        return None
    _, path, beatmap, audio = max(candidates, key=lambda item: item[0])
    return path, beatmap, audio


def _densest_window(beatmap: ParsedBeatmap, duration_ms: int) -> tuple[int, int]:
    times = sorted(obj.time for obj in beatmap.hit_objects)
    best_start = max(times[0] - 1500, 0)
    best_count = 0
    end_index = 0
    for start_index, time_value in enumerate(times):
        while end_index < len(times) and times[end_index] < time_value + duration_ms:
            end_index += 1
        count = end_index - start_index
        if count > best_count:
            best_count = count
            best_start = max(time_value - 1500, 0)
    # Mapperatorinator uses millisecond ranges for partial generation.
    return best_start, best_start + duration_ms


def _load_jobs(source: Path, duration_ms: int, limit: int | None) -> list[dict[str, object]]:
    jobs = []
    for set_dir in sorted((item for item in source.iterdir() if item.is_dir()), key=lambda item: int(item.name)):
        selected = _select_reference(set_dir)
        if selected is None:
            continue
        chart, beatmap, audio = selected
        start_ms, end_ms = _densest_window(beatmap, duration_ms)
        jobs.append(
            {
                "set_id": int(set_dir.name),
                "reference": chart,
                "reference_sha256": _sha256(chart),
                "audio": audio,
                "audio_sha256": _sha256(audio),
                "start_ms": start_ms,
                "end_ms": end_ms,
                "reference_objects": beatmap.object_count,
            }
        )
    return jobs[:limit] if limit is not None else jobs


def _parse_seeds(value: str) -> list[int]:
    try:
        seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise ValueError("--seeds must be a comma-separated list of integers") from exc
    if not seeds:
        raise ValueError("--seeds must contain at least one integer")
    if len(seeds) != len(set(seeds)):
        raise ValueError("--seeds must not contain duplicates")
    return seeds


def _parse_difficulties(value: str) -> list[float]:
    try:
        difficulties = [float(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise ValueError("--difficulties must be a comma-separated list of numbers") from exc
    if not difficulties:
        raise ValueError("--difficulties must contain at least one value")
    if any(not math.isfinite(value) or value <= 0 for value in difficulties):
        raise ValueError("--difficulties values must be finite and greater than zero")
    return difficulties


def _seed_difficulty_pairs(seeds_value: str, difficulties_value: str) -> list[tuple[int, float]]:
    seeds = _parse_seeds(seeds_value)
    difficulties = _parse_difficulties(difficulties_value)
    if len(seeds) != len(difficulties):
        raise ValueError(
            "--difficulties must contain exactly one value for every --seeds value "
            f"({len(difficulties)} difficulties for {len(seeds)} seeds)"
        )
    return list(zip(seeds, difficulties, strict=True))


def _manifest_seed_difficulties(records: list[dict[str, object]]) -> list[dict[str, object]]:
    """Infer the ordered seed/difficulty contract from successful records."""

    ordered: dict[int, float] = {}
    for record in records:
        if record.get("difficulty") is None:
            continue
        seed = int(record["seed"])
        difficulty = float(record["difficulty"])
        previous = ordered.get(seed)
        if previous is not None and not math.isclose(previous, difficulty, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(
                f"Manifest assigns seed {seed} to inconsistent difficulties: "
                f"{previous} and {difficulty}"
            )
        ordered.setdefault(seed, difficulty)
    return [{"seed": seed, "difficulty": difficulty} for seed, difficulty in ordered.items()]


def _validate_cached_record(
    record: dict[str, object],
    sample_path: Path,
    *,
    job: dict[str, object],
    config: str,
    source_revision: str,
    model_path: str,
    model_revision: str | None,
    lora_path: str | None = None,
    lora_revision: str | None = None,
    lora_weight_sha256: str | None = None,
    seed: int,
    difficulty: float,
    hitsounded: bool,
) -> dict[str, object]:
    """Fail closed unless a cached sample matches the complete generation contract."""

    reference_path = Path(str(job["reference"]))
    audio_path = Path(str(job["audio"]))
    if not sample_path.is_file() or not reference_path.is_file() or not audio_path.is_file():
        raise ValueError("cached output, reference, or audio file is missing")

    actual_reference_sha = _sha256(reference_path)
    actual_audio_sha = _sha256(audio_path)
    if actual_reference_sha != str(job["reference_sha256"]):
        raise ValueError("reference file changed after the generation job was loaded")
    if actual_audio_sha != str(job["audio_sha256"]):
        raise ValueError("audio file changed after the generation job was loaded")

    expected: dict[str, object] = {
        "config": config,
        "source_revision": source_revision,
        "model_path": model_path,
        "model_revision": model_revision,
        "lora_path": lora_path,
        "lora_revision": lora_revision,
        "lora_weight_sha256": lora_weight_sha256,
        "set_id": int(job["set_id"]),
        "seed": seed,
        "difficulty": difficulty,
        "hitsounded": hitsounded,
        "reference": str(reference_path),
        "reference_sha256": actual_reference_sha,
        "audio": str(audio_path),
        "audio_sha256": actual_audio_sha,
        "range_ms": [int(job["start_ms"]), int(job["end_ms"])],
        "output": str(sample_path),
        "output_sha256": _sha256(sample_path),
    }
    mismatches: list[str] = []
    if record.get("status") not in {"generated", "cached"}:
        mismatches.append(f"status={record.get('status')!r} is not generated/cached")
    for field, expected_value in expected.items():
        actual_value = record.get(field)
        if field == "difficulty" and actual_value is not None:
            try:
                matches = math.isclose(
                    float(actual_value), float(expected_value), rel_tol=0.0, abs_tol=1e-12
                )
            except (TypeError, ValueError):
                matches = False
        else:
            matches = actual_value == expected_value
        if not matches:
            mismatches.append(f"{field}={actual_value!r}, expected {expected_value!r}")

    try:
        parsed = parse_beatmap(sample_path)
    except Exception as exc:
        mismatches.append(f"output is not parseable: {type(exc).__name__}: {exc}")
        parsed = None
    if parsed is not None:
        if parsed.object_count <= 0:
            mismatches.append("output contains no hit objects")
        if record.get("objects") != parsed.object_count:
            mismatches.append(
                f"objects={record.get('objects')!r}, parsed object count is {parsed.object_count}"
            )
    if mismatches:
        raise ValueError("; ".join(mismatches))

    validated = dict(record)
    validated["status"] = "cached"
    return validated


def _assert_unique_record_keys(records: list[dict[str, object]], label: str) -> None:
    seen: set[tuple[int, int]] = set()
    duplicates: list[tuple[int, int]] = []
    for record in records:
        key = (int(record["set_id"]), int(record["seed"]))
        if key in seen:
            duplicates.append(key)
        seen.add(key)
    if duplicates:
        raise ValueError(f"{label} has duplicate (set_id, seed) records: {sorted(set(duplicates))}")


def _merge_manifest(
    existing: dict[str, object] | None,
    current: dict[str, object],
    *,
    run_seeds: list[int],
    run_difficulties: list[float],
) -> dict[str, object]:
    """Merge a non-overlapping seed extension into a compatible generation manifest.

    A rerun may replace the same ``(set_id, seed)`` record (for example an error
    repaired on resume), while a new seed is appended.  Compatibility checks
    prevent an accidentally reused path from mixing model or source revisions.
    """

    current_records = list(current.get("records", []))
    _assert_unique_record_keys(current_records, "new manifest")
    if existing is None:
        merged = dict(current)
        previous_runs: list[dict[str, object]] = []
        existing_records: list[dict[str, object]] = []
    else:
        compatibility_fields = (
            "generator_repository",
            "generator_commit",
            "source_revision",
            "config",
            "corpus_variant",
            "model_path",
            "model_revision",
            "lora_path",
            "lora_revision",
            "lora_weight_sha256",
            "preregistration_manifest",
            "preregistration_manifest_sha256",
            "split",
            "duration_ms",
            "precision",
        )
        mismatches = [
            field
            for field in compatibility_fields
            if field in existing and existing.get(field) != current.get(field)
        ]
        if mismatches:
            details = ", ".join(
                f"{field}={existing.get(field)!r} (existing) != {current.get(field)!r} (new)"
                for field in mismatches
            )
            raise ValueError(f"Refusing to merge incompatible generation manifests: {details}")
        merged = dict(existing)
        merged.update({key: value for key, value in current.items() if key != "records"})
        existing_records = list(existing.get("records", []))
        _assert_unique_record_keys(existing_records, "existing manifest")
        previous_runs = list(existing.get("generation_runs", []))
        if not previous_runs and existing_records:
            inferred = _manifest_seed_difficulties(existing_records)
            previous_runs.append(
                {
                    "seeds": [int(item["seed"]) for item in inferred],
                    "difficulties": [float(item["difficulty"]) for item in inferred],
                    "elapsed_seconds": existing.get("elapsed_seconds"),
                    "inferred_from_legacy_manifest": True,
                }
            )

    by_key: dict[tuple[int, int], dict[str, object]] = {}
    order: list[tuple[int, int]] = []
    for record in [*existing_records, *current_records]:
        key = (int(record["set_id"]), int(record["seed"]))
        if key not in by_key:
            order.append(key)
        by_key[key] = record
    records = [by_key[key] for key in order]
    seed_difficulties = _manifest_seed_difficulties(records)

    merged["schema_version"] = 2
    merged["records"] = records
    merged["seed_difficulties"] = seed_difficulties
    merged["seeds"] = [int(item["seed"]) for item in seed_difficulties]
    merged["difficulties"] = [float(item["difficulty"]) for item in seed_difficulties]
    elapsed = float(current.get("elapsed_seconds", 0.0))
    if existing is not None:
        elapsed += float(existing.get("elapsed_seconds", 0.0))
    merged["elapsed_seconds"] = round(elapsed, 3)
    merged["generation_runs"] = [
        *previous_runs,
        {
            "seeds": run_seeds,
            "difficulties": run_difficulties,
            "elapsed_seconds": current.get("elapsed_seconds"),
        },
    ]
    return merged


def _cached_hf_revision(model_path: str) -> str | None:
    """Return the resolved main snapshot without requiring another network call."""
    if "/" not in model_path or Path(model_path).exists():
        return None
    cache_root = Path(
        os.environ.get("HF_HUB_CACHE", "")
        or Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    )
    repository = "models--" + model_path.replace("/", "--")
    ref = cache_root / repository / "refs" / "main"
    if not ref.is_file():
        return None
    revision = ref.read_text(encoding="utf-8").strip()
    return revision or None


def _validate_lora_preregistration(
    path: Path,
    *,
    lora_path: str,
    lora_revision: str,
    lora_weight_sha256: str,
    model_path: str,
    source_revision: str,
    config: str,
    duration_ms: int,
    precision: str,
    jobs: list[dict[str, object]],
    seed_difficulty_pairs: list[tuple[int, float]],
) -> tuple[str, str, str]:
    """Verify a LoRA run against a pre-score, immutable evaluation declaration."""

    if not path.is_file():
        raise ValueError(f"LoRA preregistration manifest does not exist: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid LoRA preregistration JSON: {path}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("LoRA preregistration must be a schema-version 1 JSON object")
    if payload.get("created_before_any_lora_output_generation_or_detector_score_review") is not True:
        raise ValueError("LoRA preregistration lacks the pre-score declaration")
    if payload.get("source_role") != "heldout_generated_test":
        raise ValueError("LoRA preregistration is not bound to heldout_generated_test")

    declared_generator = payload.get("generator")
    if not isinstance(declared_generator, dict):
        raise ValueError("LoRA preregistration has no generator contract")
    expected_generator = {
        "source_revision": source_revision,
        "duration_ms": duration_ms,
        "precision": precision,
    }
    for field, expected in expected_generator.items():
        if declared_generator.get(field) != expected:
            raise ValueError(
                f"LoRA preregistration generator {field}={declared_generator.get(field)!r}, "
                f"expected {expected!r}"
            )

    adapters = payload.get("adapters")
    if not isinstance(adapters, list) or not adapters or not all(
        isinstance(item, dict) for item in adapters
    ):
        raise ValueError("LoRA preregistration has no adapter table")
    adapter_names = [str(item.get("name") or "").strip() for item in adapters]
    adapter_repositories = [str(item.get("repository") or "").strip() for item in adapters]
    if (
        any(not value for value in adapter_names + adapter_repositories)
        or len(adapter_names) != len(set(adapter_names))
        or len(adapter_repositories) != len(set(adapter_repositories))
    ):
        raise ValueError("LoRA preregistration adapter names/repositories are empty or duplicated")
    expected_per_adapter = payload.get("expected_outputs_per_adapter")
    expected_total = payload.get("expected_outputs_total")
    if (
        isinstance(expected_per_adapter, bool)
        or not isinstance(expected_per_adapter, int)
        or expected_per_adapter <= 0
        or expected_total != expected_per_adapter * len(adapters)
    ):
        raise ValueError("LoRA preregistration total output contract is inconsistent")

    matching_adapters = [
        item
        for item in adapters
        if isinstance(item, dict) and item.get("repository") == lora_path
    ]
    if len(matching_adapters) != 1:
        raise ValueError("LoRA repository is not uniquely declared in the preregistration")
    adapter = matching_adapters[0]
    if adapter.get("config") != config:
        raise ValueError("LoRA adapter config disagrees with the preregistration")
    if adapter.get("base_model_repository") != model_path:
        raise ValueError("LoRA adapter base-model repository does not match the config")
    base_revision = str(adapter.get("base_model_revision") or "").casefold()
    if not re.fullmatch(r"[0-9a-f]{40,64}", base_revision):
        raise ValueError("LoRA adapter has no exact base-model revision")
    base_models = payload.get("base_models")
    declared_base = base_models.get(config) if isinstance(base_models, dict) else None
    if not isinstance(declared_base, dict) or declared_base != {
        "repository": model_path,
        "revision": base_revision,
    }:
        raise ValueError("LoRA base-model table disagrees with the adapter declaration")
    if str(adapter.get("revision") or "").casefold() != lora_revision:
        raise ValueError("LoRA revision disagrees with the preregistration")
    if str(adapter.get("adapter_weight_sha256") or "").casefold() != lora_weight_sha256:
        raise ValueError("LoRA weight SHA-256 disagrees with the preregistration")
    adapter_name = str(adapter.get("name") or "").strip()
    if not adapter_name:
        raise ValueError("LoRA preregistration adapter has no name")

    declared_set_ids = payload.get("set_ids")
    observed_set_ids = [int(job["set_id"]) for job in jobs]
    if declared_set_ids != observed_set_ids:
        raise ValueError(
            "LoRA source set IDs disagree with the preregistration: "
            f"observed {observed_set_ids!r}"
        )
    declared_pairs = payload.get("seed_difficulties")
    if not isinstance(declared_pairs, list) or len(declared_pairs) != len(seed_difficulty_pairs):
        raise ValueError("LoRA seed/difficulty count disagrees with the preregistration")
    for index, ((seed, difficulty), declared) in enumerate(
        zip(seed_difficulty_pairs, declared_pairs, strict=True)
    ):
        expected = {
            "seed": seed,
            "difficulty": difficulty,
            "hitsounded": bool(index % 2),
        }
        if declared != expected:
            raise ValueError(
                f"LoRA seed/difficulty row {index} disagrees with preregistration: "
                f"{declared!r} != {expected!r}"
            )
    expected_outputs = expected_per_adapter
    if expected_outputs != len(jobs) * len(seed_difficulty_pairs):
        raise ValueError("LoRA expected output count disagrees with this run")

    source_split = payload.get("source_split_manifest")
    source_split_sha = str(payload.get("source_split_manifest_sha256") or "").casefold()
    if not isinstance(source_split, str) or not re.fullmatch(r"[0-9a-f]{64}", source_split_sha):
        raise ValueError("LoRA preregistration has no valid source-split binding")
    source_split_path = (ROOT / source_split).resolve()
    if not source_split_path.is_file() or _sha256(source_split_path) != source_split_sha:
        raise ValueError("LoRA preregistration source-split binding is stale or missing")

    return adapter_name, base_revision, _sha256(path)


def _install_legacy_rope_compat() -> None:
    """Bridge historical Transformers 4.53 APIs on a 4.57 runtime.

    Historical Mapperatorinator worktrees pass the pre-4.54 keyword form to
    ``ROPE_INIT_FUNCTIONS``.  The current environment intentionally follows
    the current repository's Transformers 4.57 pin, whose functions accept a
    config object only.  Replacing the dictionary entries before importing the
    historical model keeps the compatibility shim local to this process.
    """
    from types import SimpleNamespace

    from transformers.cache_utils import Cache, EncoderDecoderCache
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    # Mapperatorinator's 4.53-era cache explicitly disables compilation by
    # assigning this attribute.  It became a getter-only property in 4.57.
    compileable = inspect.getattr_static(EncoderDecoderCache, "is_compileable")
    if isinstance(compileable, property) and compileable.fset is None:
        def get_is_compileable(cache):
            override = getattr(cache, "_legacy_is_compileable", None)
            if override is not None:
                return override
            return (
                cache.self_attention_cache.is_compileable
                and cache.cross_attention_cache.is_compileable
            )

        def set_is_compileable(cache, value):
            cache._legacy_is_compileable = bool(value)

        EncoderDecoderCache.is_compileable = property(
            get_is_compileable, set_is_compileable
        )

    # The legacy attention implementations index these lists directly.  New
    # cache classes retain the tensors on per-layer objects instead.
    if not hasattr(Cache, "key_cache"):
        Cache.key_cache = property(lambda cache: [layer.keys for layer in cache.layers])
    if not hasattr(Cache, "value_cache"):
        Cache.value_cache = property(lambda cache: [layer.values for layer in cache.layers])

    for rope_name in ("default", "linear", "dynamic"):
        rope_fn = ROPE_INIT_FUNCTIONS.get(rope_name)
        if rope_fn is None or any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in inspect.signature(rope_fn).parameters.values()
        ):
            continue

        def legacy_rope_fn(
            config=None,
            device=None,
            seq_len=None,
            _rope_fn=rope_fn,
            _rope_name=rope_name,
            **legacy_kwargs,
        ):
            if config is None:
                dim = int(legacy_kwargs["dim"])
                factor = float(legacy_kwargs.get("factor", 1.0))
                config = SimpleNamespace(
                    rope_theta=float(legacy_kwargs.get("base", 10_000.0)),
                    head_dim=dim,
                    hidden_size=dim,
                    num_attention_heads=1,
                    max_position_embeddings=int(
                        legacy_kwargs.get("max_position_embeddings", 2048)
                    ),
                    rope_scaling={"rope_type": _rope_name, "factor": factor},
                )
            return _rope_fn(config=config, device=device, seq_len=seq_len)

        ROPE_INIT_FUNCTIONS[rope_name] = legacy_rope_fn


def _install_pre_halfstep_model_path_compat(
    source_revision: str,
    source_commit: str,
    *,
    model_utils=None,
) -> bool:
    """Normalize registered loaders' local subfolder sentinel.

    Commit 34825ca resolves an already-downloaded gamemode checkpoint to its
    concrete ``Path`` and returns ``None`` for the now-redundant subfolder.
    Transformers 4.57.3 nevertheless passes an explicitly supplied ``None``
    to ``os.path.join``.  An empty string preserves the resolved path while
    remaining a valid path component.  Keep this process-local so the pinned
    generator checkout remains byte-for-byte clean and auditable.
    """
    compatible_commits = {
        "pre-halfstep": PRE_HALFSTEP_MODEL_PATH_COMPAT_COMMIT,
        "current": CURRENT_MODEL_PATH_COMPAT_COMMIT,
    }
    if source_revision not in compatible_commits:
        return False
    expected_commit = compatible_commits[source_revision]
    if source_commit.casefold() != expected_commit:
        raise RuntimeError(
            f"The {source_revision} model-path compatibility shim is registered only for "
            f"{expected_commit}; observed {source_commit}"
        )

    if model_utils is None:
        from osuT5.osuT5.utils import model_utils

    original = model_utils.resolve_model_checkpoint_path
    if getattr(original, "_osu_ai_empty_subfolder_compat", False):
        return False

    @functools.wraps(original)
    def compatible_resolver(*args, **kwargs):
        resolved_path, subfolder = original(*args, **kwargs)
        if subfolder is None and not isinstance(resolved_path, Path):
            raise RuntimeError(
                "Unexpected pre-halfstep checkpoint resolution: a None subfolder is valid "
                "only after resolving a concrete local Path"
            )
        if subfolder is None:
            subfolder = ""
        return resolved_path, subfolder

    compatible_resolver._osu_ai_empty_subfolder_compat = True
    model_utils.resolve_model_checkpoint_path = compatible_resolver
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a grouped, same-song Mapperatorinator corpus.")
    parser.add_argument("--config", choices=("v28", "v29", "v30", "v31", "v32-mini", "v32"), required=True)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--source-revision", choices=tuple(VENDORS), default="current")
    parser.add_argument("--seeds", default="101,202")
    parser.add_argument(
        "--difficulties",
        required=True,
        help="Comma-separated requested star difficulties; exactly one value per seed.",
    )
    parser.add_argument("--duration-ms", type=int, default=45_000)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--precision", choices=("fp32", "bf16", "amp"), default="bf16")
    parser.add_argument(
        "--expected-model-revision",
        help="Optional exact 40-64 hex base-model revision; generation aborts before any output if it differs.",
    )
    parser.add_argument(
        "--lora-path",
        help="Exact local adapter snapshot or Hugging Face repository ID (current V32 only).",
    )
    parser.add_argument(
        "--lora-revision",
        help="Immutable 40-64 hex LoRA repository revision; required with --lora-path.",
    )
    parser.add_argument(
        "--lora-weight-sha256",
        help="Expected SHA-256 of adapter_model.safetensors; required with --lora-path.",
    )
    parser.add_argument(
        "--preregistration-manifest",
        type=Path,
        help="Pre-score cohort declaration; mandatory for LoRA robustness generation.",
    )
    parser.add_argument(
        "--source-root", type=Path,
        help="Override data/paired/<split>/source (used by preregistered v3 corpora).",
    )
    parser.add_argument(
        "--output-root", type=Path,
        help="Override the generated corpus directory.",
    )
    parser.add_argument(
        "--manifest", type=Path,
        help="Override the generation manifest path.",
    )
    args_cli = parser.parse_args()
    lora_values = (args_cli.lora_path, args_cli.lora_revision, args_cli.lora_weight_sha256)
    if any(value is not None for value in lora_values) and not all(lora_values):
        parser.error(
            "--lora-path, --lora-revision and --lora-weight-sha256 must be supplied together"
        )
    if args_cli.lora_path and args_cli.source_revision != "current":
        parser.error("LoRA generation is supported only with --source-revision current")
    if args_cli.lora_path and args_cli.config not in {"v30", "v32"}:
        parser.error("The preregistered official adapters require --config v30 or v32")
    if args_cli.lora_path and args_cli.preregistration_manifest is None:
        parser.error("LoRA generation requires --preregistration-manifest")
    if not args_cli.lora_path and args_cli.preregistration_manifest is not None:
        parser.error("--preregistration-manifest is currently reserved for LoRA robustness runs")
    if args_cli.lora_revision:
        args_cli.lora_revision = args_cli.lora_revision.casefold()
        if not re.fullmatch(r"[0-9a-f]{40,64}", args_cli.lora_revision):
            parser.error("--lora-revision must be an exact 40-64 character hexadecimal revision")
    if args_cli.lora_weight_sha256:
        args_cli.lora_weight_sha256 = args_cli.lora_weight_sha256.casefold()
        if not re.fullmatch(r"[0-9a-f]{64}", args_cli.lora_weight_sha256):
            parser.error("--lora-weight-sha256 must be a 64-character hexadecimal digest")
    if args_cli.expected_model_revision:
        args_cli.expected_model_revision = args_cli.expected_model_revision.casefold()
        if not re.fullmatch(r"[0-9a-f]{40,64}", args_cli.expected_model_revision):
            parser.error("--expected-model-revision must be an exact hexadecimal revision")
    # Historical inference modules expect to run from their repository
    # worktree.  Resolve caller-provided paths before changing directories so
    # relative CLI paths remain relative to the directory where this script
    # was invoked, not to vendor/history/<revision>.
    if args_cli.source_root is not None:
        args_cli.source_root = args_cli.source_root.resolve()
    if args_cli.output_root is not None:
        args_cli.output_root = args_cli.output_root.resolve()
    if args_cli.manifest is not None:
        args_cli.manifest = args_cli.manifest.resolve()
    if args_cli.preregistration_manifest is not None:
        args_cli.preregistration_manifest = args_cli.preregistration_manifest.resolve()
    requested_lora_path = args_cli.lora_path
    local_lora_path = None
    if requested_lora_path:
        candidate = Path(requested_lora_path)
        if candidate.is_dir():
            local_lora_path = candidate.resolve()
    vendor = VENDORS[args_cli.source_revision]
    if not vendor.is_dir():
        raise SystemExit(f"Generator source worktree not found: {vendor}")
    source_commit = subprocess.check_output(
        ["git", "-C", str(vendor), "rev-parse", "HEAD"], text=True
    ).strip()
    sys.path.insert(0, str(vendor))

    # Imports are delayed so that --help and corpus inspection remain usable in
    # the lightweight web Conda environment.
    import torch
    from accelerate.utils import set_seed
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    if args_cli.source_revision != "current":
        _install_legacy_rope_compat()

    os.chdir(vendor)
    import inference as inference_module  # noqa: PLC0415

    _install_pre_halfstep_model_path_compat(
        args_cli.source_revision,
        source_commit,
    )

    # The public repository changed its inference API in 2026. Supporting both
    # APIs lets the corpus pin the postprocessor to the date of an incident,
    # rather than generating every example with today's serializer.
    modern_api = hasattr(inference_module, "compile_args")
    generate = inference_module.generate
    get_config = inference_module.get_config

    source = (args_cli.source_root or (ROOT / "data" / "paired" / args_cli.split / "source")).resolve()
    corpus_variant = (
        args_cli.config
        if args_cli.source_revision == "current"
        else f"{args_cli.config}-{args_cli.source_revision}"
    )
    if requested_lora_path:
        lora_slug = re.sub(
            r"[^a-z0-9]+",
            "-",
            requested_lora_path.rsplit("/", 1)[-1].casefold(),
        ).strip("-")
        corpus_variant = f"{corpus_variant}-lora-{lora_slug}-{args_cli.lora_revision[:12]}"
    output_root = (args_cli.output_root or (
        ROOT / "data" / "paired" / args_cli.split / "generated" / corpus_variant
    )).resolve()
    manifest_path = (args_cli.manifest or (
        ROOT / "data" / "manifests" / f"paired_{args_cli.split}_{corpus_variant}_generation.json"
    )).resolve()
    jobs = _load_jobs(source, args_cli.duration_ms, args_cli.limit)
    try:
        seed_difficulty_pairs = _seed_difficulty_pairs(args_cli.seeds, args_cli.difficulties)
    except ValueError as exc:
        parser.error(str(exc))
    seeds = [seed for seed, _ in seed_difficulty_pairs]
    difficulties = [difficulty for _, difficulty in seed_difficulty_pairs]
    if not jobs:
        raise SystemExit(f"No usable source sets found in {source}")

    with initialize_config_dir(version_base="1.1", config_dir=str(vendor / "configs" / "inference")):
        base_cfg = compose(config_name=args_cli.config)
    base_args = OmegaConf.to_object(base_cfg) if modern_api else base_cfg
    logical_model_path = str(base_args.model_path)
    model_snapshot_path = None
    if args_cli.expected_model_revision is not None:
        configured_model_path = Path(logical_model_path)
        if configured_model_path.is_dir():
            model_snapshot_path = configured_model_path.resolve()
        elif "/" in logical_model_path:
            from huggingface_hub import snapshot_download

            model_snapshot_path = Path(
                snapshot_download(
                    repo_id=logical_model_path,
                    revision=args_cli.expected_model_revision,
                )
            ).resolve()
        else:
            raise SystemExit(
                "--expected-model-revision requires a Hugging Face repository ID or local directory"
            )
        base_args.model_path = str(model_snapshot_path)

    lora_adapter_name = None
    preregistration_sha256 = None
    preregistered_base_revision = None
    lora_snapshot_path = None
    if requested_lora_path:
        try:
            (
                lora_adapter_name,
                preregistered_base_revision,
                preregistration_sha256,
            ) = _validate_lora_preregistration(
                args_cli.preregistration_manifest,
                lora_path=requested_lora_path,
                lora_revision=args_cli.lora_revision,
                lora_weight_sha256=args_cli.lora_weight_sha256,
                model_path=logical_model_path,
                source_revision=args_cli.source_revision,
                config=args_cli.config,
                duration_ms=args_cli.duration_ms,
                precision=args_cli.precision,
                jobs=jobs,
                seed_difficulty_pairs=seed_difficulty_pairs,
            )
        except ValueError as exc:
            raise SystemExit(f"LoRA preregistration validation failed: {exc}") from exc
        if args_cli.expected_model_revision not in {None, preregistered_base_revision}:
            raise SystemExit(
                "--expected-model-revision disagrees with the LoRA preregistration base revision"
            )
        args_cli.expected_model_revision = preregistered_base_revision
        if model_snapshot_path is None:
            from huggingface_hub import snapshot_download

            model_snapshot_path = Path(
                snapshot_download(
                    repo_id=logical_model_path,
                    revision=args_cli.expected_model_revision,
                )
            ).resolve()
            base_args.model_path = str(model_snapshot_path)
        if local_lora_path is not None:
            lora_snapshot_path = local_lora_path
        else:
            from huggingface_hub import snapshot_download

            lora_snapshot_path = Path(
                snapshot_download(
                    repo_id=requested_lora_path,
                    revision=args_cli.lora_revision,
                )
            ).resolve()
        adapter_weights = lora_snapshot_path / "adapter_model.safetensors"
        if not adapter_weights.is_file():
            raise SystemExit(f"LoRA snapshot has no adapter_model.safetensors: {lora_snapshot_path}")
        observed_lora_weight_sha256 = _sha256(adapter_weights)
        if observed_lora_weight_sha256 != args_cli.lora_weight_sha256:
            raise SystemExit(
                "LoRA adapter weight SHA-256 mismatch: "
                f"expected {args_cli.lora_weight_sha256}, observed {observed_lora_weight_sha256}"
            )
        base_args.lora_path = str(lora_snapshot_path)

    # Compile one representative job before loading the checkpoint. All jobs
    # share model/train settings, while metadata and time ranges are copied.
    first = jobs[0]
    load_args = copy.deepcopy(base_args)
    load_args.beatmap_path = str(first["reference"])
    load_args.audio_path = str(first["audio"])
    load_args.output_path = str(output_root / "_warmup")
    load_args.seed = seeds[0]
    load_args.start_time = int(first["start_ms"])
    load_args.end_time = int(first["end_ms"])
    load_args.gamemode = 0
    load_args.device = "cuda"
    load_args.precision = args_cli.precision
    load_args.generate_positions = False
    load_args.compile = False
    if modern_api:
        inference_module.compile_args(load_args, verbose=False)
        inference_module.setup_inference_environment(load_args.seed)
        model, tokenizer = inference_module.load_model_with_server(
            load_args.model_path,
            load_args.train,
            load_args.device,
            max_batch_size=load_args.max_batch_size,
            use_server=False,
            precision=load_args.precision,
            attn_implementation=load_args.attn_implementation,
            lora_path=load_args.lora_path,
            gamemode=load_args.gamemode,
            auto_select_gamemode_model=load_args.auto_select_gamemode_model,
        )
    else:
        inference_module.prepare_args(load_args)
        loader = getattr(inference_module, "load_model_with_server", None) or inference_module.load_model
        loader_signature = inspect.signature(loader)
        loader_kwargs = {
            "max_batch_size": load_args.max_batch_size,
            "use_server": False,
            "precision": load_args.precision,
        }
        if "lora_path" in loader_signature.parameters:
            loader_kwargs["lora_path"] = getattr(load_args, "lora_path", None)
        model, tokenizer = loader(
            load_args.model_path, load_args.train, load_args.device, **loader_kwargs
        )
    model_revision = (
        args_cli.expected_model_revision
        if model_snapshot_path is not None
        else _cached_hf_revision(logical_model_path)
    )
    if model_revision is None or not re.fullmatch(r"[0-9a-f]{40,64}", model_revision.casefold()):
        raise SystemExit(
            f"Could not resolve an immutable model revision for {logical_model_path!r}"
        )
    model_revision = model_revision.casefold()
    if (
        args_cli.expected_model_revision is not None
        and model_revision != args_cli.expected_model_revision
    ):
        raise SystemExit(
            "Base-model revision mismatch: "
            f"expected {args_cli.expected_model_revision}, observed {model_revision}"
        )
    timing_model = timing_tokenizer = None
    if modern_api and inference_module.should_load_separate_timing_model(load_args):
        timing_model, timing_tokenizer = inference_module.load_model_with_server(
            load_args.model_path,
            load_args.train,
            load_args.device,
            max_batch_size=load_args.max_batch_size,
            use_server=False,
            precision=load_args.precision,
            attn_implementation=load_args.attn_implementation,
            gamemode=load_args.gamemode,
            auto_select_gamemode_model=False,
        )

    records: list[dict[str, object]] = []
    started = time.time()
    total = len(jobs) * len(seeds)
    counter = 0
    for job in jobs:
        for seed_index, (seed, requested_difficulty) in enumerate(seed_difficulty_pairs):
            counter += 1
            sample_dir = output_root / str(job["set_id"]) / f"seed{seed}"
            sample_path = sample_dir / "beatmap.osu"
            record_path = sample_dir / "sample.json"
            if sample_path.is_file() and record_path.is_file():
                try:
                    cached_record = json.loads(record_path.read_text(encoding="utf-8"))
                    record = _validate_cached_record(
                        cached_record,
                        sample_path,
                        job=job,
                        config=args_cli.config,
                        source_revision=args_cli.source_revision,
                        model_path=logical_model_path,
                        model_revision=model_revision,
                        lora_path=requested_lora_path,
                        lora_revision=args_cli.lora_revision,
                        lora_weight_sha256=args_cli.lora_weight_sha256,
                        seed=seed,
                        difficulty=requested_difficulty,
                        hitsounded=bool(seed_index % 2),
                    )
                except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                    raise SystemExit(
                        f"Cached sample contract mismatch for set {job['set_id']} seed {seed}: {exc}"
                    ) from exc
                records.append(record)
                print(f"[{counter:03d}/{total:03d}] {job['set_id']} seed={seed}: cached", flush=True)
                continue

            sample_dir.mkdir(parents=True, exist_ok=True)
            inference_args = copy.deepcopy(base_args)
            inference_args.beatmap_path = str(job["reference"])
            inference_args.audio_path = str(job["audio"])
            inference_args.output_path = str(sample_dir)
            inference_args.seed = seed
            inference_args.start_time = int(job["start_ms"])
            inference_args.end_time = int(job["end_ms"])
            inference_args.gamemode = 0
            inference_args.device = "cuda"
            inference_args.precision = args_cli.precision
            inference_args.generate_positions = False
            inference_args.compile = False
            # Vary requested difficulty/hitsounds without coupling them to set ID.
            inference_args.difficulty = requested_difficulty
            inference_args.hitsounded = bool(seed_index % 2)
            if modern_api:
                inference_module.compile_args(inference_args, verbose=False)
            else:
                # Historical configs infer audio, metadata and conditioning
                # from the reference chart only after the tokenizer is loaded.
                inference_module.prepare_args(inference_args)
                inference_module.get_args_from_beatmap(inference_args, tokenizer)
            set_seed(seed)
            generation_config, beatmap_config = get_config(inference_args)

            sample_started = time.time()
            try:
                generate_kwargs = {
                    "generation_config": generation_config,
                    "beatmap_path": inference_args.beatmap_path,
                    "beatmap_config": beatmap_config,
                    "model": model,
                    "tokenizer": tokenizer,
                    "verbose": False,
                }
                if modern_api:
                    generate_kwargs.update(
                        timing_model=timing_model,
                        timing_tokenizer=timing_tokenizer,
                    )
                result_tuple = generate(inference_args, **generate_kwargs)
                generated_path = result_tuple[1]
                generated_path = Path(generated_path)
                if generated_path.resolve() != sample_path.resolve():
                    generated_path.replace(sample_path)
                parsed = parse_beatmap(sample_path)
                record = {
                    "status": "generated",
                    "config": args_cli.config,
                    "source_revision": args_cli.source_revision,
                    "model_path": logical_model_path,
                    "model_revision": model_revision,
                    "lora_adapter_name": lora_adapter_name,
                    "lora_path": requested_lora_path,
                    "lora_revision": args_cli.lora_revision,
                    "lora_weight_sha256": args_cli.lora_weight_sha256,
                    "set_id": job["set_id"],
                    "seed": seed,
                    "difficulty": inference_args.difficulty,
                    "hitsounded": inference_args.hitsounded,
                    "reference": str(job["reference"]),
                    "reference_sha256": job["reference_sha256"],
                    "audio": str(job["audio"]),
                    "audio_sha256": job["audio_sha256"],
                    "range_ms": [job["start_ms"], job["end_ms"]],
                    "output": str(sample_path),
                    "output_sha256": _sha256(sample_path),
                    "objects": parsed.object_count,
                    "elapsed_seconds": round(time.time() - sample_started, 3),
                }
                record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
                records.append(record)
                print(
                    f"[{counter:03d}/{total:03d}] {job['set_id']} seed={seed}: "
                    f"{parsed.object_count} objects in {record['elapsed_seconds']}s",
                    flush=True,
                )
            except Exception as exc:
                record = {
                    "status": "error",
                    "config": args_cli.config,
                    "source_revision": args_cli.source_revision,
                    "model_path": logical_model_path,
                    "model_revision": model_revision,
                    "lora_adapter_name": lora_adapter_name,
                    "lora_path": requested_lora_path,
                    "lora_revision": args_cli.lora_revision,
                    "lora_weight_sha256": args_cli.lora_weight_sha256,
                    "set_id": job["set_id"],
                    "seed": seed,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                records.append(record)
                print(f"[{counter:03d}/{total:03d}] {job['set_id']} seed={seed}: {record['error']}", flush=True)
            torch.cuda.empty_cache()

    current_manifest = {
        "schema_version": 2,
        "generator_repository": "https://github.com/OliBomby/Mapperatorinator",
        "generator_commit": source_commit,
        "source_revision": args_cli.source_revision,
        "config": args_cli.config,
        "corpus_variant": corpus_variant,
        "model_path": logical_model_path,
        "model_revision": model_revision,
        "model_snapshot_path": str(model_snapshot_path) if model_snapshot_path else None,
        "lora_adapter_name": lora_adapter_name,
        "lora_path": requested_lora_path,
        "lora_revision": args_cli.lora_revision,
        "lora_weight_sha256": args_cli.lora_weight_sha256,
        "lora_snapshot_path": str(lora_snapshot_path) if lora_snapshot_path else None,
        "preregistration_manifest": (
            str(args_cli.preregistration_manifest)
            if args_cli.preregistration_manifest is not None
            else None
        ),
        "preregistration_manifest_sha256": preregistration_sha256,
        "split": args_cli.split,
        "duration_ms": args_cli.duration_ms,
        "precision": args_cli.precision,
        "elapsed_seconds": round(time.time() - started, 3),
        "records": records,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    existing_manifest = None
    if manifest_path.is_file():
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    try:
        manifest = _merge_manifest(
            existing_manifest,
            current_manifest,
            run_seeds=seeds,
            run_difficulties=difficulties,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    temporary_manifest = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    temporary_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary_manifest.replace(manifest_path)
    errors = sum(record["status"] == "error" for record in manifest["records"])
    print(f"Manifest: {manifest_path} ({len(manifest['records']) - errors} ok, {errors} errors)")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
