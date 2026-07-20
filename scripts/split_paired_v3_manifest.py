from __future__ import annotations

"""Apply the preregistered source-song split to generation/stress manifests."""

import argparse
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from pathlib import PurePosixPath
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _inside_root(path: Path) -> Path:
    root = ROOT.resolve()
    resolved = path.expanduser().resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise SystemExit(f"Evaluation path escapes the project root: {path}") from exc
    return resolved


def _project_token(raw: Any, *, field: str) -> str:
    """Convert a local project file spelling into a canonical portable token."""

    if not isinstance(raw, (str, Path)) or not str(raw).strip():
        raise SystemExit(f"Missing path field {field}")
    value = str(raw).strip()
    if value.startswith("project://"):
        relative_text = value[len("project://") :]
    else:
        normalized = value.replace("\\", "/")
        root_text = ROOT.resolve().as_posix().rstrip("/")
        if re.match(r"^[A-Za-z]:/", normalized):
            prefix = root_text + "/"
            if not normalized.casefold().startswith(prefix.casefold()):
                raise SystemExit(f"Absolute path outside the project in {field}: {value}")
            relative_text = normalized[len(prefix) :]
        elif normalized.startswith("/"):
            candidate = _inside_root(Path(normalized))
            relative_text = candidate.relative_to(ROOT.resolve()).as_posix()
        else:
            relative_text = normalized
    relative = PurePosixPath(relative_text)
    if (
        relative.is_absolute()
        or not relative.parts
        or any(part in {"", ".", ".."} or ":" in part for part in relative.parts)
    ):
        raise SystemExit(f"Unsafe project path in {field}: {value}")
    candidate = _inside_root(ROOT.joinpath(*relative.parts))
    if not candidate.is_file():
        raise SystemExit(f"Referenced project file is missing in {field}: {candidate}")
    canonical = candidate.relative_to(ROOT.resolve()).as_posix()
    return f"project://{canonical}"


def _portable_record(record: Mapping[str, Any], *, split: str, index: int) -> dict[str, Any]:
    result = dict(record)
    result["source_split"] = split
    for field in ("audio", "output", "reference", "source"):
        if field in result and result[field] not in (None, ""):
            result[field] = _project_token(result[field], field=f"records[{index}].{field}")
    return result


def _read_object(path: Path, *, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Cannot read {label}: {path}") from exc
    if not isinstance(value, dict):
        raise SystemExit(f"{label} must be a JSON object: {path}")
    return value


def _bind_stress_parent(
    subset: dict[str, Any], *, parent_path: Path, split: str, label: str
) -> None:
    parent_path = _inside_root(parent_path)
    parent = _read_object(parent_path, label=label)
    parent_rows = parent.get("records")
    if not isinstance(parent_rows, list) or not parent_rows:
        raise SystemExit(f"{label} has no records")
    parent_index: dict[tuple[int, int], Mapping[str, Any]] = {}
    for row in parent_rows:
        if not isinstance(row, Mapping) or row.get("status") not in {"generated", "cached"}:
            continue
        key = (int(row["set_id"]), int(row["seed"]))
        if key in parent_index:
            raise SystemExit(f"Duplicate set/seed in {label}: {key}")
        parent_index[key] = row
    for index, row in enumerate(subset["records"]):
        key = (int(row["set_id"]), int(row["seed"]))
        parent_row = parent_index.get(key)
        if parent_row is None:
            raise SystemExit(f"Stress row lacks a split-specific parent: {key}")
        if str(row.get("source_sha256") or "").casefold() != str(
            parent_row.get("output_sha256") or ""
        ).casefold():
            raise SystemExit(f"Stress source hash differs from {label}: records[{index}]")
        if str(parent_row.get("source_split") or parent.get("split") or "").casefold() != split:
            raise SystemExit(f"Stress parent is not bound to split {split}: {key}")
    subset["parent_generation_manifest"] = _project_token(
        parent_path, field="parent_generation_manifest"
    )
    subset["parent_generation_manifest_sha256"] = _sha256(parent_path)


def _write_once(path: Path, value: Mapping[str, Any]) -> None:
    payload = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() == payload:
            return
        raise SystemExit(f"Refusing to replace a different derived split manifest: {path}")
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Split a paired-v3 manifest by preregistered BeatmapSetID.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=ROOT / "data" / "manifests" / "paired_v3_preregistered_split.json",
    )
    parser.add_argument("--development-output", type=Path, required=True)
    parser.add_argument("--heldout-output", type=Path, required=True)
    parser.add_argument(
        "--portable",
        action="store_true",
        help="Rewrite chart/audio paths as canonical project:// tokens for cross-host evaluation.",
    )
    parser.add_argument(
        "--development-parent-generation-manifest",
        type=Path,
        help="Split-specific portable parent when INPUT is a stress manifest.",
    )
    parser.add_argument(
        "--heldout-parent-generation-manifest",
        type=Path,
        help="Split-specific portable parent when INPUT is a stress manifest.",
    )
    args = parser.parse_args()

    split = _read_object(args.split_manifest, label="preregistered split manifest")
    source_path = ROOT / split["source_manifest"]
    if _sha256(source_path) != split["source_manifest_sha256"]:
        raise SystemExit("Preregistered source-set manifest hash changed")
    development = set(map(int, split["development_set_ids"]))
    heldout = set(map(int, split["heldout_generated_test_set_ids"]))
    if development & heldout or len(development) != 30 or len(heldout) != 10:
        raise SystemExit("Invalid preregistered split")
    for set_id in development | heldout:
        expected = hashlib.sha256(f"{split['salt']}:{set_id}".encode()).hexdigest()
        lower = sorted(
            (hashlib.sha256(f"{split['salt']}:{candidate}".encode()).hexdigest(), candidate)
            for candidate in development | heldout
        )[:10]
        expected_heldout = {candidate for _, candidate in lower}
        if (set_id in heldout) != (set_id in expected_heldout) or len(expected) != 64:
            raise SystemExit("Preregistered assignment does not reproduce from its stated rule")

    manifest = _read_object(args.input, label="input manifest")
    records = manifest.get("records", [])
    if not isinstance(records, list) or not records or any(
        not isinstance(record, Mapping) for record in records
    ):
        raise SystemExit("Input manifest has no complete records list")
    unknown = sorted({int(record["set_id"]) for record in records} - development - heldout)
    if unknown:
        raise SystemExit(f"Input contains sets outside preregistration: {unknown}")

    is_stress = bool(manifest.get("parent_generation_manifest")) or any(
        record.get("variant") for record in records
    )
    parent_paths = {
        "development": args.development_parent_generation_manifest,
        "generated_holdout": args.heldout_parent_generation_manifest,
    }
    if is_stress and args.portable and any(path is None for path in parent_paths.values()):
        raise SystemExit(
            "Portable stress splitting requires both split-specific parent generation manifests"
        )

    for name, allowed, output in (
        ("development", development, args.development_output),
        ("generated_holdout", heldout, args.heldout_output),
    ):
        subset = dict(manifest)
        subset["parent_manifest"] = (
            _project_token(args.input, field="parent_manifest")
            if args.portable
            else str(args.input)
        )
        subset["parent_manifest_sha256"] = _sha256(args.input)
        subset["preregistered_split_manifest"] = (
            _project_token(args.split_manifest, field="preregistered_split_manifest")
            if args.portable
            else str(args.split_manifest)
        )
        subset["preregistered_split_manifest_sha256"] = _sha256(args.split_manifest)
        subset["split"] = name
        selected = [record for record in records if int(record["set_id"]) in allowed]
        subset["records"] = [
            _portable_record(record, split=name, index=index)
            if args.portable
            else {**record, "source_split": name}
            for index, record in enumerate(selected)
        ]
        if args.portable and isinstance(subset.get("model_snapshot_path"), str):
            snapshot = str(subset["model_snapshot_path"])
            if re.match(r"^[A-Za-z]:[\\/]", snapshot):
                model_path = str(subset.get("model_path") or "").strip()
                revision = str(subset.get("model_revision") or "").strip()
                if not model_path or not revision:
                    raise SystemExit("Cannot replace an absolute model snapshot without model identity")
                subset["model_snapshot_path"] = f"hf://{model_path}@{revision}"
        if is_stress and parent_paths[name] is not None:
            _bind_stress_parent(
                subset,
                parent_path=parent_paths[name],
                split=name,
                label=f"{name} parent generation manifest",
            )
        _write_once(output, subset)
        print(f"{name}: {len(subset['records'])} records -> {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
