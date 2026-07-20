from __future__ import annotations

"""Create immutable, cross-host copies of public external-evaluation manifests."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[1]
PORTABLE_PATH_KEYS = frozenset(
    {
        "audio",
        "audio_path",
        "base_manifest",
        "chart_path",
        "local_path",
        "manifest",
        "manifest_path",
        "output",
        "parent_generation_manifest",
        "parent_manifest",
        "path",
        "reference",
        "source",
        "source_path",
    }
)
PORTABLE_PATH_LIST_KEYS = frozenset({"all_paths"})


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve_project_file(raw: str, *, field: str) -> Path:
    value = raw.strip()
    if value.startswith("project://"):
        value = value[len("project://") :]
    value = value.replace("\\", "/")
    if not value or value.startswith("/") or ":" in value.split("/", 1)[0]:
        raise SystemExit(f"Unsafe or non-project path in {field}: {raw!r}")
    parts = value.split("/")
    if any(part in {"", ".", ".."} or ":" in part for part in parts):
        raise SystemExit(f"Unsafe project path in {field}: {raw!r}")
    candidate = ROOT.joinpath(*parts).resolve()
    try:
        relative = candidate.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise SystemExit(f"Path escapes the project in {field}: {raw!r}") from exc
    if not candidate.is_file():
        raise SystemExit(f"Referenced public-evaluation file is missing: {candidate}")
    return relative


def _portable(value: Any, *, field: str = "root") -> Any:
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for raw_key, child in value.items():
            key = str(raw_key)
            child_field = f"{field}.{key}"
            if key in PORTABLE_PATH_KEYS and isinstance(child, str):
                relative = _resolve_project_file(child, field=child_field)
                result[key] = f"project://{relative.as_posix()}"
            elif key in PORTABLE_PATH_LIST_KEYS and isinstance(child, list):
                portable_children = []
                for index, raw_path in enumerate(child):
                    if not isinstance(raw_path, str):
                        raise SystemExit(f"Non-string project path in {child_field}[{index}]")
                    relative = _resolve_project_file(
                        raw_path, field=f"{child_field}[{index}]"
                    )
                    portable_children.append(f"project://{relative.as_posix()}")
                result[key] = portable_children
            else:
                result[key] = _portable(child, field=child_field)
        return result
    if isinstance(value, list):
        return [_portable(child, field=f"{field}[{index}]") for index, child in enumerate(value)]
    return value


def _read_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Cannot read input manifest: {path}") from exc
    if not isinstance(value, dict):
        raise SystemExit(f"Input manifest must be a JSON object: {path}")
    return value


def _write_once(path: Path, value: Mapping[str, Any]) -> None:
    payload = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() == payload:
            return
        raise SystemExit(f"Refusing to replace a different portable manifest: {path}")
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--parent-generation-manifest",
        type=Path,
        help=(
            "For a stress derivative, retarget the exact parent binding to an already-created "
            "portable generation manifest and update its SHA-256 atomically."
        ),
    )
    args = parser.parse_args()

    source = args.input.resolve()
    try:
        relative = source.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise SystemExit("Input manifest must be inside the project") from exc
    value = _portable(_read_object(source))
    if args.parent_generation_manifest is not None:
        parent = args.parent_generation_manifest.resolve()
        try:
            parent_relative = parent.relative_to(ROOT.resolve())
        except ValueError as exc:
            raise SystemExit("Portable stress parent must be inside the project") from exc
        if not parent.is_file():
            raise SystemExit(f"Portable stress parent is missing: {parent}")
        if "parent_generation_manifest" not in value:
            raise SystemExit("--parent-generation-manifest requires a stress manifest")
        value["parent_generation_manifest"] = f"project://{parent_relative.as_posix()}"
        value["parent_generation_manifest_sha256"] = _sha256(parent)
    value["portable_evaluation_derivative"] = {
        "schema_version": 1,
        "parent_manifest": f"project://{relative.as_posix()}",
        "parent_manifest_sha256": _sha256(source),
        "path_policy": "all local chart/audio files use canonical project:// tokens",
    }
    _write_once(args.output, value)
    print(f"{args.output}: sha256={_sha256(args.output)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
