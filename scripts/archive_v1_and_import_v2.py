"""Archive the old v1 V32 import and atomically import the fetched v2 package.

This is a one-shot, recoverable migration.  The old v1 import (manifest,
generated output, and provenance triplet) is moved byte-for-byte into
artifacts/colab/archive/<v1-archive-sha-prefix>-v1-attrition-pre-v2-import/
before the v2 package is imported.  If the v2 import fails for any reason the
v1 tree is moved back so the live data is never left in a half-migrated state.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import import_colab_generation as importer  # noqa: E402

V2_ARCHIVE = ROOT / "artifacts" / "colab" / "v32-pre-halfstep-result.zip"
MANIFEST = ROOT / "data" / "manifests" / "paired_v3_v32-pre-halfstep_generation.json"
OUTPUT = ROOT / "data" / "paired_v3" / "generated" / "v32-pre-halfstep"
PROVENANCE = ROOT / "artifacts" / "colab" / "imported" / "v32-pre-halfstep"
ARCHIVE_PARENT = ROOT / "artifacts" / "colab" / "archive"
V1_ARCHIVE_SHA_PREFIX = "03e39b42-v1-attrition-pre-v2-import"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _record_tree(root: Path, prefix: str) -> dict[str, str]:
    hashes: dict[str, str] = {}
    if root.is_file():
        hashes[f"{prefix}/{root.name}"] = _sha256(root)
    elif root.is_dir():
        for path in sorted(root.rglob("*")):
            if path.is_file():
                rel = path.relative_to(root).as_posix()
                hashes[f"{prefix}/{rel}"] = _sha256(path)
    return hashes


def _move(src: Path, dst_dir: Path, name: str) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / name
    if dst.exists():
        raise RuntimeError(f"archive destination already exists: {dst}")
    shutil.move(str(src), str(dst))
    return dst


def main() -> int:
    if not V2_ARCHIVE.is_file():
        print("ERROR: v2 result archive is missing; run Fetch first", file=sys.stderr)
        return 1
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    archive_dir = ARCHIVE_PARENT / f"{V1_ARCHIVE_SHA_PREFIX}-{stamp}"
    archive_dir.mkdir(parents=True, exist_ok=True)

    moved: list[tuple[Path, Path]] = []
    try:
        # Record everything we are about to move so the archive is self-auditing.
        record: dict[str, object] = {
            "purpose": "archive old v1 V32 import before v2 reimport",
            "v2_archive_sha256": _sha256(V2_ARCHIVE),
            "v1_archive_sha_prefix": V1_ARCHIVE_SHA_PREFIX,
            "created_utc": stamp,
        }
        hashes: dict[str, str] = {}
        hashes.update(_record_tree(MANIFEST, "manifest"))
        hashes.update(_record_tree(OUTPUT, "generated"))
        hashes.update(_record_tree(PROVENANCE, "provenance"))
        record["file_sha256"] = hashes
        record["file_count"] = len(hashes)
        (archive_dir / "v1-archive-manifest.json").write_text(
            json.dumps(record, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )

        moved.append((_move(MANIFEST, archive_dir / "manifest", MANIFEST.name), MANIFEST))
        moved.append((_move(OUTPUT, archive_dir, "generated"), OUTPUT))
        moved.append((_move(PROVENANCE, archive_dir, "imported"), PROVENANCE))

        print(f"Archived v1 import ({len(hashes)} files) -> {archive_dir}")
        imported_manifest, imported_output = importer.import_result(V2_ARCHIVE, ROOT)
        print(f"Imported v2: {imported_manifest}")
        print(f"v2 output:    {imported_output}")
        return 0
    except Exception as exc:
        print(f"ERROR during v2 import: {exc}", file=sys.stderr)
        print("Rolling back: restoring v1 import from archive...", file=sys.stderr)
        # Restore in reverse order so each parent dir exists.
        for archived, original in reversed(moved):
            original.parent.mkdir(parents=True, exist_ok=True)
            if archived.exists():
                shutil.move(str(archived), str(original))
        print("Rollback complete; v1 import restored.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
