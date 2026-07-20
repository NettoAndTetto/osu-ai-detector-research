from __future__ import annotations

"""Create label-symmetric transforms of paired human source maps.

AI stress maps alone are insufficient: a detector can otherwise learn that
"editor reserialized" or "coordinates edited" implies the positive class.
This corpus applies every label-preserving transform to the exact human source
and retains the same registered 45-second source interval.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from make_paired_v3_stress_variants import (  # noqa: E402
    _edit_objects,
    _editor_reserialize,
    _identity_strip,
    _reflect_x,
)
from osu_ai_detector.corpus_integrity import verify_generation_manifests  # noqa: E402
from osu_ai_detector.parser import parse_beatmap  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _project_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation-manifest", type=Path, action="append", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    args = parser.parse_args()

    verified = verify_generation_manifests(
        args.generation_manifest, project_root=ROOT
    )
    sources: dict[tuple[int, str, tuple[int, int]], dict] = {}
    for record in verified:
        interval = tuple(int(value) for value in record["_range_ms"])
        key = (int(record["set_id"]), str(record["reference_sha256"]), interval)
        sources.setdefault(key, record)

    records = []
    for (set_id, source_sha, interval), parent in sorted(sources.items()):
        source = Path(parent["_reference_path"])
        text = source.read_text(encoding="utf-8-sig", errors="strict")
        clean = _editor_reserialize(text)
        seed = 2_026_071_500 + set_id
        variants = {
            "identity_stripped_no_bom": _identity_strip(text),
            "editor_reserialized": clean,
            "coordinates_edited_30pct": _edit_objects(
                clean, coordinate_probability=0.30, seed=seed + 1
            ),
            "coordinates_edited_70pct": _edit_objects(
                clean, coordinate_probability=0.70, seed=seed + 2
            ),
            "coordinate_time_hitsound_edit": _edit_objects(
                clean,
                coordinate_probability=0.50,
                time_probability=0.35,
                hitsound_probability=0.50,
                seed=seed + 3,
            ),
            "global_reflect_x": _reflect_x(text),
        }
        base = args.output_root / str(set_id)
        for variant, content in variants.items():
            output = base / f"{variant}.osu"
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(content, encoding="utf-8", newline="\n")
            parsed = parse_beatmap(output)
            if parsed.mode != 0 or parsed.object_count <= 0:
                raise ValueError(f"human transform {set_id}/{variant} is empty or non-standard")
            records.append(
                {
                    "label": "human",
                    "set_id": set_id,
                    "variant": variant,
                    "transform_seed": seed,
                    "interval_ms": list(interval),
                    "source": _project_path(source),
                    "source_sha256": source_sha,
                    "output": _project_path(output),
                    "output_sha256": _sha256(output),
                    "objects": parsed.object_count,
                    "utf8_bom": False,
                    "parent_generation_manifest": _project_path(
                        Path(parent["_manifest_path"])
                    ),
                    "parent_generation_manifest_sha256": parent["_manifest_sha256"],
                    "parent_generation_lineage_sha256": parent[
                        "_generation_lineage_sha256"
                    ],
                }
            )

    result = {
        "schema_version": 1,
        "kind": "paired_human_stress",
        "serialization_policy": "all variants written UTF-8 without BOM",
        "generation_manifests": [
            {"path": _project_path(path), "sha256": _sha256(path.resolve())}
            for path in args.generation_manifest
        ],
        "transforms": [
            "identity_stripped_no_bom",
            "editor_reserialized",
            "coordinates_edited_30pct",
            "coordinates_edited_70pct",
            "coordinate_time_hitsound_edit",
            "global_reflect_x",
        ],
        "records": records,
    }
    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.output_manifest.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"{args.output_manifest}: {len(records)} paired human variants")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
