from __future__ import annotations

"""Create deterministic editing, reserialization and partial-splice stress maps."""

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from osu_ai_detector.corpus_integrity import verify_generation_manifests  # noqa: E402
from osu_ai_detector.parser import parse_beatmap  # noqa: E402


def _resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _replace_property(text: str, key: str, value: str) -> str:
    return re.sub(rf"(?m)^{re.escape(key)}\s*:.*$", f"{key}:{value}", text, count=1)


def _identity_strip(text: str) -> str:
    for key, value in (
        ("Creator", "stress-test-human"),
        ("Version", "Edited"),
        ("Tags", ""),
        ("Bookmarks", ""),
        ("TimelineZoom", "1"),
        ("GridSize", "4"),
        ("BeatDivisor", "4"),
        ("DistanceSpacing", "1"),
    ):
        text = _replace_property(text, key, value)
    return text.replace("\u034fCombo3", "Combo3")


def _section_transform(text: str, name: str, transform) -> str:
    section = ""
    result = []
    for line in text.splitlines():
        if line.startswith("[") and line.endswith("]"):
            section = line
        result.append(transform(line) if section == name and line and not line.startswith("//") else line)
    return "\n".join(result).rstrip() + "\n"


def _editor_reserialize(text: str) -> str:
    def timing(line: str) -> str:
        fields = line.split(",")
        if len(fields) < 2:
            return line
        try:
            fields[0] = str(int(round(float(fields[0]))))
            fields[1] = f"{float(fields[1]):.6f}".rstrip("0").rstrip(".")
            if len(fields) > 4 and fields[4] == "-1":
                fields[4] = "0"
            return ",".join(fields)
        except ValueError:
            return line

    def objects(line: str) -> str:
        fields = line.split(",")
        if len(fields) < 5:
            return line
        try:
            fields[0] = str(int(round(float(fields[0]))))
            fields[1] = str(int(round(float(fields[1]))))
            fields[2] = str(int(round(float(fields[2]))))
            if int(fields[3]) & 2 and len(fields) > 7:
                fields[7] = f"{float(fields[7]):.3f}".rstrip("0").rstrip(".")
            # Normalize the default hitsample tail without preserving unusual
            # sample-index values from the generator writer.
            object_type = int(fields[3])
            sample_index = 5 if not (object_type & 2 or object_type & 8 or object_type & 128) else None
            if sample_index is not None:
                if len(fields) <= sample_index:
                    fields.append("0:0:0:0:")
                else:
                    fields[sample_index] = "0:0:0:0:"
            return ",".join(fields)
        except ValueError:
            return line

    result = _section_transform(_identity_strip(text), "[TimingPoints]", timing)
    return _section_transform(result, "[HitObjects]", objects)


def _edit_objects(
    text: str,
    *,
    coordinate_probability: float = 0.0,
    time_probability: float = 0.0,
    hitsound_probability: float = 0.0,
    seed: int,
) -> str:
    rng = random.Random(seed)

    def transform(line: str) -> str:
        fields = line.split(",")
        if len(fields) < 5:
            return line
        try:
            if rng.random() < coordinate_probability:
                fields[0] = str(max(0, min(512, int(float(fields[0])) + rng.choice((-3, -1, 1, 3)))))
                fields[1] = str(max(0, min(384, int(float(fields[1])) + rng.choice((-3, -1, 1, 3)))))
                if len(fields) > 5 and "|" in fields[5]:
                    curve = fields[5].split("|")
                    for index in range(1, len(curve)):
                        pair = curve[index].split(":")
                        if len(pair) == 2 and rng.random() < coordinate_probability:
                            pair[0] = str(max(0, min(512, int(float(pair[0])) + rng.choice((-3, -1, 1, 3)))))
                            pair[1] = str(max(0, min(384, int(float(pair[1])) + rng.choice((-3, -1, 1, 3)))))
                            curve[index] = ":".join(pair)
                    fields[5] = "|".join(curve)
            if rng.random() < time_probability:
                fields[2] = str(max(0, int(float(fields[2])) + rng.choice((-2, -1, 1, 2))))
            if rng.random() < hitsound_probability:
                fields[4] = str(rng.choice((0, 2, 4, 8, 10, 12)))
            return ",".join(fields)
        except ValueError:
            return line

    return _section_transform(text, "[HitObjects]", transform)


def _reflect_x(text: str) -> str:
    def transform(line: str) -> str:
        fields = line.split(",")
        if len(fields) < 5:
            return line
        try:
            fields[0] = str(512 - int(float(fields[0])))
            if len(fields) > 5 and "|" in fields[5]:
                curve = fields[5].split("|")
                for index in range(1, len(curve)):
                    pair = curve[index].split(":")
                    if len(pair) == 2:
                        pair[0] = str(512 - int(float(pair[0])))
                        curve[index] = ":".join(pair)
                fields[5] = "|".join(curve)
            return ",".join(fields)
        except ValueError:
            return line

    return _section_transform(_editor_reserialize(text), "[HitObjects]", transform)


def _object_lines(text: str) -> list[tuple[int, str]]:
    section = ""
    result = []
    for line in text.splitlines():
        if line.startswith("[") and line.endswith("]"):
            section = line
            continue
        if section == "[HitObjects]" and line and not line.startswith("//"):
            fields = line.split(",")
            if len(fields) >= 3:
                try:
                    result.append((int(float(fields[2])), line))
                except ValueError:
                    pass
    return result


def _replace_objects(text: str, objects: list[tuple[int, str]]) -> str:
    before, marker, _ = text.partition("[HitObjects]")
    if not marker:
        raise ValueError("reference has no [HitObjects] section")
    return before.rstrip() + "\n\n[HitObjects]\n" + "\n".join(line for _, line in sorted(objects)) + "\n"


def _partial_splice(reference: str, generated: str, width_ms: int) -> tuple[str, tuple[int, int]]:
    generated_objects = _object_lines(generated)
    if not generated_objects:
        raise ValueError("generated map has no objects")
    best_start, best_count = generated_objects[0][0], -1
    right = 0
    for left, (time, _) in enumerate(generated_objects):
        right = max(right, left)
        while right < len(generated_objects) and generated_objects[right][0] < time + width_ms:
            right += 1
        if right - left > best_count:
            best_start, best_count = time, right - left
    end = best_start + width_ms
    human = [(time, line) for time, line in _object_lines(reference) if not best_start <= time < end]
    generated_part = [(time, line) for time, line in generated_objects if best_start <= time < end]
    return _replace_objects(reference, human + generated_part), (best_start, end)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build paired-v3 deterministic editing stress variants.")
    parser.add_argument("--generation-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(args.generation_manifest.read_text(encoding="utf-8"))
    verified_generation = verify_generation_manifests(
        [args.generation_manifest], project_root=ROOT
    )
    records = []
    for record in verified_generation:
        source = Path(record["_output_path"])
        reference = Path(record["_reference_path"])
        if not source.is_file() or not reference.is_file():
            raise FileNotFoundError(source if not source.is_file() else reference)
        source_text = source.read_text(encoding="utf-8-sig", errors="strict")
        reference_text = reference.read_text(encoding="utf-8-sig", errors="strict")
        seed = int(record["seed"]) + 1009 * int(record["set_id"])
        clean = _editor_reserialize(source_text)
        raw_interval = record.get("range_ms") or record.get("interval_ms")
        full_interval = tuple(map(int, raw_interval)) if raw_interval else None
        variants: dict[str, tuple[str, tuple[int, int] | None]] = {
            "identity_stripped_no_bom": (_identity_strip(source_text), full_interval),
            "editor_reserialized": (clean, full_interval),
            "coordinates_edited_30pct": (
                _edit_objects(clean, coordinate_probability=0.30, seed=seed + 1),
                full_interval,
            ),
            "coordinates_edited_70pct": (
                _edit_objects(clean, coordinate_probability=0.70, seed=seed + 2),
                full_interval,
            ),
            "coordinate_time_hitsound_edit": (
                _edit_objects(
                    clean,
                    coordinate_probability=0.50,
                    time_probability=0.35,
                    hitsound_probability=0.50,
                    seed=seed + 3,
                ),
                full_interval,
            ),
            "global_reflection": (_reflect_x(source_text), full_interval),
        }
        for width in (8_000, 16_000, 32_000):
            splice, interval = _partial_splice(reference_text, source_text, width)
            variants[f"partial_splice_{width // 1000}s"] = (splice, interval)
        for offset, width in enumerate((8_000, 16_000, 32_000), start=4):
            splice, interval = _partial_splice(reference_text, source_text, width)
            variants[f"partial_splice_{width // 1000}s_edited"] = (
                _edit_objects(
                    _editor_reserialize(splice),
                    coordinate_probability=0.50,
                    time_probability=0.25,
                    hitsound_probability=0.40,
                    seed=seed + offset,
                ),
                interval,
            )

        base = args.output_root / str(record["set_id"]) / f"seed{record['seed']}"
        for name, (content, interval) in variants.items():
            path = base / f"{name}.osu"
            path.parent.mkdir(parents=True, exist_ok=True)
            # Intentionally no UTF-8 BOM: these variants test whether the
            # detector survives a serialization cleanup.
            path.write_text(content, encoding="utf-8", newline="\n")
            parsed = parse_beatmap(path)
            if parsed.object_count <= 0:
                raise ValueError(
                    f"stress transform {name} produced an empty map for "
                    f"{record['set_id']}/seed{record['seed']}"
                )
            records.append(
                {
                    "generator": manifest.get("corpus_variant") or manifest.get("config"),
                    "source_split": manifest.get("split"),
                    "set_id": int(record["set_id"]),
                    "seed": int(record["seed"]),
                    "variant": name,
                    "source": str(source),
                    "source_sha256": _sha(source),
                    "reference": str(reference),
                    "reference_sha256": _sha(reference),
                    "interval_ms": list(interval) if interval else None,
                    "output": str(path),
                    "output_sha256": _sha(path),
                    "objects": parsed.object_count,
                    "utf8_bom": False,
                }
            )
    result = {
        "schema_version": 2,
        "parent_generation_manifest": str(args.generation_manifest),
        "parent_generation_manifest_sha256": _sha(args.generation_manifest),
        "split": manifest.get("split"),
        "serialization_policy": "all stress variants written UTF-8 without BOM",
        "records": records,
    }
    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.output_manifest.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{args.output_manifest}: {len(records)} variants")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
