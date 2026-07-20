from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from osu_ai_detector.parser import parse_beatmap  # noqa: E402


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _replace_property(text: str, key: str, value: str) -> str:
    pattern = re.compile(rf"(?m)^{re.escape(key)}\s*:.*$")
    return pattern.sub(f"{key}:{value}", text, count=1)


def _identity_strip(text: str) -> str:
    text = _replace_property(text, "Creator", "stress-test-human")
    text = _replace_property(text, "Version", "Edited")
    text = _replace_property(text, "Tags", "")
    for key, value in (
        ("Bookmarks", ""), ("TimelineZoom", "1"), ("GridSize", "4"),
        ("BeatDivisor", "4"), ("DistanceSpacing", "1"),
    ):
        text = _replace_property(text, key, value)
    return text


def _normalize_timing(text: str) -> str:
    lines = text.splitlines()
    section = ""
    result = []
    for line in lines:
        if line.startswith("[") and line.endswith("]"):
            section = line
        if section == "[TimingPoints]" and line and not line.startswith("[") and not line.startswith("//"):
            fields = line.split(",")
            if len(fields) >= 2:
                try:
                    fields[1] = f"{float(fields[1]):.6f}".rstrip("0").rstrip(".")
                    line = ",".join(fields)
                except ValueError:
                    pass
        result.append(line)
    return "\n".join(result) + "\n"


def _jitter_objects(text: str, probability: float, seed: int) -> str:
    rng = random.Random(seed)
    lines = text.splitlines()
    section = ""
    result = []
    for line in lines:
        if line.startswith("[") and line.endswith("]"):
            section = line
        if section == "[HitObjects]" and line and not line.startswith("//"):
            fields = line.split(",")
            if len(fields) >= 5 and rng.random() < probability:
                for index in (0, 1):
                    try:
                        fields[index] = str(max(0, min(512 if index == 0 else 384, int(fields[index]) + rng.choice((-1, 1)))))
                    except ValueError:
                        pass
                if len(fields) > 5 and "|" in fields[5]:
                    curve = fields[5].split("|")
                    for index in range(1, len(curve)):
                        pair = curve[index].split(":")
                        if len(pair) == 2 and rng.random() < probability:
                            try:
                                pair[0] = str(max(0, min(512, int(pair[0]) + rng.choice((-1, 1)))))
                                pair[1] = str(max(0, min(384, int(pair[1]) + rng.choice((-1, 1)))))
                                curve[index] = ":".join(pair)
                            except ValueError:
                                pass
                    fields[5] = "|".join(curve)
                line = ",".join(fields)
        result.append(line)
    return "\n".join(result) + "\n"


def _object_lines(text: str) -> list[tuple[int, str]]:
    section = ""
    result = []
    for line in text.splitlines():
        if line.startswith("[") and line.endswith("]"):
            section = line
            continue
        if section != "[HitObjects]" or not line or line.startswith("//"):
            continue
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
    body = "\n".join(line for _, line in sorted(objects))
    return before.rstrip() + "\n\n[HitObjects]\n" + body + "\n"


def _partial_splice(reference: str, generated: str, width_ms: int = 16_000) -> tuple[str, tuple[int, int]]:
    generated_objects = _object_lines(generated)
    if not generated_objects:
        raise ValueError("generated map has no objects")
    best_start = generated_objects[0][0]
    best_count = -1
    for time, _ in generated_objects:
        count = sum(time <= other < time + width_ms for other, _ in generated_objects)
        if count > best_count:
            best_start, best_count = time, count
    end = best_start + width_ms
    human_objects = [(time, line) for time, line in _object_lines(reference) if not best_start <= time < end]
    ai_objects = [(time, line) for time, line in generated_objects if best_start <= time < end]
    return _replace_objects(reference, human_objects + ai_objects), (best_start, end)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build deterministic frozen-test editing and partial-splice stress cases.")
    parser.add_argument("--split", choices=("train", "test"), default="test")
    args = parser.parse_args()
    output_root = ROOT / "data" / "paired" / args.split / "stress"
    records = []
    manifests = sorted((ROOT / "data" / "manifests").glob(f"paired_{args.split}_*_generation.json"))
    for manifest_path in manifests:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        variant = str(manifest.get("corpus_variant", manifest.get("config")))
        for record in manifest.get("records", []):
            if record.get("status") not in {"generated", "cached"}:
                continue
            source = Path(record["output"])
            reference = Path(record["reference"])
            if not source.is_absolute():
                source = ROOT / source
            if not reference.is_absolute():
                reference = ROOT / reference
            if not source.is_file() or not reference.is_file():
                continue
            source_text = source.read_text(encoding="utf-8-sig", errors="replace")
            reference_text = reference.read_text(encoding="utf-8-sig", errors="replace")
            base = output_root / variant / str(record["set_id"]) / f"seed{record['seed']}"
            variants: dict[str, tuple[str, tuple[int, int] | None]] = {}
            stripped = _identity_strip(source_text)
            variants["identity_stripped"] = (stripped, None)
            variants["timing_normalized"] = (_normalize_timing(stripped), None)
            edit_probability = 0.30 if args.split == "train" else 0.50
            variants[f"edited_{int(edit_probability * 100)}pct"] = (
                _jitter_objects(_normalize_timing(stripped), edit_probability, int(record["seed"]) + int(record["set_id"])), None
            )
            splice, interval = _partial_splice(reference_text, source_text)
            variants["partial_splice_16s"] = (splice, interval)
            if args.split == "test":
                splice8, interval8 = _partial_splice(reference_text, source_text, 8_000)
                variants["partial_splice_8s"] = (splice8, interval8)
                variants["partial_splice_16s_edited"] = (
                    _jitter_objects(_normalize_timing(splice), 0.30, int(record["seed"]) * 17 + int(record["set_id"])),
                    interval,
                )
            for name, (content, interval) in variants.items():
                path = base / f"{name}.osu"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8-sig")
                parsed = parse_beatmap(path)
                records.append({
                    "generator": variant, "set_id": record["set_id"], "seed": record["seed"],
                    "variant": name, "source": str(source), "source_sha256": _sha(source),
                    "reference": str(reference), "interval_ms": interval, "output": str(path),
                    "output_sha256": _sha(path), "objects": parsed.object_count,
                })
    result = {"schema_version": 1, "split": args.split, "records": records}
    manifest_path = ROOT / "data" / "manifests" / f"paired_{args.split}_stress.json"
    manifest_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{manifest_path}: {len(records)} variants")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
