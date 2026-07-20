"""Create deterministic, provenance-preserving detector stress variants.

These files are test fixtures, not attempts to conceal authorship in live maps.
They quantify which fingerprints survive common metadata cleanup and small edits.
"""

from __future__ import annotations

import argparse
import random
import re
from pathlib import Path


GENERATOR_TAG = re.compile(
    r"\b(?:model|beatmap_id|difficulty|year|hitsounded|seed|in_context|temperature|top_p|generate_positions)=[^ ]+"
)


def strip_identity(text: str) -> str:
    replacements = {
        "Creator": "stress-test-mapper",
        "Version": "stress test",
        "Bookmarks": "",
        "DistanceSpacing": "1.2",
        "BeatDivisor": "8",
        "GridSize": "4",
        "TimelineZoom": "1.8",
    }
    result: list[str] = []
    section = ""
    for line in text.splitlines():
        if line.startswith("[") and line.endswith("]"):
            section = line
        if ":" in line:
            key, _ = line.split(":", 1)
            if key in replacements and section in {"[Metadata]", "[Editor]"}:
                line = f"{key}:{replacements[key]}"
            elif key == "Tags" and section == "[Metadata]":
                line = "Tags:" + GENERATOR_TAG.sub("", line.split(":", 1)[1]).strip()
        result.append(line)
    return "\n".join(result) + "\n"


def normalize_timing(text: str) -> str:
    result: list[str] = []
    section = ""
    for line in text.splitlines():
        if line.startswith("[") and line.endswith("]"):
            section = line
        if section == "[TimingPoints]" and line and not line.startswith("["):
            fields = line.split(",")
            if len(fields) >= 2:
                try:
                    fields[1] = f"{float(fields[1]):.6f}".rstrip("0").rstrip(".")
                    line = ",".join(fields)
                except ValueError:
                    pass
        result.append(line)
    return "\n".join(result) + "\n"


def perturb_heads(text: str, seed: int, fraction: float = 0.10) -> str:
    rng = random.Random(seed)
    result: list[str] = []
    section = ""
    for line in text.splitlines():
        if line.startswith("[") and line.endswith("]"):
            section = line
        if section == "[HitObjects]" and line and not line.startswith("[") and rng.random() < fraction:
            fields = line.split(",")
            if len(fields) >= 3:
                try:
                    x, y = int(fields[0]), int(fields[1])
                    if rng.random() < 0.5:
                        x = min(512, max(0, x + rng.choice((-1, 1))))
                    else:
                        y = min(384, max(0, y + rng.choice((-1, 1))))
                    fields[0], fields[1] = str(x), str(y)
                    line = ",".join(fields)
                except ValueError:
                    pass
        result.append(line)
    return "\n".join(result) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for index, source in enumerate(sorted(args.source.rglob("*.osu"))):
        raw = source.read_text(encoding="utf-8-sig")
        stem = f"{source.parent.name}_{source.stem}"
        stripped = strip_identity(raw)
        normalized = normalize_timing(stripped)
        variants = {
            "identity_stripped": stripped,
            "timing_normalized": normalized,
            "edited_10pct": perturb_heads(normalized, 1701 + index),
        }
        for kind, content in variants.items():
            target = args.output / kind / f"{stem}.osu"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8-sig", newline="")


if __name__ == "__main__":
    main()
