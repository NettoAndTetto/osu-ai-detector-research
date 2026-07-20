#!/usr/bin/env python3
"""Reproduce and stress-test the public Fraudinator jump-residue statistic.

This audit is deliberately separate from model fitting.  It verifies the exact
publicly described coordinate heuristic against registered human maps,
Mapperatorinator outputs, stress variants, and explicit small-grid hard
negatives.  The result is diagnostic evidence about one mechanical feature,
never an authorship classifier.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from osu_ai_detector.parser import parse_beatmap


SCHEMA_VERSION = "osu-ai-detector.public-jump-residue-audit/v1"
FEATURE = "space_jump_delta_folded_mod32_target_4_8_12_nonzero"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _manifest(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"manifest is not an object: {path}")
    return value


def _resolve(project_root: Path, value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def _human_specs(project_root: Path, manifest_path: Path) -> Iterable[dict[str, Any]]:
    manifest = _manifest(manifest_path)
    for row in manifest.get("records", []):
        if row.get("status") != "verified" or not isinstance(row.get("chart"), dict):
            continue
        chart = row["chart"]
        yield {
            "cohort": f"human:{row.get('split', manifest.get('source_split', 'unknown'))}",
            "path": str(_resolve(project_root, str(chart["path"]))),
            "expected_sha256": str(chart.get("sha256") or row.get("expected_chart_sha256") or ""),
            "set_id": row.get("set_id"),
            "beatmap_id": row.get("beatmap_id"),
            "source_manifest": str(manifest_path),
        }


def _generation_specs(project_root: Path, manifest_path: Path) -> Iterable[dict[str, Any]]:
    manifest = _manifest(manifest_path)
    config = str(manifest.get("config") or "unknown")
    source_revision = str(manifest.get("source_revision") or "unknown")
    for row in manifest.get("records", []):
        if row.get("status") not in {"generated", "cached"} or not row.get("output"):
            continue
        yield {
            "cohort": f"generated:{config}:{source_revision}",
            "path": str(_resolve(project_root, str(row["output"]))),
            "expected_sha256": str(row.get("output_sha256") or ""),
            "set_id": row.get("set_id"),
            "beatmap_id": None,
            "seed": row.get("seed"),
            "difficulty": row.get("difficulty"),
            "source_manifest": str(manifest_path),
        }


def _stress_specs(project_root: Path, manifest_path: Path) -> Iterable[dict[str, Any]]:
    manifest = _manifest(manifest_path)
    for row in manifest.get("records", []):
        if not row.get("output"):
            continue
        yield {
            "cohort": f"stress:{row.get('generator', 'unknown')}:{row.get('variant', 'unknown')}",
            "path": str(_resolve(project_root, str(row["output"]))),
            "expected_sha256": str(row.get("output_sha256") or ""),
            "set_id": row.get("set_id"),
            "beatmap_id": None,
            "seed": row.get("seed"),
            "variant": row.get("variant"),
            "source_manifest": str(manifest_path),
        }


def _hard_negative_specs(project_root: Path, manifest_path: Path) -> Iterable[dict[str, Any]]:
    manifest = _manifest(manifest_path)
    for case in manifest.get("cases", []):
        for row in case.get("revisions", []):
            if row.get("label") != "verified_human_hard_negative":
                continue
            yield {
                "cohort": "human:hard-negative-small-grid",
                "path": str(_resolve(project_root, str(row["path"]))),
                "expected_sha256": str(row.get("sha256") or ""),
                "set_id": case.get("beatmapset_id"),
                "beatmap_id": row.get("beatmap_id"),
                "case_id": case.get("case_id"),
                "source_manifest": str(manifest_path),
            }


def _incident_specs(project_root: Path, manifest_path: Path) -> Iterable[dict[str, Any]]:
    manifest = _manifest(manifest_path)
    accepted = {"verified_positive", "replaced_revision", "set_level_candidate"}
    for row in manifest.get("rows", []):
        label = str(row.get("label") or "")
        local = row.get("local")
        if label not in accepted or not isinstance(local, dict) or not local.get("path"):
            continue
        yield {
            "cohort": f"public-external:{label}",
            "path": str(_resolve(project_root, str(local["path"]))),
            "expected_sha256": str(local.get("sha256") or ""),
            "set_id": row.get("beatmapset_id"),
            "beatmap_id": row.get("beatmap_id"),
            "revision_verdict": row.get("revision_verdict"),
            "source_manifest": str(manifest_path),
        }


def _score(spec: dict[str, Any]) -> dict[str, Any]:
    path = Path(spec["path"])
    result = dict(spec)
    try:
        if not path.is_file():
            raise FileNotFoundError(path)
        observed_sha256 = _sha256(path)
        expected = str(spec.get("expected_sha256") or "").casefold()
        if expected and observed_sha256 != expected:
            raise ValueError(f"SHA-256 mismatch: expected {expected}, observed {observed_sha256}")
        beatmap = parse_beatmap(path)
        objects = list(beatmap.hit_objects)
        scores: list[float] = []
        if objects:
            first = min(obj.time for obj in objects)
            last = max(obj.time for obj in objects)
            start = (first // 8_000) * 8_000
            while start <= last:
                local = [obj for obj in objects if start <= obj.time < start + 16_000]
                if len(local) >= 12:
                    scores.append(_public_fraction(local))
                start += 8_000
            if not scores and len(objects) >= 12:
                scores.append(_public_fraction(objects))
        if not scores:
            raise ValueError("no eligible local windows")
        result.update(
            status="ok",
            observed_sha256=observed_sha256,
            window_count=len(scores),
            score_max=max(scores),
            score_mean=statistics.fmean(scores),
            score_top2_mean=statistics.fmean(sorted(scores, reverse=True)[:2]),
        )
    except Exception as error:  # keep the audit complete and explicit
        result.update(status="error", error=f"{type(error).__name__}: {error}")
    return result


def _public_fraction(objects: list[Any]) -> float:
    """Exact feature calculation without running unrelated O(n²) slider audits."""

    positioned = [obj for obj in objects if obj.kind not in {"spinner", "hold"}]
    jumps = [(b.x - a.x, b.y - a.y) for a, b in zip(positioned, positioned[1:])]
    folded = [
        min(abs(value) % 32, 32 - (abs(value) % 32))
        for pair in jumps
        for value in pair
    ]
    nonzero = [value for value in folded if value]
    return sum(value in {4, 8, 12} for value in nonzero) / len(nonzero) if nonzero else 0.0


def _quantile(ordered: list[float], q: float) -> float | None:
    if not ordered:
        return None
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    good = [row for row in rows if row.get("status") == "ok"]
    values = sorted(float(row["score_top2_mean"]) for row in good)
    thresholds = (0.50, 0.70, 0.90, 0.95, 0.99, 1.00)
    return {
        "records": len(rows),
        "scored": len(good),
        "errors": len(rows) - len(good),
        "score_statistic": "mean of the two highest eligible local-window fractions",
        "mean": statistics.fmean(values) if values else None,
        "quantiles": {f"p{round(q * 100):02d}": _quantile(values, q) for q in (0, .5, .9, .95, .99, 1)},
        "fractions_at_or_above": {
            f"{threshold:.2f}": sum(value >= threshold for value in values) / len(values) if values else None
            for threshold in thresholds
        },
        "top_records": [
            {
                key: row.get(key)
                for key in ("set_id", "beatmap_id", "seed", "difficulty", "variant", "path", "observed_sha256", "score_top2_mean")
                if row.get(key) is not None
            }
            for row in sorted(good, key=lambda item: float(item["score_top2_mean"]), reverse=True)[:10]
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--human-manifest", type=Path, action="append", default=[])
    parser.add_argument("--generation-manifest", type=Path, action="append", default=[])
    parser.add_argument("--stress-manifest", type=Path, action="append", default=[])
    parser.add_argument("--hard-negatives", type=Path)
    parser.add_argument("--incident-audit", type=Path)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    project_root = args.project_root.resolve()
    specs: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    loaders = (
        (args.human_manifest, _human_specs, "human"),
        (args.generation_manifest, _generation_specs, "generation"),
        (args.stress_manifest, _stress_specs, "stress"),
        ([args.hard_negatives] if args.hard_negatives else [], _hard_negative_specs, "hard_negatives"),
        ([args.incident_audit] if args.incident_audit else [], _incident_specs, "public_incident_external"),
    )
    for paths, loader, role in loaders:
        for raw_path in paths:
            path = _resolve(project_root, str(raw_path))
            sources.append({"role": role, "path": str(path), "sha256": _sha256(path)})
            specs.extend(loader(project_root, path))
    identities = {(row["cohort"], row["path"]) for row in specs}
    if len(identities) != len(specs):
        raise ValueError("duplicate cohort/path input records")
    if not specs:
        raise ValueError("no audit records were selected")

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        rows = list(executor.map(_score, specs))
    cohorts: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        cohorts[str(row["cohort"])].append(row)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "feature": FEATURE,
        "interpretation": (
            "Diagnostic reproduction of one public mechanical heuristic. Scores are not AI probabilities and "
            "must not independently control an authorship verdict."
        ),
        "project_root": str(project_root),
        "sources": sources,
        "records": len(rows),
        "status_counts": {
            "ok": sum(row.get("status") == "ok" for row in rows),
            "error": sum(row.get("status") == "error" for row in rows),
        },
        "cohorts": {name: _summary(group) for name, group in sorted(cohorts.items())},
        "errors": [row for row in rows if row.get("status") != "ok"],
    }
    destination = _resolve(project_root, str(args.output))
    destination.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=destination.name, suffix=".tmp", delete=False) as handle:
        handle.write(encoded)
        temporary = Path(handle.name)
    os.replace(temporary, destination)
    print(json.dumps({"output": str(destination), "records": len(rows), **payload["status_counts"]}))
    return 0 if payload["status_counts"]["error"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
