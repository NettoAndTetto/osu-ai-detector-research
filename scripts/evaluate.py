"""Reproduce the detector evaluation artifacts from the local corpora."""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from osu_ai_detector.detector import Detector, Verdict  # noqa: E402


GROUPS = {
    "human_calibration": ROOT / "data/raw/human_ranked",
    "human_blind_holdout": ROOT / "data/raw/human_blind_holdout",
    "generated_raw": ROOT / "data/generated/v32mini",
    "generated_identity_stripped": ROOT / "data/generated_variants/identity_stripped",
    "generated_timing_normalized": ROOT / "data/generated_variants/timing_normalized",
    "generated_edited_10pct": ROOT / "data/generated_variants/edited_10pct",
}


def upper_zero_bound(n: int, alpha: float = 0.05) -> float | None:
    """One-sided exact binomial upper bound when zero events are observed."""
    return 1.0 - alpha ** (1.0 / n) if n else None


def main() -> None:
    detector = Detector()
    output = ROOT / "artifacts"
    output.mkdir(exist_ok=True)
    rows: list[dict] = []

    for group, directory in GROUPS.items():
        for path in sorted(directory.rglob("*.osu")) if directory.exists() else []:
            report = detector.analyze(path)
            row = {
                "group": group,
                "path": str(path.relative_to(ROOT)),
                "verdict": report.verdict.value,
                "score": report.evidence_score,
                "objects": report.counts.get("objects", 0),
                "evidence_keys": ";".join(item.key for item in report.evidence),
            }
            for key in (
                "explicit_ai_disclosure",
                "template_distinctive_ratio",
                "head_both_even_ratio",
                "head_coord_mod32_entropy",
                "coord_even_ratio",
                "sv_epsilon_1e10_ratio",
                "slider_length_13plus_decimal_ratio",
            ):
                row[key] = report.features.get(key, 0.0)
            rows.append(row)

    manifest = json.loads((ROOT / "data/manifests/positive_maps.json").read_text(encoding="utf-8"))
    for item in manifest["maps"]:
        if not item["evaluation_positive"]:
            continue
        path = ROOT / "data/raw/positive_individual" / f"{item['beatmap_id']}.osu"
        if not path.exists() or path.stat().st_size == 0:
            continue
        report = detector.analyze(path)
        rows.append({
            "group": "public_incident_positive",
            "path": str(path.relative_to(ROOT)),
            "verdict": report.verdict.value,
            "score": report.evidence_score,
            "objects": report.counts.get("objects", 0),
            "evidence_keys": ";".join(e.key for e in report.evidence),
            "label": item["label"],
        })

    fieldnames = sorted({key for row in rows for key in row})
    with (output / "evaluation_rows.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary: dict[str, dict] = {}
    for group in sorted({row["group"] for row in rows}):
        group_rows = [row for row in rows if row["group"] == group]
        supported = [row for row in group_rows if row["verdict"] != Verdict.UNSUPPORTED_MODE.value]
        counts = Counter(row["verdict"] for row in group_rows)
        entry = {
            "files": len(group_rows),
            "supported_files": len(supported),
            "verdicts": dict(sorted(counts.items())),
        }
        if group.startswith("human_"):
            high = counts[Verdict.HIGH_CONFIDENCE_AI.value]
            entry["high_confidence_false_positive_rate"] = high / len(supported) if supported else None
            if high == 0:
                entry["high_confidence_false_positive_rate_one_sided_95pct_upper"] = upper_zero_bound(len(supported))
        else:
            entry["high_confidence_detection_rate"] = (
                counts[Verdict.HIGH_CONFIDENCE_AI.value] / len(supported) if supported else None
            )
            entry["high_or_suspicious_rate"] = (
                (counts[Verdict.HIGH_CONFIDENCE_AI.value] + counts[Verdict.SUSPICIOUS.value]) / len(supported)
                if supported else None
            )
        summary[group] = entry

    payload = {
        "schema_version": 1,
        "detector_version": "0.1.0",
        "interpretation": "Evidence scores are not calibrated authorship probabilities.",
        "summary": summary,
    }
    (output / "evaluation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
