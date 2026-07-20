from __future__ import annotations

import collections
import csv
import json
import math
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from osu_ai_detector.detector import Detector  # noqa: E402
from osu_ai_detector.parser import parse_beatmap  # noqa: E402


def _generated(split: str):
    for path in sorted((ROOT / "data" / "manifests").glob(f"paired_{split}_*_generation.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        generator = str(manifest.get("corpus_variant", manifest.get("config")))
        for item in manifest.get("records", []):
            if item.get("status") not in {"generated", "cached"}:
                continue
            output = Path(item["output"])
            if not output.is_absolute():
                output = ROOT / output
            if output.is_file():
                yield output, generator, str(item["set_id"]), f"seed{item['seed']}"


def _stress():
    path = ROOT / "data" / "manifests" / "paired_test_stress.json"
    if not path.is_file():
        return
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for item in manifest.get("records", []):
        output = Path(item["output"])
        if not output.is_absolute():
            output = ROOT / output
        if output.is_file():
            yield output, f"{item['generator']}:{item['variant']}", str(item["set_id"]), f"seed{item['seed']}"


def _humans(root: Path):
    for path in sorted(root.rglob("*.osu")):
        beatmap = parse_beatmap(path)
        if beatmap.mode == 0:
            yield path, beatmap.metadata.get("BeatmapSetID", path.parent.name), beatmap.metadata.get("BeatmapID", path.stem)


def _public():
    claims = json.loads((ROOT / "data" / "manifests" / "incident_claims.json").read_text(encoding="utf-8"))
    labels = {
        int(item["beatmap_id"]): (incident, item)
        for incident in claims["incidents"] for item in incident["difficulties"]
    }
    audit = json.loads((ROOT / "data" / "manifests" / "incident_revision_audit.json").read_text(encoding="utf-8"))
    audit_by_id = {int(item["beatmap_id"]): item for item in audit["rows"]}
    seen = set()
    for path in sorted((ROOT / "data" / "raw" / "public_incident_sets").rglob("*.osu")):
        beatmap = parse_beatmap(path)
        try:
            beatmap_id = int(beatmap.metadata.get("BeatmapID", "-1"))
        except ValueError:
            continue
        if beatmap_id not in labels:
            continue
        seen.add(beatmap_id)
        incident, claim = labels[beatmap_id]
        yield path, incident, claim, audit_by_id.get(beatmap_id)
    for beatmap_id, (incident, claim) in labels.items():
        if beatmap_id not in seen:
            yield None, incident, claim, audit_by_id.get(beatmap_id)


def _row(detector: Detector, path: Path, cohort: str, group: str, sample: str, expected: str) -> dict[str, object]:
    report = detector.analyze(path)
    statistical = report.decision_trace.get("statistical_model", {})
    return {
        "cohort": cohort, "group": group, "sample": sample, "expected": expected,
        "path": str(path.relative_to(ROOT)), "beatmap_id": report.map_identity.get("beatmap_id"),
        "beatmapset_id": report.map_identity.get("beatmapset_id"), "md5": report.map_identity.get("md5"),
        "verdict": report.verdict.value, "score": report.evidence_score,
        "rule_score": report.decision_trace.get("rule_evidence_score", report.evidence_score),
        "statistical_available": statistical.get("available", False),
        "statistical_combined": statistical.get("combined_score", 0.0),
        "statistical_concordance": statistical.get("concordance_score", 0.0),
        "statistical_numeric": statistical.get("numeric_score", 0.0),
        "statistical_sequence": statistical.get("sequence_score", 0.0),
        "statistical_high": statistical.get("high", False),
        "statistical_suspicious": statistical.get("suspicious", False),
        "evidence_keys": [item.key for item in report.evidence],
        "top_segments": [
            {"start_ms": item["start_ms"], "end_ms": item["end_ms"], "score": item["combined_score"]}
            for item in statistical.get("segments", [])[:5]
        ],
    }


def _summaries(rows: list[dict[str, object]]) -> dict[str, object]:
    result = {}
    for cohort, items_iter in __import__("itertools").groupby(sorted(rows, key=lambda x: x["cohort"]), key=lambda x: x["cohort"]):
        items = list(items_iter)
        counts = collections.Counter(str(item["verdict"]) for item in items)
        result[cohort] = {"maps": len(items), "verdicts": dict(counts)}
    return result


def _zero_event_upper_95(samples: int) -> float | None:
    return 1 - 0.05 ** (1 / samples) if samples else None


def _wilson_95(successes: int, samples: int) -> list[float] | None:
    if not samples:
        return None
    z = 1.959963984540054
    proportion = successes / samples
    denominator = 1 + z * z / samples
    centre = (proportion + z * z / (2 * samples)) / denominator
    half = z * math.sqrt(proportion * (1 - proportion) / samples + z * z / (4 * samples * samples)) / denominator
    lower = 0.0 if successes == 0 else max(0.0, centre - half)
    upper = 1.0 if successes == samples else min(1.0, centre + half)
    return [lower, upper]


def _metric(successes: int, samples: int) -> dict[str, object]:
    return {
        "successes": successes,
        "samples": samples,
        "rate": successes / samples if samples else None,
        "wilson_95": _wilson_95(successes, samples),
    }


def main() -> int:
    detector = Detector()
    rows: list[dict[str, object]] = []
    for path, set_id, map_id in _humans(ROOT / "data" / "raw" / "human_ranked"):
        rows.append(_row(detector, path, "human_calibration", str(set_id), str(map_id), "human"))
    for path, set_id, map_id in _humans(ROOT / "data" / "raw" / "human_blind_holdout"):
        rows.append(_row(detector, path, "human_frozen", str(set_id), str(map_id), "human"))
    for split in ("train", "test"):
        for path, generator, set_id, seed in _generated(split):
            rows.append(_row(detector, path, f"generated_{split}:{generator}", set_id, seed, "ai"))
    for path, cohort, set_id, seed in _stress() or ():
        rows.append(_row(detector, path, f"stress:{cohort}", set_id, seed, "ai_derived"))

    public_missing = []
    public_rows = []
    for path, incident, claim, audit in _public():
        if path is None:
            public_missing.append({
                "beatmapset_id": incident["beatmapset_id"], "beatmap_id": claim["beatmap_id"],
                "label": claim["label"], "revision_verdict": (audit or {}).get("revision_verdict"),
            })
            continue
        row = _row(
            detector, path, "public_incident", str(incident["beatmapset_id"]),
            str(claim["beatmap_id"]), str(claim["label"]),
        )
        row["claim_confidence"] = claim["confidence"]
        row["revision_verdict"] = (audit or {}).get("revision_verdict")
        rows.append(row)
        public_rows.append(row)

    summary = _summaries(rows)
    frozen_human = [x for x in rows if x["cohort"] == "human_frozen"]
    high_fp = sum(x["verdict"] == "high_confidence_ai" for x in frozen_human)
    suspicious_fp = sum(x["verdict"] in {"high_confidence_ai", "suspicious"} for x in frozen_human)
    verified = [x for x in public_rows if x["expected"] == "verified_positive"]
    replacement = [x for x in public_rows if x["expected"] == "replaced_revision"]
    generated_test = [x for x in rows if str(x["cohort"]).startswith("generated_test:")]
    stress = [x for x in rows if str(x["cohort"]).startswith("stress:")]

    set_bags = collections.defaultdict(list)
    for item in public_rows:
        if item["expected"] == "set_level_candidate":
            set_bags[item["group"]].append(item)
    public_metrics = {
        "verified_positive_maps": len(verified),
        "verified_high": sum(x["verdict"] == "high_confidence_ai" for x in verified),
        "verified_high_or_suspicious": sum(x["verdict"] in {"high_confidence_ai", "suspicious"} for x in verified),
        "set_level_bags": {
            key: {
                "candidate_maps": len(items),
                "any_high": any(x["verdict"] == "high_confidence_ai" for x in items),
                "any_high_or_suspicious": any(x["verdict"] in {"high_confidence_ai", "suspicious"} for x in items),
            } for key, items in set_bags.items()
        },
        "known_replacement_maps": len(replacement),
        "known_replacement_high": sum(x["verdict"] == "high_confidence_ai" for x in replacement),
        "missing_claimed_revisions": public_missing,
    }
    evaluation = {
        "schema_version": 2,
        "summary": summary,
        "primary_metrics": {
            "frozen_human_high_false_positive": _metric(high_fp, len(frozen_human)),
            "frozen_human_high_or_suspicious": _metric(suspicious_fp, len(frozen_human)),
            "unseen_generated_high": _metric(
                sum(x["verdict"] == "high_confidence_ai" for x in generated_test), len(generated_test)
            ),
            "stress_high": _metric(
                sum(x["verdict"] == "high_confidence_ai" for x in stress), len(stress)
            ),
            "stress_high_or_suspicious": _metric(
                sum(x["verdict"] in {"high_confidence_ai", "suspicious"} for x in stress), len(stress)
            ),
            "public_verified_high": _metric(
                sum(x["verdict"] == "high_confidence_ai" for x in verified), len(verified)
            ),
            "public_verified_high_or_suspicious": _metric(
                sum(x["verdict"] in {"high_confidence_ai", "suspicious"} for x in verified), len(verified)
            ),
        },
        "frozen_human": {
            "maps": len(frozen_human), "high_false_positives": high_fp,
            "high_or_suspicious": suspicious_fp,
            "high_fp_zero_event_upper_95": _zero_event_upper_95(len(frozen_human)) if high_fp == 0 else None,
        },
        "public_incidents": public_metrics,
        "rows": rows,
    }
    output = ROOT / "artifacts" / "evaluation_full.json"
    output.write_text(json.dumps(evaluation, ensure_ascii=False, indent=2), encoding="utf-8")
    csv_path = ROOT / "artifacts" / "evaluation_full_rows.csv"
    scalar_keys = [key for key, value in rows[0].items() if not isinstance(value, (dict, list))]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=scalar_keys + ["evidence_keys", "top_segments"])
        writer.writeheader()
        for item in rows:
            writer.writerow({key: json.dumps(item[key], ensure_ascii=False) if isinstance(item.get(key), (dict, list)) else item.get(key) for key in writer.fieldnames})
    print(json.dumps({
        "summary": summary, "primary_metrics": evaluation["primary_metrics"],
        "frozen_human": evaluation["frozen_human"], "public_incidents": public_metrics,
    }, ensure_ascii=False, indent=2))
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
