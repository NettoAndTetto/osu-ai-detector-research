from __future__ import annotations

"""Export a compact, checksum-only public-incident revision registry."""

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PINNED = {"checksum_matched_pre_incident_revision", "local_revision_pinned_but_upstream_missing"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Build exact-revision public incident registry.")
    parser.add_argument(
        "--audit", type=Path, default=ROOT / "data" / "manifests" / "incident_revision_audit.json"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "src" / "osu_ai_detector" / "models" / "revision_registry.json"
    )
    args = parser.parse_args()

    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    exact = []
    missing = []
    for row in audit.get("rows", []):
        local = row.get("local")
        if local is None:
            missing.append(
                {
                    "beatmapset_id": int(row["beatmapset_id"]),
                    "beatmap_id": int(row["beatmap_id"]),
                    "event_date": row["event_date"],
                    "claim_scope": row["claim_scope"],
                    "label": row["label"],
                    "revision_verdict": row["revision_verdict"],
                    "reason": row["reason"],
                    "sources": row.get("sources", []),
                    "policy": "No current or replacement chart may stand in for this missing revision.",
                }
            )
            continue
        label = str(row["label"])
        revision = str(row["revision_verdict"])
        exact_positive = label == "verified_positive" and revision in PINNED
        exact.append(
            {
                "sha256": str(local["sha256"]).casefold(),
                "md5": str(local["md5"]).casefold(),
                "bytes": int(local["bytes"]),
                "beatmapset_id": int(row["beatmapset_id"]),
                "beatmap_id": int(row["beatmap_id"]),
                "version": local.get("version"),
                "creator": local.get("creator"),
                "event_date": row["event_date"],
                "claim_scope": row["claim_scope"],
                "label": label,
                "confidence": row.get("confidence"),
                "reason": row["reason"],
                "sources": row.get("sources", []),
                "revision_verdict": revision,
                "exact_verified_positive": exact_positive,
                "can_set_known_revision_verdict": exact_positive,
                "interpretation": (
                    "Exact checksum match to an audited public positive revision."
                    if exact_positive
                    else (
                        "Exact checksum match to a known post-incident replacement; it is explicitly not the old positive."
                        if label == "replaced_revision"
                        else "Exact checksum match to a context/bag/unknown revision; not a difficulty-level positive."
                    )
                ),
            }
        )

    if len({entry["sha256"] for entry in exact}) != len(exact):
        raise SystemExit("Duplicate SHA-256 entries in revision audit")
    verified = [entry for entry in exact if entry["exact_verified_positive"]]
    if len(verified) != 8:
        raise SystemExit(f"Expected 8 exact verified positives, observed {len(verified)}")
    if {entry["beatmap_id"] for entry in missing if entry["label"] == "missing_reported_positive"} != {
        5315242,
        5118743,
    }:
        raise SystemExit("Missing-positive revision list changed; audit manually before export")

    registry = {
        "schema_version": 1,
        "registry_id": "public-incident-exact-revisions-2026-07-13",
        "source_audit": str(args.audit.relative_to(ROOT)),
        "source_audit_sha256": _sha256(args.audit),
        "match_rule": "Only exact SHA-256 matches inherit a revision label; BeatmapID/SetID/name matches never do.",
        "positive_rule": "verified_positive AND revision_verdict in pinned pre-incident policies",
        "exact_revisions": sorted(exact, key=lambda item: (item["beatmapset_id"], item["beatmap_id"])),
        "missing_reported_revisions": sorted(missing, key=lambda item: (item["beatmapset_id"], item["beatmap_id"])),
        "counts": {
            "exact_revisions": len(exact),
            "exact_verified_positives": len(verified),
            "missing_reported_revisions": len(missing),
            "known_post_incident_replacements": sum(
                entry["label"] == "replaced_revision" for entry in exact
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
    print(args.output)
    print(json.dumps(registry["counts"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
