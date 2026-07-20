from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from osu_ai_detector.parser import parse_beatmap  # noqa: E402


API = "https://mirror.hinamizawa.ai/v3/osu/beatmaps/s/{set_id}"


def _digest(path: Path, algorithm: str) -> str:
    result = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _parse_date(value: str | None) -> dt.datetime | None:
    if not value:
        return None
    normalized = value.replace("Z", "+00:00")
    parsed = dt.datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed


def _load_metadata(set_id: int, cache: Path, offline: bool) -> tuple[dict[str, object] | None, str]:
    path = cache / f"{set_id}.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8")), "cache"
    if offline:
        return None, "offline_missing"
    request = urllib.request.Request(API.format(set_id=set_id), headers={"User-Agent": "osu-ai-detector-revision-audit/1"})
    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            payload = json.load(response)
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
        return None, f"unavailable:{type(exc).__name__}:{exc}"
    cache.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload, "downloaded"


def _local_revisions(sources: list[Path]) -> dict[int, dict[str, object]]:
    revisions: dict[int, dict[str, object]] = {}
    for path in (path for source in sources if source.is_dir() for path in source.rglob("*.osu")):
        beatmap = parse_beatmap(path)
        metadata = beatmap.metadata
        try:
            beatmap_id = int(metadata.get("BeatmapID", ""))
            set_id = int(metadata.get("BeatmapSetID", path.parent.name))
        except ValueError:
            continue
        item = {
            "beatmap_id": beatmap_id,
            "beatmapset_id": set_id,
            "path": str(path.relative_to(ROOT)),
            "version": metadata.get("Version"),
            "creator": metadata.get("Creator"),
            "md5": _digest(path, "md5"),
            "sha256": _digest(path, "sha256"),
            "bytes": path.stat().st_size,
            "object_count": beatmap.object_count,
        }
        previous = revisions.get(beatmap_id)
        if previous is not None:
            if previous["sha256"] != item["sha256"]:
                raise ValueError(
                    f"conflicting local revisions for BeatmapID {beatmap_id}: "
                    f"{previous['path']} != {item['path']}"
                )
            paths = list(previous.get("all_paths", [previous["path"]]))
            paths.append(item["path"])
            previous["all_paths"] = sorted(set(paths))
        else:
            item["all_paths"] = [item["path"]]
            revisions[beatmap_id] = item
    return revisions


def _download_hashes(paths: list[Path]) -> set[str]:
    hashes: set[str] = set()
    for path in paths:
        if not path.is_file():
            continue
        manifest = json.loads(path.read_text(encoding="utf-8"))
        hashes.update(
            item["sha256"]
            for result in manifest.get("results", [])
            for item in result.get("files", [])
            if item.get("archive_name", "").lower().endswith(".osu")
        )
    return hashes


def _verdict(
    label: str,
    local: dict[str, object] | None,
    remote: dict[str, object] | None,
    event: dt.datetime,
) -> str:
    if label == "missing_reported_positive" and local is None:
        return "reported_positive_revision_missing"
    if local is None:
        return "claimed_id_not_in_archive"
    if label == "replaced_revision":
        return "known_post_incident_replacement_not_positive"
    if remote is None:
        return "local_revision_pinned_but_upstream_missing"
    if local["md5"] != remote.get("checksum"):
        return "local_bytes_do_not_match_current_upstream_revision"
    updated = _parse_date(str(remote.get("last_updated") or ""))
    if updated is not None and updated > event:
        return "current_revision_is_post_incident"
    return "checksum_matched_pre_incident_revision"


def main() -> int:
    parser = argparse.ArgumentParser(description="Pin and audit exact revisions for public AI-mapping incidents.")
    parser.add_argument("--offline", action="store_true", help="Use cached metadata only.")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "manifests" / "incident_revision_audit.json")
    args = parser.parse_args()

    claims_path = ROOT / "data" / "manifests" / "incident_claims.json"
    claims = json.loads(claims_path.read_text(encoding="utf-8"))
    local_sources = [
        ROOT / "data" / "raw" / "public_incident_sets",
        ROOT / "data" / "forensic" / "public_incident_full",
        ROOT / "data" / "forensic" / "public_research_additional_full",
    ]
    local = _local_revisions(local_sources)
    pinned_hashes = _download_hashes([
        ROOT / "data" / "manifests" / "public_incident_downloads.json",
        ROOT / "data" / "manifests" / "public_incident_full_downloads.json",
        ROOT / "data" / "manifests" / "public_research_additional_downloads.json",
    ])
    cache = ROOT / "data" / "raw" / "public_incident_metadata"
    rows: list[dict[str, object]] = []
    metadata_status: dict[int, str] = {}

    for incident in claims["incidents"]:
        set_id = int(incident["beatmapset_id"])
        payload, status = _load_metadata(set_id, cache, args.offline)
        metadata_status[set_id] = status
        remote_by_id = {
            int(item["id"]): item for item in (payload or {}).get("beatmaps", []) if item.get("id") is not None
        }
        event = _parse_date(str(incident["event_date"]))
        assert event is not None
        for claim in incident["difficulties"]:
            beatmap_id = int(claim["beatmap_id"])
            local_item = local.get(beatmap_id)
            remote_item = remote_by_id.get(beatmap_id)
            row = {
                "beatmapset_id": set_id,
                "beatmap_id": beatmap_id,
                "event_date": incident["event_date"],
                "claim_scope": incident["claim_scope"],
                "label": claim["label"],
                "confidence": claim["confidence"],
                "reason": claim["reason"],
                "sources": incident["sources"],
                "local": local_item,
                "local_sha256_in_download_manifest": bool(local_item and local_item["sha256"] in pinned_hashes),
                "upstream": None if remote_item is None else {
                    "checksum": remote_item.get("checksum"),
                    "last_updated": remote_item.get("last_updated"),
                    "version": remote_item.get("version"),
                    "status": remote_item.get("status"),
                    "deleted_at": remote_item.get("deleted_at"),
                    "owners": remote_item.get("owners"),
                },
                "md5_matches_current_upstream": bool(
                    local_item and remote_item and local_item["md5"] == remote_item.get("checksum")
                ),
                "revision_verdict": _verdict(claim["label"], local_item, remote_item, event),
            }
            rows.append(row)

    summary: dict[str, int] = {}
    for row in rows:
        key = str(row["revision_verdict"])
        summary[key] = summary.get(key, 0) + 1
    result = {
        "schema_version": 1,
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "unit": "exact byte-level .osu revision",
        "claims": str(claims_path.relative_to(ROOT)),
        "metadata_endpoint": API,
        "local_sources": [str(path.relative_to(ROOT)) for path in local_sources],
        "metadata_status": metadata_status,
        "summary": summary,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
