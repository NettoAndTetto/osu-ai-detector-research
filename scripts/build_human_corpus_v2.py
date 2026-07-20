from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import random
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SEARCH_ENDPOINT = "https://mirror.hinamizawa.ai/api/v1/hinai/search"
CHART_ENDPOINT = "https://osu.ppy.sh/osu/{beatmap_id}"
USER_AGENT = "osu-ai-detector-research/0.3 (human-null corpus; revision checksum audit)"
TARGET_STARS = (1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5)


def _json_get(url: str, retries: int = 5) -> Any:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.load(response)
        except Exception as exc:
            last_error = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"GET failed after {retries} attempts: {url}: {last_error}")


def _bytes_get(url: str, retries: int = 5) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except Exception as exc:
            last_error = exc
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"GET failed after {retries} attempts: {url}: {last_error}")


def _excluded_set_ids() -> set[int]:
    result: set[int] = set()
    manifests = ROOT / "data" / "manifests"
    for name in (
        "human_ranked_set_ids.txt",
        "human_blind_holdout_set_ids.txt",
        "paired_train_set_ids.txt",
        "paired_test_set_ids.txt",
        "public_incident_set_ids.txt",
    ):
        path = manifests / name
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                result.add(int(line))
    return result


def _page_offsets(seed: int, pages: int, latest_pages: int, catalogue_pages: int) -> list[int]:
    if pages < latest_pages:
        raise ValueError("pages must be >= latest_pages")
    latest = list(range(latest_pages))
    population = list(range(latest_pages, catalogue_pages))
    rng = random.Random(seed)
    sampled = rng.sample(population, pages - latest_pages)
    return [page * 100 for page in latest + sampled]


def _select_difficulty(item: dict[str, Any]) -> dict[str, Any] | None:
    choices = [x for x in item.get("ChildrenBeatmaps", []) if int(x.get("Mode", -1)) == 0]
    if not choices:
        return None
    set_id = int(item["SetID"])
    digest = hashlib.sha256(f"human-v2-target-star|{set_id}".encode()).digest()
    target = TARGET_STARS[int.from_bytes(digest[:2], "little") % len(TARGET_STARS)]
    return min(
        choices,
        key=lambda x: (
            abs(float(x.get("DifficultyRating", 0.0)) - target),
            int(x.get("BeatmapID", 0)),
        ),
    )


def _record(item: dict[str, Any]) -> dict[str, Any] | None:
    difficulty = _select_difficulty(item)
    if difficulty is None:
        return None
    return {
        "set_id": int(item["SetID"]),
        "beatmap_id": int(difficulty["BeatmapID"]),
        "expected_md5": str(difficulty.get("FileMD5", "")).lower(),
        "stars": float(difficulty.get("DifficultyRating", 0.0)),
        "difficulty_name": str(difficulty.get("DiffName", "")),
        "artist": str(item.get("Artist", "")),
        "title": str(item.get("Title", "")),
        "creator": str(item.get("Creator", "")),
        "last_update": str(item.get("LastUpdate", "")),
        "ranked_status": int(item.get("RankedStatus", 0)),
        "catalogue_source": SEARCH_ENDPOINT,
    }


def _allocation_key(record: dict[str, Any]) -> str:
    return hashlib.sha256(f"human-v2-allocation|{record['set_id']}".encode()).hexdigest()


def _download_one(record: dict[str, Any], output: Path) -> dict[str, Any]:
    split = str(record["split"])
    target = output / split / str(record["set_id"]) / f"{record['beatmap_id']}.osu"
    payload = target.read_bytes() if target.is_file() else _bytes_get(
        CHART_ENDPOINT.format(beatmap_id=record["beatmap_id"])
    )
    actual_md5 = hashlib.md5(payload).hexdigest()
    actual_sha256 = hashlib.sha256(payload).hexdigest()
    expected = str(record.get("expected_md5", "")).lower()
    if expected and actual_md5 != expected:
        raise ValueError(
            f"revision mismatch b={record['beatmap_id']}: expected {expected}, got {actual_md5}"
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.is_file():
        target.write_bytes(payload)
    return {
        **record,
        "path": str(target.relative_to(ROOT)),
        "bytes": len(payload),
        "md5": actual_md5,
        "sha256": actual_sha256,
        "status": "verified",
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build a preregistered, mapset-independent ranked human-null corpus."
    )
    parser.add_argument("--total", type=int, default=7000)
    parser.add_argument("--development", type=int, default=1000)
    parser.add_argument("--calibration", type=int, default=3000)
    parser.add_argument("--latest-pages", type=int, default=20)
    parser.add_argument("--catalogue-pages", type=int, default=520)
    parser.add_argument("--seed", type=int, default=20260713)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "human_v2")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "data" / "manifests" / "human_v2_preregistered.json",
    )
    args = parser.parse_args()
    if args.development + args.calibration >= args.total:
        raise SystemExit("development + calibration must leave a non-empty final_test split")

    pages = (args.total + 99) // 100 + 6
    offsets = _page_offsets(args.seed, pages, args.latest_pages, args.catalogue_pages)
    excluded = _excluded_set_ids()
    records_by_set: dict[int, dict[str, Any]] = {}
    for index, offset in enumerate(offsets, 1):
        query = urllib.parse.urlencode(
            {
                "status": 1,
                "mode": 0,
                "amount": 100,
                "offset": offset,
                "sort": "ranked_desc",
            }
        )
        rows = _json_get(f"{SEARCH_ENDPOINT}?{query}")
        for item in rows:
            set_id = int(item["SetID"])
            if set_id in excluded or set_id in records_by_set:
                continue
            record = _record(item)
            if record is not None:
                record["catalogue_offset"] = offset
                records_by_set[set_id] = record
        print(f"catalogue {index:03d}/{len(offsets):03d}: offset={offset}, unique={len(records_by_set)}", flush=True)
    if len(records_by_set) < args.total:
        raise SystemExit(f"Only found {len(records_by_set)} eligible sets; requested {args.total}")

    selected = sorted(records_by_set.values(), key=_allocation_key)[: args.total]
    for index, record in enumerate(selected):
        if index < args.development:
            record["split"] = "development"
        elif index < args.development + args.calibration:
            record["split"] = "calibration"
        else:
            record["split"] = "final_test"

    completed: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(_download_one, record, args.output): record for record in selected}
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            record = futures[future]
            try:
                completed.append(future.result())
            except Exception as exc:
                errors.append({**record, "status": "error", "error": f"{type(exc).__name__}: {exc}"})
            if index % 100 == 0 or index == len(selected):
                print(f"charts {index:05d}/{len(selected):05d}: verified={len(completed)}, errors={len(errors)}", flush=True)

    completed.sort(key=lambda x: (x["split"], int(x["set_id"])))
    manifest = {
        "schema_version": 1,
        "protocol": "preregistered before v0.3 learned-model fitting",
        "independence_unit": "BeatmapSetID; exactly one osu!standard difficulty per set",
        "selection": {
            "seed": args.seed,
            "total_requested": args.total,
            "development_requested": args.development,
            "calibration_requested": args.calibration,
            "final_test_requested": args.total - args.development - args.calibration,
            "latest_pages": args.latest_pages,
            "catalogue_pages": args.catalogue_pages,
            "offsets": offsets,
            "difficulty_targets": TARGET_STARS,
            "excluded_set_ids": sorted(excluded),
        },
        "source": {
            "catalogue": SEARCH_ENDPOINT,
            "chart": CHART_ENDPOINT,
            "catalogue_documentation": "https://mirror.hinamizawa.ai/docs/beatmap-search",
        },
        "split_policy": (
            "Sort the selected unique sets by SHA256('human-v2-allocation|' + SetID); "
            "first development, then calibration, then final_test. final_test must not be "
            "opened by training or threshold-selection code."
        ),
        "records": completed,
        "errors": errors,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(args.manifest)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
