from __future__ import annotations

import argparse
import io
import json
import time
import urllib.request
import zipfile
from pathlib import Path


USER_AGENT = "osu-ai-detector-research/0.1 (reproducible academic/community analysis)"
# Hinai documents n=0 as the highest-priority no-video form. It is materially
# smaller than relying on a mirror's default archive variant.
MIRROR = "https://mirror.hinamizawa.ai/api/v1/hinai/d/{set_id}?n=0"


def ids_from_file(path: Path) -> list[int]:
    result = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            result.append(int(stripped))
    return result


def download(set_id: int, output: Path, retries: int = 3) -> dict:
    destination = output / str(set_id)
    existing = list(destination.glob("*.osu")) if destination.exists() else []
    if existing:
        return {"set_id": set_id, "status": "cached", "maps": len(existing)}

    request = urllib.request.Request(MIRROR.format(set_id=set_id), headers={"User-Agent": USER_AGENT})
    error = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                payload = response.read()
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                members = [name for name in archive.namelist() if name.lower().endswith(".osu")]
                destination.mkdir(parents=True, exist_ok=True)
                for index, name in enumerate(members):
                    # Archive names are untrusted. Use a generated local name and
                    # preserve only the chart bytes needed by this project.
                    target = destination / f"{set_id}_{index:02d}.osu"
                    target.write_bytes(archive.read(name))
            return {"set_id": set_id, "status": "downloaded", "maps": len(members), "bytes": len(payload)}
        except Exception as exc:  # network/zip failures are recorded in the manifest
            error = str(exc)
            time.sleep(1.5 * (attempt + 1))
    return {"set_id": set_id, "status": "error", "error": error}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", type=Path, default=Path("data/manifests/human_ranked_set_ids.txt"))
    parser.add_argument("--output", type=Path, default=Path("data/raw/human_ranked"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    set_ids = ids_from_file(args.ids)
    if args.limit:
        set_ids = set_ids[: args.limit]
    results = []
    for index, set_id in enumerate(set_ids, 1):
        result = download(set_id, args.output)
        results.append(result)
        print(f"[{index:03d}/{len(set_ids):03d}] {set_id}: {result['status']} ({result.get('maps', 0)} maps)", flush=True)

    manifest = {
        "source": "hinai public mirror API",
        "source_url": "https://mirror.hinamizawa.ai/docs/beatmap-download",
        "selection": str(args.ids),
        "results": results,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "download_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 1 if any(result["status"] == "error" for result in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
