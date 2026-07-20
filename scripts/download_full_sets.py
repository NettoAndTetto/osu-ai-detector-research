from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
import urllib.request
import zipfile
from pathlib import Path


USER_AGENT = "osu-ai-detector-research/0.2 (dataset provenance audit)"
MIRROR = "https://mirror.hinamizawa.ai/api/v1/hinai/d/{set_id}?n=0"
KEPT_SUFFIXES = {".osu", ".mp3", ".ogg", ".wav", ".flac"}


def sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def ids_from_file(path: Path) -> list[int]:
    result: list[int] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            result.append(int(line))
    return result


def _safe_members(archive: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    return [
        info
        for info in archive.infolist()
        if not info.is_dir() and Path(info.filename).suffix.lower() in KEPT_SUFFIXES
    ]


def _extract(payload: bytes, destination: Path) -> list[dict[str, object]]:
    destination.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    used_names: set[str] = set()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for index, info in enumerate(_safe_members(archive)):
            data = archive.read(info)
            original_name = Path(info.filename).name
            local_name = original_name
            if not local_name or local_name.casefold() in used_names:
                local_name = f"{index:03d}_{original_name or 'unnamed'}"
            used_names.add(local_name.casefold())
            target = destination / local_name
            target.write_bytes(data)
            records.append(
                {
                    "archive_name": info.filename,
                    "local_name": local_name,
                    "bytes": len(data),
                    "sha256": sha256(data),
                }
            )
    return records


def download_set(set_id: int, output: Path, archives: Path, retries: int) -> dict[str, object]:
    archive_path = archives / f"{set_id}.osz"
    destination = output / str(set_id)
    if archive_path.is_file() and destination.is_dir() and list(destination.glob("*.osu")):
        payload = archive_path.read_bytes()
        return {
            "set_id": set_id,
            "status": "cached",
            "source_url": MIRROR.format(set_id=set_id),
            "archive": str(archive_path),
            "archive_bytes": len(payload),
            "archive_sha256": sha256(payload),
            "files": _extract(payload, destination),
        }

    request = urllib.request.Request(
        MIRROR.format(set_id=set_id), headers={"User-Agent": USER_AGENT}
    )
    last_error: str | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                payload = response.read()
            # Validate before committing a downloaded archive.
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                if not _safe_members(archive):
                    raise ValueError("archive has no supported chart/audio files")
            archives.mkdir(parents=True, exist_ok=True)
            archive_path.write_bytes(payload)
            return {
                "set_id": set_id,
                "status": "downloaded",
                "source_url": MIRROR.format(set_id=set_id),
                "archive": str(archive_path),
                "archive_bytes": len(payload),
                "archive_sha256": sha256(payload),
                "files": _extract(payload, destination),
            }
        except Exception as exc:  # network failures belong in the manifest
            last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(1.5 * (attempt + 1))
    return {"set_id": set_id, "status": "error", "error": last_error}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download revision-pinned .osz snapshots and safely extract chart/audio files."
    )
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()

    set_ids = ids_from_file(args.ids)
    if args.limit is not None:
        set_ids = set_ids[: args.limit]

    results = []
    for index, set_id in enumerate(set_ids, 1):
        result = download_set(set_id, args.output, args.archives, args.retries)
        results.append(result)
        print(
            f"[{index:03d}/{len(set_ids):03d}] {set_id}: {result['status']} "
            f"({len(result.get('files', []))} files)",
            flush=True,
        )

    manifest = {
        "schema_version": 1,
        "selection_file": str(args.ids),
        "source": "Hinai public mirror no-video archive endpoint",
        "source_documentation": "https://mirror.hinamizawa.ai/docs/beatmap-download",
        "note": (
            "Hashes pin the exact bytes retrieved. A pinned mirror snapshot is not by itself "
            "proof that an incident label applies to that revision; see incident_provenance.json."
        ),
        "results": results,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return 1 if any(item["status"] == "error" for item in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
