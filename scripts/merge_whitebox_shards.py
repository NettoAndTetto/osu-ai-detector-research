from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parent))

from extract_whitebox_corpus import _ResumeStore


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_metadata(path: Path) -> Mapping[str, Any]:
    meta_path = path.with_suffix(path.suffix + ".meta.json")
    value = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise ValueError(f"invalid shard metadata: {meta_path}")
    return value


def _write_json_atomic(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Deterministically merge bounded-memory white-box shard outputs."
    )
    parser.add_argument("--canonical", type=Path, required=True)
    parser.add_argument("--shard", type=Path, action="append", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--expected-samples", type=int, required=True)
    args = parser.parse_args()
    if args.expected_samples < 1:
        raise ValueError("--expected-samples must be positive")

    if len(set(map(Path.resolve, args.shard))) != len(args.shard):
        raise ValueError("duplicate --shard path")
    shard_metadata = [_read_metadata(path) for path in args.shard]
    shard_hashes: list[str] = []
    observed_indexes: set[int] = set()
    declared_counts: set[int] = set()
    for path, metadata in zip(args.shard, shard_metadata, strict=True):
        if metadata.get("checkpoint") != args.checkpoint:
            raise ValueError(f"checkpoint mismatch in shard metadata: {path}")
        shard_value = metadata.get("shard")
        if not isinstance(shard_value, Mapping):
            raise ValueError(f"missing shard contract in metadata: {path}")
        observed_indexes.add(int(shard_value.get("index", -1)))
        declared_counts.add(int(shard_value.get("count", -1)))
        digest = _sha256(path)
        if str(metadata.get("output_sha256") or "").casefold() != digest:
            raise ValueError(f"shard output hash mismatch: {path}")
        shard_hashes.append(digest)
    if declared_counts != {len(args.shard)}:
        raise ValueError(
            f"shard-count contract mismatch: declared={sorted(declared_counts)} "
            f"provided={len(args.shard)}"
        )
    if observed_indexes != set(range(len(args.shard))):
        raise ValueError(f"shard-index coverage mismatch: {sorted(observed_indexes)}")

    store = _ResumeStore(args.canonical)
    # SQLite imports each compressed shard in one transaction.  Reading the
    # shard directly avoids the previous full-file staging copy; a crash rolls
    # back the active shard, and a restart safely re-imports all external
    # shards before the atomic consolidated write.
    for shard in args.shard:
        store.ingest_source(shard)
    counts: Counter[str] = Counter()
    observed = 0
    for row in store.iter_rows():
        if row.get("checkpoint") != args.checkpoint:
            raise ValueError("canonical resume store contains another checkpoint")
        result = row.get("result")
        if not isinstance(result, Mapping):
            raise ValueError("canonical resume row lacks result mapping")
        counts[str(result.get("status"))] += 1
        observed += 1
    if observed != args.expected_samples:
        raise ValueError(
            f"merged coverage mismatch for {args.checkpoint}: "
            f"expected={args.expected_samples} observed={observed}"
        )
    store.write_consolidated(args.canonical)
    output_sha256 = _sha256(args.canonical)
    store.cleanup_after_consolidation()

    template = dict(shard_metadata[0])
    for field in ("shard", "output_sha256", "samples", "status_counts"):
        template.pop(field, None)
    template.update(
        {
            "output": str(args.canonical.resolve()),
            "output_sha256": output_sha256,
            "output_size_bytes": args.canonical.stat().st_size,
            "samples": observed,
            "status_counts": dict(sorted(counts.items())),
            "shard_merge": {
                "shards": len(args.shard),
                "shard_sha256": shard_hashes,
                "coverage_exact": True,
                "merge_order": "canonical sample_id",
            },
        }
    )
    _write_json_atomic(
        args.canonical.with_suffix(args.canonical.suffix + ".meta.json"), template
    )
    print(
        json.dumps(
            {
                "checkpoint": args.checkpoint,
                "samples": observed,
                "status_counts": dict(sorted(counts.items())),
                "output_sha256": output_sha256,
            },
            sort_keys=True,
        )
    )
    return 0 if not counts.get("error") else 1


if __name__ == "__main__":
    raise SystemExit(main())
