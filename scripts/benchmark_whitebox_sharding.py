from __future__ import annotations

"""Small deterministic benchmark for candidate white-box sample sharding."""

import argparse
import concurrent.futures
import gzip
import json
import multiprocessing
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import evaluate_frozen_system as evaluator  # noqa: E402


def _records(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--chart", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--shards", type=int, default=3)
    args = parser.parse_args()
    if args.samples < 1 or not 1 <= args.shards <= args.samples:
        raise SystemExit("invalid sample/shard count")

    envelope = json.loads(args.freeze.read_text(encoding="utf-8"))
    payload = envelope["payload"]
    gate = {"payload": payload}
    checkpoint = "v31"
    frozen = evaluator._checkpoint_rows(gate)[checkpoint]
    extraction = payload["protocol"]["whitebox_extraction"]
    model_descriptor = next(
        row
        for row in payload["artifacts"]["production_models"]
        if row["role"] == "whitebox"
    )
    model_path = evaluator.resolve_project_token(ROOT, model_descriptor["token"])
    model = json.loads(model_path.read_text(encoding="utf-8"))
    identity = model["calibration"]["required_checkpoint_identities"][checkpoint]
    search_protocol = extraction["required_search_protocol"]
    search_hash = extraction["required_search_protocol_sha256"]
    benchmark_selection = dict(search_protocol["candidate_interval_selection"]) | {
        "intervals_ms": [[0, 45_000]]
    }
    samples = [
        {
            "sample_id": f"benchmark-{index:03d}",
            "chart_path": str(args.chart.resolve()),
            "audio_path": str(args.audio.resolve()),
            "intervals": [[0, 45_000]],
            "selection": benchmark_selection,
            "selection_error": None,
        }
        for index in range(args.samples)
    ]
    common = {
        "checkpoint": checkpoint,
        "frozen": dict(frozen),
        "expected_identity": dict(identity),
        "snapshot": str(args.snapshot.resolve()),
        "vendor_root": str((ROOT / "vendor" / "Mapperatorinator").resolve()),
        "extraction": dict(extraction),
        "frozen_search_protocol": search_protocol,
        "frozen_search_protocol_hash": search_hash,
    }
    args.work.mkdir(parents=True, exist_ok=False)

    sequential_payload = dict(common) | {
        "shard_index": 0,
        "shard_count": 1,
        "sample_offset": 0,
        "samples": samples,
        "output": str(args.work / "sequential.jsonl.gz"),
    }
    started = time.perf_counter()
    sequential = evaluator._score_one_whitebox_checkpoint_to_path(sequential_payload)
    sequential_seconds = time.perf_counter() - started

    shard_payloads = []
    for shard_index, (offset, rows) in enumerate(
        evaluator._contiguous_whitebox_shards(samples, args.shards)
    ):
        shard_payloads.append(
            dict(common)
            | {
                "shard_index": shard_index,
                "shard_count": args.shards,
                "sample_offset": offset,
                "samples": rows,
                "output": str(args.work / f"parallel-{shard_index}.jsonl.gz"),
            }
        )
    started = time.perf_counter()
    context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.shards, mp_context=context
    ) as pool:
        completed = list(pool.map(evaluator._score_one_whitebox_checkpoint_to_path, shard_payloads))
    parallel_seconds = time.perf_counter() - started
    merged = evaluator._merge_whitebox_shard_transports(
        checkpoint=checkpoint,
        expected_records=args.samples,
        completed=completed,
        output=args.work / "parallel.jsonl.gz",
    )
    sequential_rows = _records(Path(sequential["output"]))
    parallel_rows = _records(Path(merged["output"]))
    if sequential_rows != parallel_rows:
        raise SystemExit("parallel output differs from sequential output")
    print(
        json.dumps(
            {
                "samples": args.samples,
                "shards": args.shards,
                "sequential_seconds": sequential_seconds,
                "parallel_seconds": parallel_seconds,
                "speedup": sequential_seconds / parallel_seconds,
                "outputs_identical": True,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
