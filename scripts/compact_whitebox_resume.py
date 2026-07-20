from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

try:
    import resource
except ImportError:  # pragma: no cover - Windows development host
    resource = None  # type: ignore[assignment]


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.extract_whitebox_corpus import _ResumeStore  # noqa: E402


def _available_memory_kib() -> int | None:
    path = Path("/proc/meminfo")
    if not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1])
    return None


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Sequentially build bounded white-box resume indexes and collapse "
            "legacy full-row supersession journals. No model is loaded."
        )
    )
    parser.add_argument("output", type=Path, nargs="+")
    parser.add_argument("--min-available-gib", type=float, default=16.0)
    args = parser.parse_args()
    minimum_kib = int(args.min_available_gib * 1024 * 1024)
    for output in args.output:
        available = _available_memory_kib()
        if available is not None and available < minimum_kib:
            raise SystemExit(
                f"refusing compaction with only {available / 1024 / 1024:.2f} GiB "
                f"available (minimum {args.min_available_gib:.2f} GiB)"
            )
        store = _ResumeStore(output)
        try:
            rows = len(store)
            store.compact_journals()
        finally:
            store.close()
        gc.collect()
        peak_kib = (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if resource is not None
            else 0
        )
        print(
            f"compacted {output.resolve()} rows={rows} "
            f"peak_rss_mib={peak_kib / 1024:.1f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
