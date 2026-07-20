from __future__ import annotations

"""Create an explicit immutable-input lock for generated training corpora."""

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from osu_ai_detector.generation_provenance import (  # noqa: E402
    GenerationProvenanceError,
    create_corpus_lock,
    sha256_file,
    write_corpus_lock,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Verify generated/stress corpus bytes and freeze their canonical lineage in a training lock. "
            "Create the lock only after the intended corpus is complete."
        )
    )
    parser.add_argument("--generation-manifest", type=Path, action="append", default=[])
    parser.add_argument("--stress-manifest", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        value = create_corpus_lock(
            generation_manifests=args.generation_manifest,
            stress_manifests=args.stress_manifest,
            project_root=ROOT,
        )
        write_corpus_lock(args.output, value)
    except (GenerationProvenanceError, FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"generation corpus lock failed closed: {exc}") from exc
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "sha256": sha256_file(args.output.resolve()),
                "manifests": len(value["manifests"]),
                "lineages": len(value["lineages"]),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
