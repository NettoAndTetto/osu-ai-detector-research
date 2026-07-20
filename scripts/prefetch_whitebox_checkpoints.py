#!/usr/bin/env python3
"""Prefetch the five immutable Mapperatorinator white-box checkpoints."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


CHECKPOINTS = (
    ("OliBomby/Mapperatorinator-v29.1", "656db0cd04a8a6a77d94a96e7af89810fb6de5ef"),
    ("OliBomby/Mapperatorinator-v30", "a4c6e6e69c055711c2293d63161c0e52980e56a1"),
    ("OliBomby/Mapperatorinator-v31", "12772791b862b97a11153aa766b2481afa5dda11"),
    ("OliBomby/Mapperatorinator-v32", "74f22583400d259bf424819e11027c17933efe54"),
    ("OliBomby/Mapperatorinator-v32-mini", "7807f0dc70cab671be012e1f5ddf945b0b8b7278"),
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-home", type=Path, required=True)
    args = parser.parse_args()
    hf_home = args.hf_home.resolve()
    hf_home.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(hf_home)
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

    from huggingface_hub import snapshot_download

    for repo_id, revision in CHECKPOINTS:
        print(f"START {repo_id}@{revision}", flush=True)
        path = snapshot_download(
            repo_id=repo_id,
            revision=revision,
            local_files_only=False,
        )
        resolved = Path(path).resolve()
        if resolved.name != revision:
            raise RuntimeError(
                f"snapshot path does not end in the requested revision: {resolved}"
            )
        print(f"OK {repo_id}@{revision} {resolved}", flush=True)
    print("COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
