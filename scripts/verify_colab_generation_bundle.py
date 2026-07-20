"""Verify an extracted V32 Colab input bundle before generation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from colab_generation_contract import ContractError, verify_bundle_root


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Extracted bundle root.")
    args = parser.parse_args()
    try:
        contract = verify_bundle_root(args.root)
    except ContractError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(
        "Bundle OK: "
        f"{contract['generation']['stage']} | "
        f"{contract['generation']['expected_set_count']} sets | "
        f"{contract['generation']['expected_record_count']} planned records"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
