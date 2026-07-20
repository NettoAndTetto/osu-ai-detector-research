from __future__ import annotations

"""Fail-closed validation for the four remote LoRA robustness generations."""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


MANIFEST_NAMES = (
    "paired_v3_v30-current_lora-2025_external_generation.json",
    "paired_v3_v30-current_lora-kroytz_external_generation.json",
    "paired_v3_v32-current_lora-kroytz_external_generation.json",
    "paired_v3_v32-current_lora-voxell_external_generation.json",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_ready(value: Any) -> Any:
    """Convert the validator audit to JSON without masking unknown types."""

    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    raise TypeError(f"unsupported validation-audit value: {type(value).__name__}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    root = args.workspace.resolve()
    sys.path.insert(0, str(root / "src"))

    from osu_ai_detector.corpus_integrity import verify_generation_manifests
    from osu_ai_detector.evaluation_freeze import (
        project_token,
        validate_lora_robustness_manifest,
    )

    paths = [root / "data/manifests" / name for name in MANIFEST_NAMES]
    rows = verify_generation_manifests(paths, project_root=root)
    if len(rows) != 80:
        raise ValueError(f"expected 80 verified LoRA rows, observed {len(rows)}")
    descriptors: list[dict[str, Any]] = []
    for index, path in enumerate(paths, 1):
        descriptors.append(
            {
                "role": f"lora_robustness_child_{index}",
                "token": project_token(root, path),
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
            }
        )
    audit = validate_lora_robustness_manifest(root, descriptors)
    receipt = {
        "schema_version": 1,
        "status": "verified_complete",
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "workspace": str(root),
        "manifests": descriptors,
        "verified_rows": len(rows),
        "audit": _json_ready(audit),
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(args.receipt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
