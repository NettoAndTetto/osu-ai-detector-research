from __future__ import annotations

"""Validate every preregistered LoRA snapshot from an offline HF cache."""

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--hf-home", type=Path, required=True)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()

    os.environ["HF_HOME"] = str(args.hf_home.resolve())
    os.environ["HUGGINGFACE_HUB_CACHE"] = str((args.hf_home / "hub").resolve())
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from huggingface_hub import snapshot_download

    manifest = _object(args.manifest)
    adapters = manifest.get("adapters")
    if manifest.get("schema_version") != 1 or not isinstance(adapters, list):
        raise ValueError("invalid LoRA preregistration manifest")
    if len(adapters) != 4 or manifest.get("expected_outputs_total") != 80:
        raise ValueError("LoRA preregistration is not the frozen four-adapter cohort")

    validated: list[dict[str, Any]] = []
    for index, adapter in enumerate(adapters):
        if not isinstance(adapter, dict):
            raise ValueError(f"adapter {index} is not an object")
        repository = str(adapter.get("repository") or "")
        revision = str(adapter.get("revision") or "").casefold()
        expected_sha = str(adapter.get("adapter_weight_sha256") or "").casefold()
        expected_bytes = adapter.get("adapter_weight_bytes")
        snapshot = Path(
            snapshot_download(
                repo_id=repository,
                revision=revision,
                local_files_only=True,
            )
        ).resolve()
        weight = snapshot / "adapter_model.safetensors"
        observed_sha = _sha256(weight)
        observed_bytes = weight.stat().st_size
        if observed_sha != expected_sha or observed_bytes != expected_bytes:
            raise ValueError(f"adapter snapshot identity mismatch: {repository}@{revision}")
        validated.append(
            {
                "name": adapter.get("name"),
                "repository": repository,
                "revision": revision,
                "adapter_weight_sha256": observed_sha,
                "adapter_weight_bytes": observed_bytes,
                "snapshot": str(snapshot),
            }
        )

    receipt = {
        "schema_version": 1,
        "status": "verified_offline",
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": _sha256(args.manifest),
        "hf_home": str(args.hf_home.resolve()),
        "adapters": validated,
    }
    if args.receipt:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(args.receipt)
    else:
        print(json.dumps(receipt, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
