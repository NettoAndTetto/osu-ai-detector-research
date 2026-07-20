#!/usr/bin/env python3
"""Rebind an already materialised final-audio manifest to a new freeze.

Only freeze/source-code lineage fields and ``complete`` are changed. The
3000 preregistered records and every chart/audio descriptor remain untouched;
the normal final-audio builder must subsequently re-audit and reseal them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping


def _object(value: Any, description: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{description} is not an object")
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()

    freeze_raw = args.freeze.read_bytes()
    freeze = _object(json.loads(freeze_raw), "freeze")
    payload = _object(freeze.get("payload"), "freeze payload")
    artifacts = _object(payload.get("artifacts"), "freeze artifacts")
    critical = artifacts.get("critical_sources")
    if not isinstance(critical, list):
        raise ValueError("critical sources is not a list")
    builder = next(
        (
            _object(item, "critical source")
            for item in critical
            if isinstance(item, Mapping) and item.get("role") == "final_audio_builder"
        ),
        None,
    )
    if builder is None:
        raise ValueError("freeze is missing the final audio builder")
    manifest = dict(
        _object(json.loads(args.manifest.read_text(encoding="utf-8")), "manifest")
    )
    records = manifest.get("records")
    if (
        manifest.get("source_split") != "final_test"
        or int(manifest.get("selected_records", 0)) != 3000
        or not isinstance(records, list)
        or len(records) != 3000
    ):
        raise ValueError("refusing to rebind a malformed or non-3000 final manifest")
    payload_sha256 = str(freeze.get("payload_sha256") or "")
    builder_sha256 = str(builder.get("sha256") or "")
    if len(payload_sha256) != 64 or len(builder_sha256) != 64:
        raise ValueError("freeze is missing required SHA-256 lineage")

    manifest["evaluation_freeze_file_sha256"] = hashlib.sha256(freeze_raw).hexdigest()
    manifest["evaluation_freeze_payload_sha256"] = payload_sha256
    manifest["final_audio_builder_sha256"] = builder_sha256
    manifest["complete"] = False
    data = (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".manifest.rebind.", suffix=".tmp", dir=args.manifest.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, args.manifest)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
    print(f"rebound_payload={payload_sha256} records=3000 complete=false")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
