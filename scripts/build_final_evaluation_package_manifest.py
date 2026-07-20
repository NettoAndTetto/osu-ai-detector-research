#!/usr/bin/env python3
"""Build the exact, checkpoint-free final-evaluation package member manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


SCHEMA = "osu-ai-detector.final-evaluation-package-manifest/v1"
WORKSPACE_MEMBERS = (
    "artifacts/final-evaluation-freeze.json",
    "artifacts/final-evaluation.authorization.json",
    "artifacts/final_evaluation/external.receipt.json",
    "artifacts/final_evaluation/external_rows.jsonl.gz",
    "artifacts/final_evaluation/external_summary.json",
    "artifacts/final_evaluation/evaluation_rows.jsonl.gz",
    "artifacts/final_evaluation/evaluation_summary.json",
    "artifacts/final_evaluation/evaluation_rows.csv",
    "artifacts/final_evaluation/EVALUATION_REPORT.md",
    "artifacts/final_evaluation/completion.seal.json",
    "data/whitebox_human_final_test/manifest.json",
    "data/whitebox_human_final_test/manifest.json.seal.json",
)
STATE_MEMBERS = (
    "freeze.log",
    "freeze.sha256",
    "freeze_created_utc.txt",
    "build-final-audio.log",
    "authorize.log",
    "evaluate.log",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8") + b"\n"


def _payload_sha(freeze_path: Path) -> str:
    value = json.loads(freeze_path.read_text(encoding="utf-8"))
    payload_sha = value.get("payload_sha256")
    if not isinstance(payload_sha, str) or len(payload_sha) != 64:
        raise ValueError("freeze lacks a canonical payload_sha256")
    return payload_sha


def _member(root: Path, relative: str, archive_name: str) -> dict[str, Any]:
    path = (root / relative).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"required package member is missing: {path}")
    size = path.stat().st_size
    if size <= 0:
        raise ValueError(f"required package member is empty: {path}")
    if ".checkpoints" in Path(archive_name).parts:
        raise ValueError("recovery checkpoints must never enter the delivery package")
    return {"archive_name": archive_name, "bytes": size}


def build_manifest(*, workspace: Path, state: Path) -> dict[str, Any]:
    workspace = workspace.resolve()
    state = state.resolve()
    payload_sha = _payload_sha(workspace / "artifacts/final-evaluation-freeze.json")
    claim = f"artifacts/.evaluation_claims/{payload_sha}.final-evaluation.claim.json"
    members = [
        _member(workspace, relative, relative) for relative in WORKSPACE_MEMBERS
    ]
    members.append(_member(workspace, claim, claim))
    members.extend(
        _member(state, relative, f"final-evaluation/{relative}")
        for relative in STATE_MEMBERS
    )
    archive_names = [entry["archive_name"] for entry in members]
    if len(archive_names) != len(set(archive_names)):
        raise ValueError("package member list contains duplicate archive names")
    return {
        "schema": SCHEMA,
        "freeze_payload_sha256": payload_sha,
        "recovery_checkpoints_included": False,
        "historical_claims_included": False,
        "members": members,
        "member_list_sha256": _sha256_bytes(
            _canonical_bytes([entry["archive_name"] for entry in members])
        ),
    }


def write_once(path: Path, value: Any) -> None:
    data = _canonical_bytes(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(f"package manifest already exists with different bytes: {path}")
        return
    handle, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = build_manifest(workspace=args.workspace, state=args.state)
    write_once(args.output, manifest)
    print(manifest["freeze_payload_sha256"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
