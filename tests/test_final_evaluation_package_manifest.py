from __future__ import annotations

import json
from pathlib import Path

from scripts import build_final_evaluation_package_manifest as package_manifest


def _write(path: Path, value: bytes = b"x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(value)


def test_package_manifest_is_exact_and_excludes_recovery_state(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    state = tmp_path / "state"
    payload_sha = "a" * 64
    freeze = workspace / "artifacts/final-evaluation-freeze.json"
    _write(freeze, json.dumps({"payload_sha256": payload_sha}).encode())
    for relative in package_manifest.WORKSPACE_MEMBERS:
        if relative != "artifacts/final-evaluation-freeze.json":
            _write(workspace / relative)
    claim = (
        workspace
        / "artifacts/.evaluation_claims"
        / f"{payload_sha}.final-evaluation.claim.json"
    )
    _write(claim)
    _write(workspace / "artifacts/.evaluation_claims/old.final-evaluation.claim.json")
    _write(workspace / "artifacts/final_evaluation/.checkpoints/raw.bin")
    for relative in package_manifest.STATE_MEMBERS:
        _write(state / relative)

    manifest = package_manifest.build_manifest(workspace=workspace, state=state)

    names = [entry["archive_name"] for entry in manifest["members"]]
    assert manifest["freeze_payload_sha256"] == payload_sha
    assert manifest["recovery_checkpoints_included"] is False
    assert manifest["historical_claims_included"] is False
    assert f"artifacts/.evaluation_claims/{payload_sha}.final-evaluation.claim.json" in names
    assert all(".checkpoints" not in name for name in names)
    assert all("old.final-evaluation.claim.json" not in name for name in names)
