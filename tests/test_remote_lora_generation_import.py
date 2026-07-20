from __future__ import annotations

import io
import tarfile
from pathlib import Path

import pytest

from scripts.import_remote_lora_generation import (
    REMOTE_SOURCE,
    _relative_remote,
    _safe_members,
    _sample_matches_manifest,
)
from scripts.validate_remote_lora_generation import _json_ready


def test_lora_remote_source_rebase_is_prefix_bound() -> None:
    value = REMOTE_SOURCE + "/821400/reference.osu"
    assert _relative_remote(value, REMOTE_SOURCE, "source") == "821400/reference.osu"
    with pytest.raises(ValueError, match="outside"):
        _relative_remote(REMOTE_SOURCE + "-evil/821400/reference.osu", REMOTE_SOURCE, "source")
    with pytest.raises(ValueError, match="unsafe"):
        _relative_remote(REMOTE_SOURCE + "/../escape", REMOTE_SOURCE, "source")


def test_lora_archive_validator_rejects_traversal_before_extraction(tmp_path) -> None:
    path = tmp_path / "malicious.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        info = tarfile.TarInfo("../escape")
        payload = b"bad"
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    with tarfile.open(path, "r:gz") as archive:
        with pytest.raises(ValueError, match="unsafe archive path"):
            _safe_members(archive)


def test_lora_validation_audit_serializes_paths_but_rejects_unknown_objects() -> None:
    assert _json_ready({"nested": [Path("manifest.json"), (1, True)]}) == {
        "nested": ["manifest.json", [1, True]]
    }
    with pytest.raises(TypeError, match="unsupported"):
        _json_ready(object())


def test_cached_manifest_accepts_only_original_generated_status_delta() -> None:
    generated = {"status": "generated", "set_id": 1, "seed": 505, "sha256": "a" * 64}
    cached = generated | {"status": "cached"}
    assert _sample_matches_manifest(generated, cached)
    assert _sample_matches_manifest(generated, generated)
    assert not _sample_matches_manifest(generated | {"seed": 606}, cached)
    assert not _sample_matches_manifest(cached, generated)
