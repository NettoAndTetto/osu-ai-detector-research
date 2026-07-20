from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import pytest

from scripts.import_remote_current_generation import (
    REMOTE_SOURCE,
    _relative_remote,
    _safe_members,
)
from osu_ai_detector.corpus_integrity import (
    CorpusIntegrityError,
    verify_generation_manifests,
)
from osu_ai_detector.registered_attrition import CURRENT_REMOTE_ATTRITIONS


ROOT = Path(__file__).resolve().parents[1]


def test_remote_path_rebase_is_prefix_bound() -> None:
    value = REMOTE_SOURCE + "/8517/audio.mp3"
    assert _relative_remote(value, REMOTE_SOURCE, "audio") == "8517/audio.mp3"
    with pytest.raises(ValueError, match="outside"):
        _relative_remote(REMOTE_SOURCE + "-evil/8517/audio.mp3", REMOTE_SOURCE, "audio")
    with pytest.raises(ValueError, match="unsafe"):
        _relative_remote(REMOTE_SOURCE + "/../escape", REMOTE_SOURCE, "audio")


def test_archive_validator_rejects_traversal_before_extraction(tmp_path) -> None:
    path = tmp_path / "malicious.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        info = tarfile.TarInfo("../escape")
        payload = b"bad"
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    with tarfile.open(path, "r:gz") as archive:
        with pytest.raises(ValueError, match="unsafe archive path"):
            _safe_members(archive)


def test_imported_current_generations_are_byte_registered_and_core_verified() -> None:
    paths = [
        ROOT / "data/manifests/paired_v3_v32-current-2026-05-18_generation.json",
        ROOT / "data/manifests/paired_v3_v32-mini-current-2026-05-18_generation.json",
    ]
    rows = verify_generation_manifests(paths, project_root=ROOT)
    assert len(rows) == 239
    assert sum(row["_config"] == "v32" for row in rows) == 119
    assert sum(row["_config"] == "v32-mini" for row in rows) == 120
    assert [entry["usable_record_count"] for entry in CURRENT_REMOTE_ATTRITIONS] == [
        119,
        120,
        20,
        20,
        20,
        20,
    ]


def test_imported_lora_generations_are_byte_registered_and_core_verified() -> None:
    names = (
        "paired_v3_v30-current_lora-2025_external_generation.json",
        "paired_v3_v30-current_lora-kroytz_external_generation.json",
        "paired_v3_v32-current_lora-kroytz_external_generation.json",
        "paired_v3_v32-current_lora-voxell_external_generation.json",
    )
    rows = verify_generation_manifests(
        [ROOT / "data/manifests" / name for name in names], project_root=ROOT
    )
    assert len(rows) == 80
    assert sum(row["_config"] == "v30" for row in rows) == 40
    assert sum(row["_config"] == "v32" for row in rows) == 40
    lora = CURRENT_REMOTE_ATTRITIONS[-4:]
    assert [entry["validation_role"] for entry in lora] == [
        f"lora_robustness_child_{index}" for index in range(1, 5)
    ]
    assert {entry["validation_kind"] for entry in lora} == {"aggregate_lora"}


def test_modified_current_transfer_claim_is_not_treated_as_registered(tmp_path) -> None:
    source = (
        ROOT / "data/manifests/paired_v3_v32-mini-current-2026-05-18_generation.json"
    )
    value = json.loads(source.read_text(encoding="utf-8"))
    value["remote_transfer"]["archive_sha256"] = "0" * 64
    modified = tmp_path / source.name
    modified.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(CorpusIntegrityError, match="not in the closed registry"):
        verify_generation_manifests([modified], project_root=ROOT)
