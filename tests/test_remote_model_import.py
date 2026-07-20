from __future__ import annotations

import io
import tarfile

import pytest

from scripts.import_remote_model_results import _safe_members
from scripts import evaluate_frozen_system as evaluator
from scripts import prepare_external_evaluation_manifests as portable


def test_model_archive_rejects_traversal_before_extraction(tmp_path) -> None:
    path = tmp_path / "malicious.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        payload = b"bad"
        member = tarfile.TarInfo("../escape")
        member.size = len(payload)
        archive.addfile(member, io.BytesIO(payload))
    with tarfile.open(path, "r:gz") as archive:
        with pytest.raises(ValueError, match="unsafe archive member"):
            _safe_members(archive)


def test_model_archive_rejects_links_before_extraction(tmp_path) -> None:
    path = tmp_path / "link.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        member = tarfile.TarInfo("src/osu_ai_detector/models/content_v2.json")
        member.type = tarfile.SYMTYPE
        member.linkname = "../../outside"
        archive.addfile(member)
    with tarfile.open(path, "r:gz") as archive:
        with pytest.raises(ValueError, match="unsafe archive member"):
            _safe_members(archive)


def test_model_archive_rejects_incomplete_payload(tmp_path) -> None:
    path = tmp_path / "incomplete.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        payload = b"{}"
        member = tarfile.TarInfo("src/osu_ai_detector/models/content_v2.json")
        member.size = len(payload)
        archive.addfile(member, io.BytesIO(payload))
    with tarfile.open(path, "r:gz") as archive:
        with pytest.raises(ValueError, match="incomplete"):
            _safe_members(archive)


def test_legacy_reflection_name_maps_to_frozen_canonical_variant() -> None:
    assert evaluator._canonical_variant("global_reflect_x") == "global_reflection"
    assert "global_reflection" in evaluator.REQUIRED_STRESS_VARIANTS


def test_public_manifest_paths_are_canonicalized_and_contained(tmp_path, monkeypatch) -> None:
    chart = tmp_path / "data" / "case.osu"
    chart.parent.mkdir()
    chart.write_text("osu file format v14\n", encoding="utf-8")
    monkeypatch.setattr(portable, "ROOT", tmp_path)
    value = portable._portable({"local": {"path": "data\\case.osu"}})
    assert value["local"]["path"] == "project://data/case.osu"
    with pytest.raises(SystemExit, match="Unsafe"):
        portable._portable({"path": "../outside.osu"})


def test_all_evaluator_path_fields_and_lists_are_portable(tmp_path, monkeypatch) -> None:
    files = {}
    for name in ("output.osu", "audio.ogg", "reference.osu", "parent.json", "alternate.osu"):
        path = tmp_path / "data" / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("test\n", encoding="utf-8")
        files[name] = path
    monkeypatch.setattr(portable, "ROOT", tmp_path)

    value = portable._portable(
        {
            "output": r"data\output.osu",
            "audio": r"data\audio.ogg",
            "reference": r"data\reference.osu",
            "parent_generation_manifest": r"data\parent.json",
            "source": r"data\reference.osu",
            "all_paths": [r"data\alternate.osu"],
        }
    )

    assert value == {
        "output": "project://data/output.osu",
        "audio": "project://data/audio.ogg",
        "reference": "project://data/reference.osu",
        "parent_generation_manifest": "project://data/parent.json",
        "source": "project://data/reference.osu",
        "all_paths": ["project://data/alternate.osu"],
    }
