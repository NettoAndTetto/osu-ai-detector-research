from __future__ import annotations

import json
from pathlib import Path

import pytest

from osu_ai_detector.corpus_integrity import CorpusIntegrityError
from osu_ai_detector.human_stress_integrity import (
    TRANSFORMS,
    verify_human_stress_manifest,
)


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/manifests/paired_v3_human_stress.json"


def test_live_paired_human_stress_is_exact_and_nonempty() -> None:
    rows = verify_human_stress_manifest(MANIFEST, project_root=ROOT)
    assert len(rows) == 240
    assert len({int(row["set_id"]) for row in rows}) == 40
    assert {row["variant"] for row in rows} == set(TRANSFORMS)
    assert all(row["label"] == "human" and int(row["objects"]) > 0 for row in rows)


def test_paired_human_stress_rejects_a_self_declared_hash_change(tmp_path: Path) -> None:
    value = json.loads(MANIFEST.read_text(encoding="utf-8"))
    value["records"][0]["output_sha256"] = "0" * 64
    changed = tmp_path / "changed-human-stress.json"
    changed.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(CorpusIntegrityError, match="output SHA-256 mismatch"):
        verify_human_stress_manifest(changed, project_root=ROOT)


def test_paired_human_stress_supports_explicit_cross_host_rebase(tmp_path: Path) -> None:
    value = json.loads(MANIFEST.read_text(encoding="utf-8"))

    def remote(path: str) -> str:
        return "X:/frozen-project/" + path.replace("\\", "/")

    for parent in value["generation_manifests"]:
        parent["path"] = remote(parent["path"])
    for row in value["records"]:
        for field in ("source", "output", "parent_generation_manifest"):
            row[field] = remote(row[field])
    changed = tmp_path / "remote-human-stress.json"
    changed.write_text(json.dumps(value), encoding="utf-8")
    rows = verify_human_stress_manifest(
        changed,
        project_root=ROOT,
        path_prefix_maps=(("X:/frozen-project", str(ROOT)),),
    )
    assert len(rows) == 240
