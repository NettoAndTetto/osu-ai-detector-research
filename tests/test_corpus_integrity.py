from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from osu_ai_detector.corpus_integrity import (
    CorpusIntegrityError,
    verify_generation_manifests,
    verify_stress_manifests,
)
from scripts.train_content_detector import _preregistered_heldout_ids


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, data: bytes) -> Path:
    path.write_bytes(data)
    return path


def _generation(tmp_path: Path) -> tuple[Path, dict]:
    output = _write(tmp_path / "generated.osu", b"generated")
    reference = _write(tmp_path / "reference.osu", b"reference")
    audio = _write(tmp_path / "audio.mp3", b"audio")
    value = {
        "schema_version": 2,
        "generator_repository": "https://example.invalid/mapperatorinator",
        "generator_commit": "1" * 40,
        "source_revision": "historical-test",
        "config": "v30",
        "corpus_variant": "v30-historical-test",
        "model_path": "example/v30",
        "model_revision": "2" * 40,
        "split": "development",
        "precision": "bf16",
        "seed_difficulties": [{"seed": 101, "difficulty": 4.2}],
        "seeds": [101],
        "difficulties": [4.2],
        "records": [
            {
                "status": "generated",
                "config": "v30",
                "source_revision": "historical-test",
                "model_path": "example/v30",
                "set_id": 7,
                "seed": 101,
                "difficulty": 4.2,
                "hitsounded": False,
                "output": str(output),
                "output_sha256": _sha(output),
                "reference": str(reference),
                "reference_sha256": _sha(reference),
                "audio": str(audio),
                "audio_sha256": _sha(audio),
                "range_ms": [1000, 46_000],
                "objects": 50,
            }
        ],
    }
    manifest = tmp_path / "generation.json"
    manifest.write_text(json.dumps(value), encoding="utf-8")
    return manifest, value


def test_generation_manifest_binds_every_artifact_and_lineage(tmp_path: Path) -> None:
    manifest, _ = _generation(tmp_path)
    row = verify_generation_manifests([manifest], project_root=tmp_path)[0]
    assert row["_manifest_sha256"] == _sha(manifest)
    assert row["_generator"] == "v30-historical-test"
    assert row["_model_revision"] == "2" * 40
    assert row["output_sha256"] == _sha(tmp_path / "generated.osu")
    assert row["_generation_lineage"]["generator"]["lora_path"] is None


def test_generation_manifest_can_rebase_frozen_windows_paths_without_mutation(
    tmp_path: Path,
) -> None:
    manifest, value = _generation(tmp_path)
    original_bytes = manifest.read_bytes()
    for field, name in (
        ("output", "generated.osu"),
        ("reference", "reference.osu"),
        ("audio", "audio.mp3"),
    ):
        value["records"][0][field] = "D:\\frozen-corpus\\" + name
    manifest.write_text(json.dumps(value), encoding="utf-8")
    frozen_bytes = manifest.read_bytes()

    row = verify_generation_manifests(
        [manifest],
        project_root=tmp_path,
        path_prefix_maps=(("D:/frozen-corpus", str(tmp_path)),),
    )[0]

    assert Path(row["_output_path"]) == tmp_path / "generated.osu"
    assert Path(row["_reference_path"]) == tmp_path / "reference.osu"
    assert Path(row["_audio_path"]) == tmp_path / "audio.mp3"
    assert manifest.read_bytes() == frozen_bytes
    assert frozen_bytes != original_bytes


def test_project_lineage_is_identical_after_cross_platform_rebase(tmp_path: Path) -> None:
    first = tmp_path / "windows-copy"
    second = tmp_path / "linux-copy"
    first.mkdir()
    second.mkdir()
    manifest, value = _generation(first)
    for field, name in (
        ("output", "generated.osu"),
        ("reference", "reference.osu"),
        ("audio", "audio.mp3"),
    ):
        value["records"][0][field] = "D:\\frozen-project\\" + name
        (second / name).write_bytes((first / name).read_bytes())
    manifest.write_text(json.dumps(value), encoding="utf-8")
    second_manifest = second / manifest.name
    second_manifest.write_bytes(manifest.read_bytes())

    first_row = verify_generation_manifests(
        [manifest],
        project_root=first,
        path_prefix_maps=(("D:/frozen-project", str(first)),),
    )[0]
    second_row = verify_generation_manifests(
        [second_manifest],
        project_root=second,
        path_prefix_maps=(("D:/frozen-project", str(second)),),
    )[0]

    assert first_row["_generation_lineage"] == second_row["_generation_lineage"]
    assert first_row["_generation_lineage_sha256"] == second_row["_generation_lineage_sha256"]
    assert first_row["_generation_lineage"]["manifest"]["path"] == "project://generation.json"


def test_generation_manifest_binds_optional_lora_identity(tmp_path: Path) -> None:
    manifest, value = _generation(tmp_path)
    value.update(
        {
            "corpus_variant": "v32-lora-kroytz",
            "config": "v32",
            "model_path": "OliBomby/Mapperatorinator-v32",
            "lora_path": "OliBomby/Mapperatorinator-v32-LoRA-Kroytz",
            "lora_revision": "3" * 40,
            "lora_weight_sha256": "4" * 64,
        }
    )
    value["records"][0].update(
        {
            "config": "v32",
            "model_path": "OliBomby/Mapperatorinator-v32",
            "lora_path": value["lora_path"],
            "lora_revision": value["lora_revision"],
            "lora_weight_sha256": value["lora_weight_sha256"],
        }
    )
    manifest.write_text(json.dumps(value), encoding="utf-8")
    row = verify_generation_manifests([manifest], project_root=tmp_path)[0]
    assert row["_lora_revision"] == "3" * 40
    assert row["_lora_weight_sha256"] == "4" * 64
    assert row["_generation_lineage"]["generator"]["lora_path"] == value["lora_path"]

    value["records"][0]["lora_revision"] = "5" * 40
    manifest.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(CorpusIntegrityError, match="lora_revision disagrees"):
        verify_generation_manifests([manifest], project_root=tmp_path)


def test_generation_manifest_rejects_partial_lora_identity(tmp_path: Path) -> None:
    manifest, value = _generation(tmp_path)
    value["lora_path"] = "OliBomby/Mapperatorinator-v32-LoRA-Kroytz"
    manifest.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(CorpusIntegrityError, match="has no lora_revision"):
        verify_generation_manifests([manifest], project_root=tmp_path)


@pytest.mark.parametrize("target", ["generated.osu", "reference.osu", "audio.mp3"])
def test_generation_manifest_rejects_file_replacement(tmp_path: Path, target: str) -> None:
    manifest, _ = _generation(tmp_path)
    (tmp_path / target).write_bytes(b"replaced after manifest creation")
    with pytest.raises(CorpusIntegrityError, match="SHA-256 mismatch"):
        verify_generation_manifests([manifest], project_root=tmp_path)


def test_generation_manifest_rejects_error_or_duplicate_rows(tmp_path: Path) -> None:
    manifest, value = _generation(tmp_path)
    value["records"][0]["status"] = "error"
    manifest.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(CorpusIntegrityError, match="not a completed generation row"):
        verify_generation_manifests([manifest], project_root=tmp_path)

    value["records"][0]["status"] = "cached"
    value["records"].append(dict(value["records"][0]))
    manifest.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(CorpusIntegrityError, match="duplicates set_id/seed"):
        verify_generation_manifests([manifest], project_root=tmp_path)


@pytest.mark.parametrize("field", ["set_id", "seed", "objects"])
def test_generation_manifest_rejects_fractional_integer_fields(
    tmp_path: Path, field: str
) -> None:
    manifest, value = _generation(tmp_path)
    value["records"][0][field] = float(value["records"][0][field]) + 0.5
    manifest.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(CorpusIntegrityError, match=f"invalid {field}"):
        verify_generation_manifests([manifest], project_root=tmp_path)


def test_schema_v2_seed_difficulty_contract_is_exact(tmp_path: Path) -> None:
    manifest, value = _generation(tmp_path)
    value["records"][0]["difficulty"] = 5.0
    manifest.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(CorpusIntegrityError, match="seed/difficulty disagrees"):
        verify_generation_manifests([manifest], project_root=tmp_path)

    value["records"][0]["difficulty"] = 4.2
    value["records"][0]["model_revision"] = "3" * 40
    manifest.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(CorpusIntegrityError, match="model_revision disagrees"):
        verify_generation_manifests([manifest], project_root=tmp_path)


def test_stress_manifest_binds_parent_even_when_already_supplied(tmp_path: Path) -> None:
    parent_manifest, parent_value = _generation(tmp_path)
    parents = verify_generation_manifests([parent_manifest], project_root=tmp_path)
    source = Path(parent_value["records"][0]["output"])
    edited = _write(tmp_path / "edited.osu", b"edited")
    stress_value = {
        "schema_version": 2,
        "split": "development",
        "parent_generation_manifest": str(parent_manifest),
        "parent_generation_manifest_sha256": _sha(parent_manifest),
        "records": [
            {
                "generator": "v30-historical-test",
                "variant": "partial_splice_8s",
                "set_id": 7,
                "seed": 101,
                "source": str(source),
                "source_sha256": _sha(source),
                "output": str(edited),
                "output_sha256": _sha(edited),
                "interval_ms": [10_000, 18_000],
                "objects": 12,
            }
        ],
    }
    stress = tmp_path / "stress.json"
    stress.write_text(json.dumps(stress_value), encoding="utf-8")
    row = verify_stress_manifests(
        [stress], project_root=tmp_path, generation_records=parents
    )[0]
    assert row["_parent_generation_record"]["output_sha256"] == _sha(source)
    assert row["_source_split"] == "development"

    edited.write_bytes(b"post-manifest replacement")
    with pytest.raises(CorpusIntegrityError, match="output SHA-256 mismatch"):
        verify_stress_manifests(
            [stress], project_root=tmp_path, generation_records=parents
        )


def test_real_preregistered_split_recomputes_assignment_and_rejects_tamper(
    tmp_path: Path,
) -> None:
    root = Path(__file__).resolve().parents[1]
    source = root / "data" / "manifests" / "paired_v3_preregistered_split.json"
    heldout, audit = _preregistered_heldout_ids(source)
    assert len(heldout) == 10
    assert audit["assignment_recomputed"] is True

    value = json.loads(source.read_text(encoding="utf-8"))
    value["source_manifest"] = str(
        root / "data" / "manifests" / "paired_v3_source_set_ids.txt"
    )
    value["heldout_generated_test_set_ids"][0], value["development_set_ids"][0] = (
        value["development_set_ids"][0],
        value["heldout_generated_test_set_ids"][0],
    )
    tampered = tmp_path / "split.json"
    tampered.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="hash assignment"):
        _preregistered_heldout_ids(tampered)
