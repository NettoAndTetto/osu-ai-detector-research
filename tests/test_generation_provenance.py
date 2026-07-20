from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from scripts.extract_whitebox_corpus import _cache_identity, _generation_samples, _stress_samples
from osu_ai_detector.generation_provenance import (
    GenerationProvenanceError,
    SampleProvenanceVerifier,
    create_corpus_lock,
    load_corpus_lock,
    load_generation_entries,
    validate_lineage_in_lock,
    verify_corpus_lock_current_bytes,
    write_corpus_lock,
)


ROOT = Path(__file__).resolve().parents[1]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture(tmp_path: Path, *, with_lora: bool = False) -> tuple[Path, dict]:
    output = tmp_path / "generated.osu"
    reference = tmp_path / "reference.osu"
    audio = tmp_path / "audio.mp3"
    output.write_bytes(b"generated")
    reference.write_bytes(b"reference")
    audio.write_bytes(b"audio")
    value = {
        "schema_version": 2,
        "generator_repository": "https://github.com/OliBomby/Mapperatorinator",
        "generator_commit": "1" * 40,
        "source_revision": "fixture-revision",
        "config": "v30",
        "corpus_variant": "v30-fixture",
        "model_path": "fixture/v30",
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
                "source_revision": "fixture-revision",
                "model_path": "fixture/v30",
                "model_revision": "2" * 40,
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
                "range_ms": [1000, 2000],
                "objects": 10,
            }
        ],
    }
    if with_lora:
        lora = {
            "lora_path": "OliBomby/Mapperatorinator-v32-LoRA-Kroytz",
            "lora_revision": "3" * 40,
            "lora_weight_sha256": "4" * 64,
        }
        value.update(lora)
        value["records"][0].update(lora)
    manifest = tmp_path / "generation.json"
    manifest.write_text(json.dumps(value), encoding="utf-8")
    return manifest, value


def _lock(tmp_path: Path, manifest: Path) -> Path:
    path = tmp_path / "corpus.lock.json"
    write_corpus_lock(
        path,
        create_corpus_lock(generation_manifests=[manifest], project_root=ROOT),
    )
    return path


def _stress_fixture(tmp_path: Path, parent_manifest: Path, parent_value: dict) -> Path:
    source = Path(parent_value["records"][0]["output"])
    output = tmp_path / "stress.osu"
    output.write_bytes(b"stress")
    value = {
        "schema_version": 2,
        "parent_generation_manifest": str(parent_manifest),
        "parent_generation_manifest_sha256": _sha(parent_manifest),
        "split": "development",
        "records": [
            {
                "generator": "v30-fixture",
                "variant": "partial_splice_8s",
                "set_id": 7,
                "seed": 101,
                "source": str(source),
                "source_sha256": _sha(source),
                "output": str(output),
                "output_sha256": _sha(output),
                "interval_ms": [1100, 1900],
                "objects": 8,
            }
        ],
    }
    path = tmp_path / "stress.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def test_extractor_and_lock_use_the_shared_canonical_lineage(tmp_path: Path) -> None:
    manifest, _ = _fixture(tmp_path)
    entry = load_generation_entries([manifest], project_root=ROOT)[0]
    sample = next(item for item in _generation_samples([manifest]) if item["label"] == "generated")
    lock_path = _lock(tmp_path, manifest)
    lock, audit = load_corpus_lock(lock_path)
    current_lock, current_audit = verify_corpus_lock_current_bytes(
        lock_path,
        project_root=ROOT,
    )

    assert sample["generation_provenance"] == entry["record"]["_generation_lineage"]
    assert sample["generation_lineage_sha256"] == entry["record"]["_generation_lineage_sha256"]
    assert sample["generation_status"] == "generated"
    assert sample["difficulty"] == 4.2
    assert sample["lora_path"] is None
    assert sample["lora_revision"] is None
    assert sample["lora_weight_sha256"] is None
    assert lock["lineages"][sample["generation_lineage_sha256"]] == sample["generation_provenance"]
    assert audit["manifest_count"] == audit["lineage_count"] == 1
    assert current_lock == lock
    assert current_audit["current_bytes_revalidated"] is True
    assert current_audit["revalidated_lineages"] == 1


def test_corpus_lock_publish_is_idempotent_but_immutable(tmp_path: Path) -> None:
    manifest, _ = _fixture(tmp_path)
    value = create_corpus_lock(generation_manifests=[manifest], project_root=ROOT)
    lock_path = tmp_path / "immutable.lock.json"
    write_corpus_lock(lock_path, value)
    original = lock_path.read_bytes()

    write_corpus_lock(lock_path, value)
    assert lock_path.read_bytes() == original
    changed = copy.deepcopy(value)
    changed["policy"] += " replacement"
    with pytest.raises(GenerationProvenanceError, match="refusing to overwrite"):
        write_corpus_lock(lock_path, changed)
    assert lock_path.read_bytes() == original


def test_lora_identity_is_propagated_and_pinned_by_the_same_lock(tmp_path: Path) -> None:
    manifest, value = _fixture(tmp_path, with_lora=True)
    entry = load_generation_entries([manifest], project_root=ROOT)[0]
    sample = next(item for item in _generation_samples([manifest]) if item["label"] == "generated")
    lock_path = _lock(tmp_path, manifest)

    expected = {
        "lora_path": value["lora_path"],
        "lora_revision": value["lora_revision"],
        "lora_weight_sha256": value["lora_weight_sha256"],
    }
    assert {field: sample[field] for field in expected} == expected
    assert {field: entry["lineage"]["generator"][field] for field in expected} == expected
    verifier = SampleProvenanceVerifier(
        project_root=ROOT,
        corpus_lock_path=lock_path,
    )
    verified = verifier.verify_sample(sample)
    assert verified is not None
    mismatched_sample = copy.deepcopy(sample)
    mismatched_sample["lora_revision"] = "6" * 40
    with pytest.raises(GenerationProvenanceError, match="lora_revision"):
        verifier.verify_sample(mismatched_sample)

    value["lora_weight_sha256"] = "5" * 64
    value["records"][0]["lora_weight_sha256"] = "5" * 64
    manifest.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(GenerationProvenanceError, match="differs from generation lock"):
        verify_corpus_lock_current_bytes(lock_path, project_root=ROOT)


def test_stress_lock_revalidates_child_and_parent_and_verifies_sample(tmp_path: Path) -> None:
    parent_manifest, parent_value = _fixture(tmp_path)
    stress_manifest = _stress_fixture(tmp_path, parent_manifest, parent_value)
    lock_path = tmp_path / "stress.lock.json"
    write_corpus_lock(
        lock_path,
        create_corpus_lock(
            generation_manifests=[],
            stress_manifests=[stress_manifest],
            project_root=ROOT,
        ),
    )

    lock, audit = verify_corpus_lock_current_bytes(lock_path, project_root=ROOT)
    sample = _stress_samples([stress_manifest])[0]
    verified = SampleProvenanceVerifier(
        project_root=ROOT,
        corpus_lock_path=lock_path,
    ).verify_sample(sample)

    assert audit["manifest_count"] == audit["lineage_count"] == 2
    assert audit["revalidated_lineages"] == 2
    assert sample["parent_generation_lineage_sha256"] in lock["lineages"]
    assert verified == {
        "lineage_sha256": sample["generation_lineage_sha256"],
        "lineage": sample["generation_provenance"],
        "role": "stress_output",
    }


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("source_manifest_sha256", "f" * 64),
        ("difficulty", 7.0),
        ("generation_status", "cached"),
        ("model_revision", "3" * 40),
        ("generator_commit", "4" * 40),
        ("lora_path", "different/adapter"),
        ("lora_revision", "5" * 40),
        ("lora_weight_sha256", "6" * 64),
        ("chart", "different/path.osu"),
        ("audio", "different/audio.mp3"),
    ],
)
def test_extractor_cache_identity_includes_lineage_and_paths(
    tmp_path: Path, field: str, replacement: object
) -> None:
    manifest, _ = _fixture(tmp_path)
    sample = next(item for item in _generation_samples([manifest]) if item["label"] == "generated")
    changed = copy.deepcopy(sample)
    changed[field] = replacement
    assert _cache_identity(changed) != _cache_identity(sample)


def test_coordinated_manifest_and_output_replacement_is_rejected_by_old_lock(tmp_path: Path) -> None:
    manifest, value = _fixture(tmp_path)
    lock_path = _lock(tmp_path, manifest)
    lock, _ = load_corpus_lock(lock_path)

    output = Path(value["records"][0]["output"])
    output.write_bytes(b"coordinated replacement")
    value["records"][0]["output_sha256"] = _sha(output)
    manifest.write_text(json.dumps(value), encoding="utf-8")
    replacement = load_generation_entries([manifest], project_root=ROOT)[0]

    with pytest.raises(GenerationProvenanceError, match="differs from generation lock"):
        verify_corpus_lock_current_bytes(lock_path, project_root=ROOT)
    with pytest.raises(GenerationProvenanceError, match="absent from|differs"):
        validate_lineage_in_lock(
            replacement["lineage"], replacement["lineage_sha256"], lock
        )


def test_training_verifier_rejects_manifest_replaced_after_extraction(tmp_path: Path) -> None:
    manifest, value = _fixture(tmp_path)
    sample = next(item for item in _generation_samples([manifest]) if item["label"] == "generated")
    lock_path = _lock(tmp_path, manifest)

    value["records"][0]["difficulty"] = 7.0
    value["seed_difficulties"][0]["difficulty"] = 7.0
    value["difficulties"] = [7.0]
    manifest.write_text(json.dumps(value), encoding="utf-8")

    with pytest.raises(GenerationProvenanceError, match="differs from generation lock"):
        SampleProvenanceVerifier(project_root=ROOT, corpus_lock_path=lock_path)
