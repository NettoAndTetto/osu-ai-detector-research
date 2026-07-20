from __future__ import annotations

import hashlib
import gzip
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.extract_whitebox_corpus import (
    _ResumeStore,
    _deduplicate_samples,
    _generation_samples,
    _parse_path_prefix_maps,
    _part_directory,
    _sample_shard_index,
    _stress_samples,
    _write_resume_part,
)


def _write_json(path: Path, value: dict) -> Path:
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _write_output(path: Path, rows: dict[str, dict]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for sample_id in sorted(rows):
            handle.write(json.dumps(rows[sample_id], separators=(",", ":")) + "\n")


def _read_output(path: Path) -> dict[str, dict]:
    result = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            result[row["sample"]["sample_id"]] = row
    return result


def test_generation_samples_allow_an_unselected_optional_channel() -> None:
    assert _generation_samples([]) == []


def test_sample_sharding_is_stable_disjoint_and_complete() -> None:
    sample_ids = [f"sample-{index}" for index in range(1000)]
    assignments = {
        index: {item for item in sample_ids if _sample_shard_index(item, 8) == index}
        for index in range(8)
    }
    assert set().union(*assignments.values()) == set(sample_ids)
    assert sum(len(values) for values in assignments.values()) == len(sample_ids)
    assert min(map(len, assignments.values())) > 90
    assert _sample_shard_index("fixed-sample", 8) == _sample_shard_index("fixed-sample", 8)


def _resume_row(sample_id: str, *, fingerprint: str, score: float = 0.5) -> dict:
    return {
        "schema_version": 1,
        "checkpoint": "v30",
        "base_extraction_fingerprint": fingerprint,
        "extraction_fingerprint": fingerprint,
        "sample": {"sample_id": sample_id},
        "result": {"status": "ok", "score": score},
    }


def test_resume_parts_append_only_new_batches_and_consolidate_exactly(tmp_path: Path) -> None:
    output = tmp_path / "whitebox.jsonl.gz"
    first = _resume_row("one", fingerprint="a" * 64)
    second = _resume_row("two", fingerprint="a" * 64)
    _write_output(output, {"one": first})
    part = _write_resume_part(output, [second])
    assert part is not None and part.is_file()
    assert set(_read_output(output)) == {"one"}
    expected = {"one": first, "two": second}
    store = _ResumeStore(output)
    store.write_consolidated(output)
    store.cleanup_after_consolidation()
    assert _read_output(output) == expected
    assert not _part_directory(output).exists()


def test_merge_whitebox_shards_preserves_canonical_rows(tmp_path: Path) -> None:
    canonical = tmp_path / "canonical.jsonl.gz"
    shard = tmp_path / "shard.jsonl.gz"
    first = _resume_row("one", fingerprint="a" * 64)
    second = _resume_row("two", fingerprint="a" * 64)
    _write_output(canonical, {"one": first})
    _write_output(shard, {"two": second})
    shard.with_suffix(shard.suffix + ".meta.json").write_text(
        json.dumps(
            {
                "checkpoint": "v30",
                "vendor_identity": {"commit": "1" * 40},
                "output_sha256": hashlib.sha256(shard.read_bytes()).hexdigest(),
                "shard": {"count": 1, "index": 0},
            }
        ),
        encoding="utf-8",
    )
    subprocess.run(
        [
            sys.executable,
            "-I",
            str(Path(__file__).parents[1] / "scripts" / "merge_whitebox_shards.py"),
            "--canonical",
            str(canonical),
            "--shard",
            str(shard),
            "--checkpoint",
            "v30",
            "--expected-samples",
            "2",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert _read_output(canonical) == {"one": first, "two": second}
    metadata = json.loads(
        canonical.with_suffix(canonical.suffix + ".meta.json").read_text(encoding="utf-8")
    )
    assert metadata["samples"] == 2
    assert metadata["shard_merge"]["coverage_exact"] is True


def test_resume_part_allows_fingerprint_only_upgrade_but_rejects_score_conflict(
    tmp_path: Path,
) -> None:
    output = tmp_path / "whitebox.jsonl.gz"
    old = _resume_row("one", fingerprint="a" * 64)
    upgraded = old | {
        "base_extraction_fingerprint": "b" * 64,
        "extraction_fingerprint": "c" * 64,
    }
    _write_output(output, {"one": old})
    _write_resume_part(output, [upgraded])
    store = _ResumeStore(output)
    assert store.get("one") == upgraded
    store.close()
    _write_resume_part(
        output, [_resume_row("one", fingerprint="d" * 64, score=0.9)]
    )
    with pytest.raises(ValueError, match="conflicting resume rows"):
        _ResumeStore(output)


def test_resume_part_allows_failed_attempt_to_be_superseded_by_success(
    tmp_path: Path,
) -> None:
    output = tmp_path / "whitebox.jsonl.gz"
    failed = _resume_row("one", fingerprint="a" * 64)
    failed["result"] = {"status": "error", "errors": ["offline cache miss"]}
    # A storage-only extractor upgrade changes the base fingerprint; failed
    # attempts are never training evidence and may be retried under it.
    succeeded = _resume_row("one", fingerprint="b" * 64, score=0.9)
    _write_output(output, {"one": failed})
    _write_resume_part(output, [succeeded])
    store = _ResumeStore(output)
    assert store.get("one") == succeeded
    store.close()


def test_disk_resume_store_compacts_journals_and_keeps_latest_rows(
    tmp_path: Path,
) -> None:
    output = tmp_path / "whitebox.jsonl.gz"
    first = _resume_row("one", fingerprint="a" * 64)
    second = _resume_row("two", fingerprint="a" * 64)
    upgraded = first | {
        "base_extraction_fingerprint": "b" * 64,
        "extraction_fingerprint": "c" * 64,
    }
    _write_output(output, {"one": first})
    _write_resume_part(output, [second])
    _write_resume_part(output, [upgraded])

    store = _ResumeStore(output)
    assert len(store) == 2
    assert store.get("one") == upgraded
    assert store.get("two") == second
    store.compact_journals()
    assert not _part_directory(output).exists()
    assert _read_output(output) == {"one": upgraded, "two": second}
    store.close()


def test_metadata_overlay_updates_disk_index_without_duplicate_journal(
    tmp_path: Path,
) -> None:
    output = tmp_path / "whitebox.jsonl.gz"
    first = _resume_row("one", fingerprint="a" * 64)
    upgraded = first | {
        "base_extraction_fingerprint": "b" * 64,
        "extraction_fingerprint": "c" * 64,
    }
    _write_output(output, {"one": first})
    store = _ResumeStore(output)
    store.replace_metadata_compatible(upgraded)
    assert store.get("one") == upgraded
    assert not _part_directory(output).exists()
    store.write_consolidated(output)
    store.cleanup_after_consolidation()
    assert _read_output(output) == {"one": upgraded}
    assert not output.with_name(f"{output.name}.resume.sqlite3").exists()


def test_path_prefix_maps_normalize_windows_manifest_paths() -> None:
    assert _parse_path_prefix_maps([
        r"D:\osu_AI_detection\data=/home/user/osu/whitebox-data"
    ]) == (("D:/osu_AI_detection/data", "/home/user/osu/whitebox-data"),)
    with pytest.raises(ValueError, match="LOCAL=REMOTE"):
        _parse_path_prefix_maps(["missing-separator"])


def test_generation_sample_identity_includes_exact_output_revision(tmp_path: Path) -> None:
    audio = tmp_path / "audio.mp3"
    reference = tmp_path / "human.osu"
    output_a = tmp_path / "a.osu"
    output_b = tmp_path / "b.osu"
    audio.write_bytes(b"audio")
    reference.write_bytes(b"human")
    output_a.write_bytes(b"generated-a")
    output_b.write_bytes(b"generated-b")

    def digest(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    common = {
        "status": "generated",
        "config": "v30",
        "set_id": 42,
        "seed": 101,
        "difficulty": 4.2,
        "audio": str(audio),
        "audio_sha256": digest(audio),
        "reference": str(reference),
        "reference_sha256": digest(reference),
        "range_ms": [0, 45_000],
        "objects": 10,
    }

    def manifest(source_revision: str, output: Path) -> dict:
        return {
            "schema_version": 1,
            "generator_repository": "https://example.invalid/mapperatorinator",
            "generator_commit": "1" * 40,
            "source_revision": source_revision,
            "config": "v30",
            "model_path": "example/v30",
            "model_revision": "2" * 40,
            "split": "development",
            "precision": "bf16",
            "records": [
                common
                | {
                    "source_revision": source_revision,
                    "model_path": "example/v30",
                    "hitsounded": False,
                    "output": str(output),
                    "output_sha256": digest(output),
                }
            ],
        }

    first = _write_json(
        tmp_path / "first.json",
        manifest("revision-a", output_a),
    )
    second = _write_json(
        tmp_path / "second.json",
        manifest("revision-b", output_b),
    )
    samples = [sample for sample in _generation_samples([first, second]) if sample["label"] == "generated"]
    assert len(samples) == 2
    assert len({sample["sample_id"] for sample in samples}) == 2
    assert {sample["chart_sha256"] for sample in samples} == {digest(output_a), digest(output_b)}


def test_duplicate_sample_id_with_different_revision_fails_closed() -> None:
    first = {
        "sample_id": "same",
        "label": "generated",
        "set_id": 1,
        "chart_sha256": "a" * 64,
        "audio_sha256": "c" * 64,
        "start_ms": 0,
        "end_ms": 10,
    }
    with pytest.raises(ValueError, match="Conflicting"):
        _deduplicate_samples([first, first | {"chart_sha256": "b" * 64}])


def test_stress_sample_is_bound_to_exact_parent_output_and_audio(tmp_path: Path) -> None:
    parent_output = tmp_path / "raw.osu"
    parent_audio = tmp_path / "audio.mp3"
    parent_reference = tmp_path / "reference.osu"
    stress_output = tmp_path / "edited.osu"
    parent_output.write_bytes(b"raw")
    parent_audio.write_bytes(b"audio")
    parent_reference.write_bytes(b"reference")
    stress_output.write_bytes(b"edited")
    parent_output_sha = hashlib.sha256(parent_output.read_bytes()).hexdigest()
    parent_audio_sha = hashlib.sha256(parent_audio.read_bytes()).hexdigest()
    parent_reference_sha = hashlib.sha256(parent_reference.read_bytes()).hexdigest()
    stress_sha = hashlib.sha256(stress_output.read_bytes()).hexdigest()
    parent = _write_json(
        tmp_path / "generation.json",
        {
            "schema_version": 1,
            "generator_repository": "https://example.invalid/mapperatorinator",
            "generator_commit": "1" * 40,
            "source_revision": "test-revision",
            "config": "v30",
            "model_path": "example/v30",
            "model_revision": "2" * 40,
            "split": "development",
            "precision": "bf16",
            "records": [
                {
                    "status": "generated",
                    "config": "v30",
                    "source_revision": "test-revision",
                    "model_path": "example/v30",
                    "set_id": 7,
                    "seed": 101,
                    "difficulty": 4.2,
                    "hitsounded": False,
                    "output": str(parent_output),
                    "output_sha256": parent_output_sha,
                    "audio": str(parent_audio),
                    "audio_sha256": parent_audio_sha,
                    "reference": str(parent_reference),
                    "reference_sha256": parent_reference_sha,
                    "range_ms": [0, 45_000],
                    "objects": 10,
                }
            ],
        },
    )
    stress_value = {
        "schema_version": 2,
        "parent_generation_manifest": str(parent),
        "parent_generation_manifest_sha256": hashlib.sha256(parent.read_bytes()).hexdigest(),
        "split": "development",
        "records": [
            {
                "generator": "v30",
                "set_id": 7,
                "seed": 101,
                "variant": "partial_splice_8s",
                "source": str(parent_output),
                "source_sha256": parent_output_sha,
                "output": str(stress_output),
                "output_sha256": stress_sha,
                "interval_ms": [10_000, 18_000],
                "objects": 8,
            }
        ],
    }
    stress = _write_json(tmp_path / "stress.json", stress_value)
    sample = _stress_samples([stress])[0]
    assert sample["chart_sha256"] == stress_sha
    assert sample["audio_sha256"] == parent_audio_sha
    assert (sample["start_ms"], sample["end_ms"]) == (10_000, 18_000)

    stress_value["records"][0]["source_sha256"] = "0" * 64
    _write_json(stress, stress_value)
    with pytest.raises(ValueError, match="source.*SHA-256"):
        _stress_samples([stress])
