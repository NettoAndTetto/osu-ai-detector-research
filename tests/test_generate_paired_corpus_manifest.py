from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.generate_paired_corpus import (
    CURRENT_MODEL_PATH_COMPAT_COMMIT,
    PRE_HALFSTEP_MODEL_PATH_COMPAT_COMMIT,
    _install_pre_halfstep_model_path_compat,
    _merge_manifest,
    _seed_difficulty_pairs,
    _sha256,
    _validate_cached_record,
    _validate_lora_preregistration,
)


def test_pre_halfstep_model_path_compat_normalizes_only_local_none_subfolder() -> None:
    local_checkpoint = Path("snapshot") / "gamemode=0"
    responses = iter(
        [
            (local_checkpoint, None),
            (local_checkpoint, "gamemode=0"),
            ("remote/model", None),
        ]
    )
    module = SimpleNamespace(resolve_model_checkpoint_path=lambda *args, **kwargs: next(responses))

    assert _install_pre_halfstep_model_path_compat(
        "pre-halfstep",
        PRE_HALFSTEP_MODEL_PATH_COMPAT_COMMIT,
        model_utils=module,
    ) is True
    assert module.resolve_model_checkpoint_path("unused") == (local_checkpoint, "")
    assert module.resolve_model_checkpoint_path("unused") == (local_checkpoint, "gamemode=0")
    with pytest.raises(RuntimeError, match="concrete local Path"):
        module.resolve_model_checkpoint_path("unused")
    assert _install_pre_halfstep_model_path_compat(
        "pre-halfstep",
        PRE_HALFSTEP_MODEL_PATH_COMPAT_COMMIT,
        model_utils=module,
    ) is False


def test_model_path_compat_is_commit_scoped_and_other_revisions_are_untouched() -> None:
    original = lambda *args, **kwargs: (Path("snapshot"), None)
    module = SimpleNamespace(resolve_model_checkpoint_path=original)

    assert _install_pre_halfstep_model_path_compat(
        "2025-10-31",
        "different",
        model_utils=module,
    ) is False
    assert module.resolve_model_checkpoint_path is original
    with pytest.raises(RuntimeError, match="registered only"):
        _install_pre_halfstep_model_path_compat(
            "pre-halfstep",
            "different",
            model_utils=module,
        )
    with pytest.raises(RuntimeError, match="registered only"):
        _install_pre_halfstep_model_path_compat(
            "current",
            "different",
            model_utils=module,
        )


def test_current_model_path_compat_normalizes_local_none_subfolder() -> None:
    local_checkpoint = Path("snapshot") / "gamemode=0"
    module = SimpleNamespace(
        resolve_model_checkpoint_path=lambda *args, **kwargs: (local_checkpoint, None)
    )

    assert _install_pre_halfstep_model_path_compat(
        "current",
        CURRENT_MODEL_PATH_COMPAT_COMMIT,
        model_utils=module,
    ) is True
    assert module.resolve_model_checkpoint_path("unused") == (local_checkpoint, "")


def _manifest(records: list[dict[str, object]]) -> dict[str, object]:
    return {
        "schema_version": 2,
        "generator_repository": "https://github.com/OliBomby/Mapperatorinator",
        "generator_commit": "abc123",
        "source_revision": "2025-08-27",
        "config": "v30",
        "corpus_variant": "v30-2025-08-27",
        "model_path": "OliBomby/Mapperatorinator-v30",
        "model_revision": "model123",
        "split": "train",
        "duration_ms": 45_000,
        "precision": "bf16",
        "elapsed_seconds": 10.0,
        "records": records,
    }


def _record(set_id: int, seed: int, difficulty: float, sha: str) -> dict[str, object]:
    return {
        "status": "generated",
        "set_id": set_id,
        "seed": seed,
        "difficulty": difficulty,
        "output_sha256": sha,
    }


def test_seed_difficulty_pairs_are_explicit_and_positional() -> None:
    assert _seed_difficulty_pairs("101,202,303,404", "2.8,4.2,5.6,7.0") == [
        (101, 2.8),
        (202, 4.2),
        (303, 5.6),
        (404, 7.0),
    ]


def test_real_lora_preregistration_is_exact_and_pre_score() -> None:
    root = Path(__file__).resolve().parents[1]
    preregistration = (
        root / "data" / "manifests" / "paired_v3_lora_robustness_preregistered.json"
    )
    set_ids = [
        821400,
        1297624,
        1781993,
        1789344,
        1889079,
        1918584,
        1949275,
        2176903,
        2295361,
        2509519,
    ]
    adapter_name, base_revision, preregistration_sha = _validate_lora_preregistration(
        preregistration,
        lora_path="OliBomby/Mapperatorinator-v32-LoRA-Kroytz",
        lora_revision="c3f4197344834a48de4b4bc3b884b7037acb67ac",
        lora_weight_sha256="a74106a0d80263ec65ce4fa4fdb8a70655ec58a1310e2dec716b5e08f8882b62",
        model_path="OliBomby/Mapperatorinator-v32",
        source_revision="current",
        config="v32",
        duration_ms=45_000,
        precision="bf16",
        jobs=[{"set_id": set_id} for set_id in set_ids],
        seed_difficulty_pairs=[(505, 4.5), (606, 6.5)],
    )
    assert adapter_name == "v32_kroytz"
    assert base_revision == "74f22583400d259bf424819e11027c17933efe54"
    assert preregistration_sha == _sha256(preregistration)

    v30_name, v30_base_revision, _ = _validate_lora_preregistration(
        preregistration,
        lora_path="OliBomby/Mapperatorinator-v30-LoRA-2025",
        lora_revision="f6e6dd796989ebf031d958f2cd24bec6261eadd4",
        lora_weight_sha256="a5fb086e03bab9f9f173d8bdba153df3a9dea0508f40a4a18172a43e38fada95",
        model_path="OliBomby/Mapperatorinator-v30",
        source_revision="current",
        config="v30",
        duration_ms=45_000,
        precision="bf16",
        jobs=[{"set_id": set_id} for set_id in set_ids],
        seed_difficulty_pairs=[(505, 4.5), (606, 6.5)],
    )
    assert v30_name == "v30_2025"
    assert v30_base_revision == "a4c6e6e69c055711c2293d63161c0e52980e56a1"

    with pytest.raises(ValueError, match="weight SHA-256"):
        _validate_lora_preregistration(
            preregistration,
            lora_path="OliBomby/Mapperatorinator-v32-LoRA-Kroytz",
            lora_revision="c3f4197344834a48de4b4bc3b884b7037acb67ac",
            lora_weight_sha256="0" * 64,
            model_path="OliBomby/Mapperatorinator-v32",
            source_revision="current",
            config="v32",
            duration_ms=45_000,
            precision="bf16",
            jobs=[{"set_id": set_id} for set_id in set_ids],
            seed_difficulty_pairs=[(505, 4.5), (606, 6.5)],
        )


@pytest.mark.parametrize(
    ("seeds", "difficulties", "message"),
    [
        ("404", "", "at least one"),
        ("101,202", "7.0", "exactly one"),
        ("404,404", "7.0,7.0", "duplicates"),
        ("404", "nan", "finite"),
    ],
)
def test_seed_difficulty_pairs_reject_ambiguous_contracts(
    seeds: str, difficulties: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _seed_difficulty_pairs(seeds, difficulties)


def test_manifest_extension_adds_high_difficulty_without_losing_existing_records() -> None:
    legacy = _manifest(
        [
            _record(1, 101, 2.8, "a"),
            _record(1, 202, 4.2, "b"),
            _record(1, 303, 5.6, "c"),
        ]
    )
    extension = _manifest([_record(1, 404, 7.0, "d")])
    extension["elapsed_seconds"] = 3.5

    merged = _merge_manifest(
        legacy,
        extension,
        run_seeds=[404],
        run_difficulties=[7.0],
    )

    assert merged["schema_version"] == 2
    assert [(record["set_id"], record["seed"]) for record in merged["records"]] == [
        (1, 101),
        (1, 202),
        (1, 303),
        (1, 404),
    ]
    assert merged["seeds"] == [101, 202, 303, 404]
    assert merged["difficulties"] == [2.8, 4.2, 5.6, 7.0]
    assert merged["elapsed_seconds"] == 13.5
    assert merged["generation_runs"][0]["inferred_from_legacy_manifest"] is True
    assert merged["generation_runs"][-1] == {
        "seeds": [404],
        "difficulties": [7.0],
        "elapsed_seconds": 3.5,
    }


def test_manifest_rerun_replaces_same_set_seed_record_in_place() -> None:
    existing = _manifest([_record(1, 404, 7.0, "old")])
    repaired = _manifest([_record(1, 404, 7.0, "new")])
    merged = _merge_manifest(
        existing,
        repaired,
        run_seeds=[404],
        run_difficulties=[7.0],
    )
    assert len(merged["records"]) == 1
    assert merged["records"][0]["output_sha256"] == "new"


def test_manifest_extension_rejects_mixed_generator_revision() -> None:
    existing = _manifest([_record(1, 101, 2.8, "a")])
    incompatible = copy.deepcopy(existing)
    incompatible["records"] = [_record(1, 404, 7.0, "d")]
    incompatible["generator_commit"] = "different"

    with pytest.raises(ValueError, match="incompatible generation manifests"):
        _merge_manifest(
            existing,
            incompatible,
            run_seeds=[404],
            run_difficulties=[7.0],
        )


def _write_chart(path: Path, x: int = 256) -> None:
    path.write_text(
        "\n".join(
            [
                "osu file format v14",
                "",
                "[General]",
                "Mode:0",
                "",
                "[Metadata]",
                "Title:test",
                "Artist:test",
                "Creator:test",
                "Version:test",
                "",
                "[Difficulty]",
                "CircleSize:4",
                "OverallDifficulty:7",
                "ApproachRate:8",
                "SliderMultiplier:1.4",
                "SliderTickRate:1",
                "",
                "[TimingPoints]",
                "0,500,4,2,1,70,1,0",
                "",
                "[HitObjects]",
                f"{x},192,1000,1,0,0:0:0:0:",
                "",
            ]
        ),
        encoding="utf-8",
    )


def _cached_contract(tmp_path: Path) -> tuple[dict[str, object], Path, dict[str, object]]:
    reference = tmp_path / "reference.osu"
    output = tmp_path / "beatmap.osu"
    audio = tmp_path / "audio.mp3"
    _write_chart(reference, 100)
    _write_chart(output, 200)
    audio.write_bytes(b"test-audio")
    job: dict[str, object] = {
        "set_id": 123,
        "reference": reference,
        "reference_sha256": _sha256(reference),
        "audio": audio,
        "audio_sha256": _sha256(audio),
        "start_ms": 500,
        "end_ms": 45_500,
    }
    record: dict[str, object] = {
        "status": "generated",
        "config": "v30",
        "source_revision": "2025-08-27",
        "model_path": "OliBomby/Mapperatorinator-v30",
        "model_revision": "model123",
        "set_id": 123,
        "seed": 404,
        "difficulty": 7.0,
        "hitsounded": False,
        "reference": str(reference),
        "reference_sha256": _sha256(reference),
        "audio": str(audio),
        "audio_sha256": _sha256(audio),
        "range_ms": [500, 45_500],
        "output": str(output),
        "output_sha256": _sha256(output),
        "objects": 1,
    }
    return record, output, job


def test_cached_record_validator_checks_full_contract_and_marks_cached(tmp_path: Path) -> None:
    record, output, job = _cached_contract(tmp_path)
    validated = _validate_cached_record(
        record,
        output,
        job=job,
        config="v30",
        source_revision="2025-08-27",
        model_path="OliBomby/Mapperatorinator-v30",
        model_revision="model123",
        seed=404,
        difficulty=7.0,
        hitsounded=False,
    )
    assert validated["status"] == "cached"
    assert record["status"] == "generated"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("set_id", 999),
        ("seed", 303),
        ("difficulty", 5.6),
        ("config", "v31"),
        ("source_revision", "current"),
        ("model_revision", "other"),
        ("range_ms", [0, 45_000]),
        ("output_sha256", "0" * 64),
    ],
)
def test_cached_record_validator_fails_closed_on_contract_mismatch(
    tmp_path: Path, field: str, value: object
) -> None:
    record, output, job = _cached_contract(tmp_path)
    record[field] = value
    with pytest.raises(ValueError, match=field):
        _validate_cached_record(
            record,
            output,
            job=job,
            config="v30",
            source_revision="2025-08-27",
            model_path="OliBomby/Mapperatorinator-v30",
            model_revision="model123",
            seed=404,
            difficulty=7.0,
            hitsounded=False,
        )


def test_cached_record_validator_detects_output_modified_after_record(tmp_path: Path) -> None:
    record, output, job = _cached_contract(tmp_path)
    _write_chart(output, 300)
    with pytest.raises(ValueError, match="output_sha256"):
        _validate_cached_record(
            record,
            output,
            job=job,
            config="v30",
            source_revision="2025-08-27",
            model_path="OliBomby/Mapperatorinator-v30",
            model_revision="model123",
            seed=404,
            difficulty=7.0,
            hitsounded=False,
        )


def test_manifest_rejects_duplicate_set_seed_rows() -> None:
    duplicate = _record(1, 101, 2.8, "a")
    current = _manifest([duplicate, copy.deepcopy(duplicate)])
    with pytest.raises(ValueError, match="duplicate"):
        _merge_manifest(
            None,
            current,
            run_seeds=[101],
            run_difficulties=[2.8],
        )
