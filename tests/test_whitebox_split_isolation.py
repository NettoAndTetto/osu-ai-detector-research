import json
from pathlib import Path

import pytest

from scripts import build_whitebox_audio_corpus as builder
from scripts import audit_whitebox_audio_corpus as auditor
from scripts import calibrate_whitebox_detector as calibrator
from scripts import extract_whitebox_corpus as extractor
from scripts import train_whitebox_detector as trainer


def _source_row(split: str, set_id: int) -> dict:
    md5 = f"{set_id:032x}"[-32:]
    return {
        "set_id": set_id,
        "beatmap_id": set_id + 100,
        "split": split,
        "status": "verified",
        "md5": md5,
        "expected_md5": md5,
        "sha256": f"{set_id:064x}"[-64:],
        "path": f"data/human_v2/{split}/{set_id}/{set_id + 100}.osu",
    }


def _audio_manifest(split: str, *, row_split: str | None = None) -> dict:
    set_id = 11
    beatmap_id = 111
    actual_split = row_split or split
    return {
        "schema_version": 1,
        "source_split": split,
        "purpose": "test",
        "records": [
            {
                "set_id": set_id,
                "beatmap_id": beatmap_id,
                "sample_id": f"human-{actual_split}:{set_id}:{beatmap_id}",
                "split": actual_split,
                "status": "verified",
                "chart": {"path": "unused.osu", "sha256": "a" * 64},
                "audio": {"path": "unused.mp3", "sha256": "b" * 64},
            }
        ],
    }


def test_builder_selects_only_explicit_allowed_split_and_rejects_final_test(tmp_path):
    path = tmp_path / "source.json"
    path.write_text(
        json.dumps(
            {
                "records": [
                    _source_row("development", 1),
                    _source_row("calibration", 2),
                    _source_row("final_test", 3),
                ]
            }
        ),
        encoding="utf-8",
    )

    _, development = builder._select_split_records(path, "development", None)
    _, calibration = builder._select_split_records(path, "calibration", None)
    assert [row["set_id"] for row in development] == [1]
    assert [row["set_id"] for row in calibration] == [2]
    with pytest.raises(builder.CorpusBuildError, match="final_test"):
        builder._select_split_records(path, "final_test", None)


def test_builder_refuses_to_resume_a_manifest_from_another_split(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps({"source_split": "calibration", "records": []}), encoding="utf-8"
    )
    with pytest.raises(builder.CorpusBuildError, match="does not match requested"):
        builder._read_existing_records(path, "development")


@pytest.mark.parametrize(
    ("split", "expected_label", "expected_sample_id"),
    [
        ("development", "human_development", "human-development:11:111"),
        ("calibration", "human_calibration", "human-calibration:11:111"),
    ],
)
def test_extractor_preserves_human_split_identity(
    tmp_path, split, expected_label, expected_sample_id
):
    path = tmp_path / f"{split}.json"
    path.write_text(json.dumps(_audio_manifest(split)), encoding="utf-8")
    samples = extractor._human_audio_samples([path])
    assert len(samples) == 1
    assert samples[0]["label"] == expected_label
    assert samples[0]["sample_id"] == expected_sample_id
    assert samples[0]["source_split"] == split


def test_extractor_fails_closed_on_final_test_or_mixed_split(tmp_path):
    final_path = tmp_path / "final.json"
    final_path.write_text(json.dumps(_audio_manifest("final_test")), encoding="utf-8")
    with pytest.raises(ValueError, match="Final-test"):
        extractor._human_audio_samples([final_path])

    mixed_path = tmp_path / "mixed.json"
    mixed_path.write_text(
        json.dumps(_audio_manifest("development", row_split="calibration")),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="mixes"):
        extractor._human_audio_samples([mixed_path])


def test_trainer_accepts_development_but_never_calibration_as_label_zero():
    assert trainer._training_label({"label": "human_development"}) == (
        0,
        "human_development",
    )
    assert trainer._training_label({"label": "human_paired"}) == (0, "human_paired")
    assert trainer._training_label({"label": "human_calibration"}) is None


def test_calibrator_accepts_only_calibration_manifest(tmp_path):
    development = tmp_path / "development.json"
    development.write_text(json.dumps(_audio_manifest("development")), encoding="utf-8")
    with pytest.raises(ValueError, match="accepts only a calibration manifest"):
        calibrator._expected_humans(development)

    mixed = tmp_path / "mixed.json"
    mixed.write_text(
        json.dumps(_audio_manifest("calibration", row_split="development")),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must not contain"):
        calibrator._expected_humans(mixed)

    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps(_audio_manifest("calibration")), encoding="utf-8")
    expected, _ = calibrator._expected_humans(calibration)
    assert set(expected) == {"human-calibration:11:111"}


def test_auditor_rejects_final_test_before_opening_any_corpus_file(tmp_path):
    with pytest.raises(auditor.AuditFailure, match="final_test"):
        # The split guard runs before source/corpus file access.
        auditor.audit(
            tmp_path / "does-not-exist.json",
            tmp_path / "does-not-exist",
            tmp_path / "does-not-exist-manifest.json",
            "final_test",
        )
