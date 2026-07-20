from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.train_content_detector import _registered_human_specs


def _chart(set_id: int, beatmap_id: int) -> bytes:
    return (
        "osu file format v14\n\n"
        "[General]\nAudioFilename: audio.mp3\nMode: 0\n\n"
        "[Metadata]\n"
        f"Title:test\nArtist:test\nCreator:test\nVersion:test\nBeatmapID:{beatmap_id}\n"
        f"BeatmapSetID:{set_id}\n\n"
        "[Difficulty]\nHPDrainRate:5\nCircleSize:4\nOverallDifficulty:8\nApproachRate:9\n"
        "SliderMultiplier:1.4\nSliderTickRate:1\n\n"
        "[TimingPoints]\n0,500,4,2,1,100,1,0\n\n"
        "[HitObjects]\n256,192,1000,1,0,0:0:0:0:\n"
    ).encode("utf-8")


def _record(path: Path, set_id: int, beatmap_id: int, *, split: str = "development") -> dict:
    return {
        "set_id": set_id,
        "beatmap_id": beatmap_id,
        "split": split,
        "status": "verified",
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def test_registered_human_loader_uses_only_exact_manifest_rows(tmp_path: Path) -> None:
    root = tmp_path / "development"
    root.mkdir()
    chart = root / "registered.osu"
    chart.write_bytes(_chart(10, 20))
    # A directory scan would accidentally include this file.  The production
    # loader must ignore it because it has no preregistered row.
    (root / "unregistered.osu").write_bytes(_chart(11, 21))
    manifest = tmp_path / "human.json"
    manifest.write_text(json.dumps({"records": [_record(chart, 10, 20)]}), encoding="utf-8")

    specs, audit = _registered_human_specs(
        manifest, expected_maps=1, allowed_root=root
    )

    assert len(specs) == 1
    assert specs[0].group == "set:10"
    assert Path(specs[0].path) == chart.resolve()
    assert audit["verified_maps"] == 1
    assert audit["selection"] == "exact manifest rows only; directory extras ignored"


def test_registered_human_loader_rejects_revision_replacement(tmp_path: Path) -> None:
    root = tmp_path / "development"
    root.mkdir()
    chart = root / "map.osu"
    chart.write_bytes(_chart(10, 20))
    row = _record(chart, 10, 20)
    manifest = tmp_path / "human.json"
    manifest.write_text(json.dumps({"records": [row]}), encoding="utf-8")
    chart.write_bytes(_chart(10, 22))

    with pytest.raises(ValueError, match="revision mismatch"):
        _registered_human_specs(manifest, expected_maps=1, allowed_root=root)


def test_registered_human_loader_rejects_duplicate_source_set(tmp_path: Path) -> None:
    root = tmp_path / "development"
    root.mkdir()
    first = root / "first.osu"
    second = root / "second.osu"
    first.write_bytes(_chart(10, 20))
    second.write_bytes(_chart(10, 21))
    manifest = tmp_path / "human.json"
    manifest.write_text(
        json.dumps({"records": [_record(first, 10, 20), _record(second, 10, 21)]}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicates a set"):
        _registered_human_specs(manifest, expected_maps=2, allowed_root=root)


def test_registered_human_loader_never_accepts_nondevelopment_split(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="restricted.*development"):
        _registered_human_specs(tmp_path / "unused.json", split="final_test", expected_maps=1)
