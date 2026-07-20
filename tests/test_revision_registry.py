import hashlib
from pathlib import Path

from osu_ai_detector.parser import parse_beatmap
from osu_ai_detector.revision_registry import match_revision


def _chart(beatmap_id: int, set_id: int, extra: str = "") -> bytes:
    return (
        "osu file format v14\n\n[General]\nMode:0\n\n[Metadata]\n"
        f"BeatmapID:{beatmap_id}\nBeatmapSetID:{set_id}\nTitle:test\nArtist:test\nCreator:test\nVersion:test\n"
        "\n[Difficulty]\nSliderMultiplier:1.4\n\n[TimingPoints]\n0,500,4,1,0,100,1,0\n"
        f"\n[HitObjects]\n100,100,1000,1,0,0:0:0:0:\n{extra}"
    ).encode()


def _entry(raw: bytes, *, beatmap_id: int, set_id: int, label: str, positive: bool) -> dict:
    return {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "md5": hashlib.md5(raw).hexdigest(),  # nosec - test of osu checksum field
        "bytes": len(raw),
        "beatmap_id": beatmap_id,
        "beatmapset_id": set_id,
        "label": label,
        "exact_verified_positive": positive,
        "interpretation": "toy exact match",
    }


def test_only_exact_checksum_inherits_positive(tmp_path: Path):
    raw = _chart(123, 456)
    path = tmp_path / "exact.osu"
    path.write_bytes(raw)
    registry = {
        "registry_id": "toy",
        "source_audit_sha256": "a" * 64,
        "exact_revisions": [_entry(raw, beatmap_id=123, set_id=456, label="verified_positive", positive=True)],
        "missing_reported_revisions": [],
    }
    exact = match_revision(parse_beatmap(path), registry)
    assert exact["status"] == "exact_verified_public_positive"
    assert exact["known_exact_positive"] is True

    changed_path = tmp_path / "changed.osu"
    changed_path.write_bytes(_chart(123, 456, "// changed revision\n"))
    changed = match_revision(parse_beatmap(changed_path), registry)
    assert changed["status"] == "identity_seen_but_checksum_not_matched"
    assert changed["known_exact_positive"] is False
    assert "does not inherit" in changed["reason"]


def test_exact_replacement_is_explicitly_not_positive(tmp_path: Path):
    raw = _chart(5472000, 2218044)
    path = tmp_path / "replacement.osu"
    path.write_bytes(raw)
    registry = {
        "registry_id": "toy",
        "source_audit_sha256": "b" * 64,
        "exact_revisions": [
            _entry(raw, beatmap_id=5472000, set_id=2218044, label="replaced_revision", positive=False)
        ],
        "missing_reported_revisions": [
            {"beatmap_id": 5315242, "beatmapset_id": 2218044, "label": "missing_reported_positive"}
        ],
    }
    result = match_revision(parse_beatmap(path), registry)
    assert result["status"] == "exact_context_revision"
    assert result["known_exact_positive"] is False
    assert result["exact_match"]["label"] == "replaced_revision"


def test_missing_historical_positive_never_labels_current_file(tmp_path: Path):
    path = tmp_path / "missing-id.osu"
    path.write_bytes(_chart(5315242, 2218044))
    registry = {
        "registry_id": "toy",
        "source_audit_sha256": "c" * 64,
        "exact_revisions": [],
        "missing_reported_revisions": [
            {"beatmap_id": 5315242, "beatmapset_id": 2218044, "label": "missing_reported_positive"}
        ],
    }
    result = match_revision(parse_beatmap(path), registry)
    assert result["status"] == "identity_seen_but_checksum_not_matched"
    assert result["exact_match"] is None
    assert result["known_exact_positive"] is False
