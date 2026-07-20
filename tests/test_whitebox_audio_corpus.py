import hashlib
import json
import stat
import struct
import zipfile
from pathlib import Path

import pytest

from scripts import build_whitebox_audio_corpus as corpus


def _archive(path: Path, members: dict[str, bytes], *, symlink: str | None = None) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)
        if symlink is not None:
            info = zipfile.ZipInfo(symlink)
            info.create_system = 3
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            archive.writestr(info, b"target")


def _chart(audio: str = "audio.mp3") -> bytes:
    return (
        "osu file format v14\n\n"
        "[General]\n"
        f"AudioFilename: {audio}\n"
        "Mode: 0\n\n"
        "[Metadata]\nBeatmapID:123\nBeatmapSetID:456\n"
    ).encode()


def test_project_relative_file_resolves_windows_manifest_paths_on_posix(
    tmp_path: Path, monkeypatch
) -> None:
    chart = tmp_path / "data" / "human_v2" / "final_test" / "1" / "2.osu"
    chart.parent.mkdir(parents=True)
    chart.write_bytes(_chart())
    monkeypatch.setattr(corpus, "ROOT", tmp_path)

    resolved = corpus._project_relative_file(
        r"data\human_v2\final_test\1\2.osu", field="test chart"
    )

    assert resolved == chart.resolve()
    with pytest.raises(corpus.CorpusBuildError, match="unsafe project path"):
        corpus._project_relative_file(r"..\outside.osu", field="test chart")


def _replace_central_crc(path: Path, filename: str, crc: int) -> None:
    payload = bytearray(path.read_bytes())
    offset = 0
    while True:
        offset = payload.find(b"PK\x01\x02", offset)
        if offset < 0:
            raise AssertionError(f"central entry not found: {filename}")
        name_length, extra_length, comment_length = struct.unpack_from("<HHH", payload, offset + 28)
        name = bytes(payload[offset + 46 : offset + 46 + name_length]).decode("utf-8")
        if name == filename:
            struct.pack_into("<I", payload, offset + 16, crc)
            path.write_bytes(payload)
            return
        offset += 46 + name_length + extra_length + comment_length


@pytest.mark.parametrize(
    "name",
    ["../escape.mp3", "folder/../../escape.mp3", "/absolute.mp3", "C:/drive.mp3", "\\\\host\\share.mp3", "bad\x00name"],
)
def test_safe_member_path_rejects_zip_slip_names(name):
    with pytest.raises(corpus.CorpusBuildError):
        corpus._safe_member_path(name)


def test_extract_exact_pair_keeps_only_hash_pinned_chart_and_its_audio(tmp_path, monkeypatch):
    monkeypatch.setattr(corpus, "ROOT", tmp_path)
    exact_chart = _chart("music/main.mp3")
    other_chart = _chart("wrong.mp3") + b"\n// different revision"
    main_audio = b"ID3\x04\x00\x00\x00\x00\x00\x00main audio"
    archive_path = tmp_path / "archive.osz"
    _archive(
        archive_path,
        {
            "set/exact.osu": exact_chart,
            "set/other.osu": other_chart,
            "set/music/main.mp3": main_audio,
            "set/wrong.mp3": b"ID3wrong audio",
            "set/normal-hitnormal.wav": b"sample",
            "set/skin.ini": b"skin",
        },
    )
    md5 = hashlib.md5(exact_chart).hexdigest()
    sha256 = hashlib.sha256(exact_chart).hexdigest()
    destination = tmp_path / "output" / "456"
    chart, audio, recovery = corpus._extract_exact_pair(
        archive_path,
        destination,
        {"set_id": 456, "beatmap_id": 123, "md5": md5, "sha256": sha256},
        max_member_bytes=1024 * 1024,
    )

    assert (destination / "123.osu").read_bytes() == exact_chart
    assert (destination / "music" / "main.mp3").read_bytes() == main_audio
    assert sorted(str(path.relative_to(destination)) for path in destination.rglob("*") if path.is_file()) == [
        "123.osu",
        str(Path("music") / "main.mp3"),
    ]
    assert chart["md5"] == md5
    assert audio["sha256"] == hashlib.sha256(main_audio).hexdigest()
    assert audio["zip_crc32_matches"] is True
    assert recovery is None


def test_extract_rejects_archive_with_traversal_even_when_unselected(tmp_path, monkeypatch):
    monkeypatch.setattr(corpus, "ROOT", tmp_path)
    exact_chart = _chart()
    archive_path = tmp_path / "malicious.osz"
    _archive(archive_path, {"chart.osu": exact_chart, "audio.mp3": b"audio", "../escape.txt": b"x"})
    with pytest.raises(corpus.CorpusBuildError, match="traversal"):
        corpus._extract_exact_pair(
            archive_path,
            tmp_path / "output" / "456",
            {
                "set_id": 456,
                "beatmap_id": 123,
                "md5": hashlib.md5(exact_chart).hexdigest(),
                "sha256": hashlib.sha256(exact_chart).hexdigest(),
            },
            max_member_bytes=1024 * 1024,
        )
    assert not (tmp_path / "escape.txt").exists()


def test_validated_members_rejects_symlink(tmp_path):
    archive_path = tmp_path / "symlink.osz"
    _archive(archive_path, {"chart.osu": _chart(), "audio.mp3": b"audio"}, symlink="link.mp3")
    with zipfile.ZipFile(archive_path) as archive:
        with pytest.raises(corpus.CorpusBuildError, match="symbolic link"):
            corpus._validated_members(archive)


def test_selected_legacy_audio_crc_mismatch_is_explicitly_recorded(tmp_path, monkeypatch):
    monkeypatch.setattr(corpus, "ROOT", tmp_path)
    chart_payload = _chart()
    audio_payload = b"ID3\x04\x00\x00\x00\x00\x00\x00legacy audio"
    archive_path = tmp_path / "legacy.osz"
    _archive(archive_path, {"chart.osu": chart_payload, "audio.mp3": audio_payload})
    _replace_central_crc(archive_path, "audio.mp3", 0x12345678)

    _, audio, recovery = corpus._extract_exact_pair(
        archive_path,
        tmp_path / "output" / "456",
        {
            "set_id": 456,
            "beatmap_id": 123,
            "md5": hashlib.md5(chart_payload).hexdigest(),
            "sha256": hashlib.sha256(chart_payload).hexdigest(),
        },
        max_member_bytes=1024 * 1024,
    )
    assert audio["zip_crc32_expected"] == "12345678"
    assert audio["zip_crc32_matches"] is False
    assert "Bad CRC-32" in audio["zip_crc_warning"]
    assert (tmp_path / audio["path"]).read_bytes() == audio_payload
    assert recovery is None


def test_archive_revision_mismatch_uses_only_manifest_pinned_local_chart_for_audio_recovery(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(corpus, "ROOT", tmp_path)
    exact_chart = _chart("audio.mp3")
    wrong_archive_chart = exact_chart + b"\n// later archive revision"
    local_chart = tmp_path / "data" / "human_v2" / "calibration" / "456" / "123.osu"
    local_chart.parent.mkdir(parents=True)
    local_chart.write_bytes(exact_chart)
    archive_path = tmp_path / "mismatch.osz"
    audio_payload = b"ID3\x04\x00\x00\x00\x00\x00\x00audio"
    _archive(
        archive_path,
        {"later.osu": wrong_archive_chart, "audio.mp3": audio_payload},
    )

    chart, audio, recovery = corpus._extract_exact_pair(
        archive_path,
        tmp_path / "output" / "456",
        {
            "set_id": 456,
            "beatmap_id": 123,
            "path": str(local_chart.relative_to(tmp_path)),
            "md5": hashlib.md5(exact_chart).hexdigest(),
            "sha256": hashlib.sha256(exact_chart).hexdigest(),
        },
        max_member_bytes=1024 * 1024,
    )
    assert (tmp_path / chart["path"]).read_bytes() == exact_chart
    assert (tmp_path / chart["path"]).read_bytes() != wrong_archive_chart
    assert (tmp_path / audio["path"]).read_bytes() == audio_payload
    assert chart["source"] == "human_v2_manifest_pinned_local_revision"
    assert chart["archive_name"] is None
    assert recovery == {
        "kind": "archive_chart_revision_mismatch_audio_only_recovery",
        "archive_exact_chart_match_count": 0,
        "chart_source_path": str(local_chart.relative_to(tmp_path)),
        "chart_source_md5": hashlib.md5(exact_chart).hexdigest(),
        "chart_source_sha256": hashlib.sha256(exact_chart).hexdigest(),
        "chart_source_hashes_match_manifest": True,
        "audio_filename_from_exact_chart": "audio.mp3",
        "archive_audio_member": "audio.mp3",
        "archive_audio_match_is_unique": True,
        "archive_chart_bytes_used": False,
    }


@pytest.mark.parametrize(
    ("filename", "payload"),
    [
        ("legacy.mp3", b"\x00" * 626 + b"\xff\xfb\x90\x00frame"),
        (".mp3", b"ID3\x04\x00\x00\x00\x00\x00\x00audio"),
        ("tag-first.mp3", b"TAG" + b"\x00" * 125 + b"\xff\xfb\x90\x00frame"),
    ],
)
def test_legacy_mp3_signatures_allow_bounded_zero_padding_and_dot_filename(filename, payload):
    corpus._validate_audio_signature(corpus.PurePosixPath(filename), payload)


def test_atomic_manifest_replaces_complete_json(tmp_path):
    path = tmp_path / "manifest.json"
    corpus._atomic_write_manifest(
        path,
        {"schema_version": 1, "purpose": "test"},
        [{"set_id": 2, "status": "error"}, {"set_id": 1, "status": "verified"}],
    )
    data = json.loads(path.read_text(encoding="utf-8"))
    assert [item["set_id"] for item in data["records"]] == [1, 2]
    assert data["status_counts"] == {"error": 1, "verified": 1}
    assert not list(tmp_path.glob("*.tmp"))


def test_atomic_manifest_retries_transient_windows_sharing_violation(tmp_path, monkeypatch):
    path = tmp_path / "manifest.json"
    original_replace = Path.replace
    calls = 0

    def flaky_replace(self, target):
        nonlocal calls
        calls += 1
        if calls < 3:
            raise PermissionError(13, "simulated sharing violation", str(target))
        return original_replace(self, target)

    monkeypatch.setattr(Path, "replace", flaky_replace)
    corpus._atomic_write_manifest(
        path,
        {"schema_version": 1},
        [{"set_id": 1, "status": "verified"}],
    )
    assert calls == 3
    assert json.loads(path.read_text(encoding="utf-8"))["records"][0]["set_id"] == 1


def test_normalise_existing_record_backfills_only_evidenced_legacy_provenance():
    legacy = {
        "set_id": 456,
        "status": "verified",
        "source_url": "https://mirror.hinamizawa.ai/api/v1/hinai/d/456?n=0",
        "chart": {
            "archive_name": "exact.osu",
            "md5": "a" * 32,
            "sha256": "b" * 64,
            "zip_crc32_expected": "12345678",
            "zip_crc32_actual": "12345678",
        },
        "audio": {"archive_name": "audio.mp3", "sha256": "c" * 64},
        "recovery": None,
    }
    migrated = corpus._normalise_existing_record(legacy)

    assert migrated["source_mirror"] == corpus.MIRROR_LABEL
    assert migrated["chart"]["source"] == "set_archive_exact_revision"
    assert migrated["materialization"] == "archive_exact_chart_audio_pair"
    assert migrated["provenance_backfill"]["retained_files_changed"] is False
    assert legacy["chart"].get("source") is None
    assert legacy.get("materialization") is None


def test_normalise_existing_record_uses_recorded_url_not_current_retry_mirror():
    record = {
        "set_id": 456,
        "status": "error",
        "source_url": "https://api.nerinyan.moe/d/456",
        "source_mirror": "incorrect retry label",
    }
    migrated = corpus._normalise_existing_record(record)
    assert migrated["source_mirror"] == corpus.NERINYAN_LABEL
