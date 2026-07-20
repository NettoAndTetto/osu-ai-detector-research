from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import stat
import time
import urllib.request
import uuid
import zipfile
import zlib
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_MANIFEST = ROOT / "data" / "manifests" / "human_v2_preregistered.json"
MIRROR_TEMPLATE = "https://mirror.hinamizawa.ai/api/v1/hinai/d/{set_id}?n=0"
MIRROR_DOCUMENTATION = "https://mirror.hinamizawa.ai/docs/beatmap-download"
MIRROR_LABEL = "Hinamizawa hinai public no-video endpoint"
NERINYAN_LABEL = "Nerinyan public beatmap mirror"
SAYOBOT_LABEL = "Sayobot public beatmap mirror"
USER_AGENT = "osu-ai-detector-research/0.3 (whitebox human audio corpus)"
CHUNK_BYTES = 1024 * 1024
ALLOWED_SPLITS = {"development", "calibration"}


class CorpusBuildError(RuntimeError):
    """A set archive cannot be safely materialised as an exact chart/audio pair."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _hash_bytes(payload: bytes) -> tuple[str, str]:
    return hashlib.md5(payload).hexdigest(), hashlib.sha256(payload).hexdigest()


def _hash_path(path: Path) -> tuple[int, str, str]:
    size = 0
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK_BYTES), b""):
            size += len(block)
            md5.update(block)
            sha256.update(block)
    return size, md5.hexdigest(), sha256.hexdigest()


def _safe_member_path(name: str) -> PurePosixPath:
    """Return a portable relative path or reject a zip-slip capable name."""

    if not name or "\x00" in name:
        raise CorpusBuildError("archive contains an empty or NUL-containing member name")
    normalized = name.replace("\\", "/")
    if normalized.startswith("/") or normalized.startswith("//"):
        raise CorpusBuildError(f"archive contains an absolute member path: {name!r}")
    raw_parts = normalized.split("/")
    if any(part == ".." for part in raw_parts):
        raise CorpusBuildError(f"archive contains a parent traversal: {name!r}")
    if raw_parts and ":" in raw_parts[0]:
        raise CorpusBuildError(f"archive contains a drive-qualified member path: {name!r}")
    result = PurePosixPath(normalized)
    if result.is_absolute() or not result.parts:
        raise CorpusBuildError(f"archive member is not a safe relative path: {name!r}")
    return result


def _project_relative_file(value: Any, *, field: str) -> Path:
    """Resolve a manifest project path identically on Windows and POSIX.

    Historical preregistration manifests were created on Windows and store
    backslashes.  Treat separators as manifest syntax, not host syntax, while
    retaining strict containment and traversal rejection.
    """

    raw = str(value or "").strip()
    if raw.startswith("project://"):
        raw = raw[len("project://") :]
    portable = PurePosixPath(raw.replace("\\", "/"))
    if (
        not raw
        or portable.is_absolute()
        or not portable.parts
        or any(part in {"", ".", ".."} or ":" in part for part in portable.parts)
    ):
        raise CorpusBuildError(f"unsafe project path in {field}: {value!r}")
    candidate = ROOT.joinpath(*portable.parts).resolve()
    try:
        candidate.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise CorpusBuildError(f"project path escapes root in {field}: {value!r}") from exc
    return candidate


def _is_symlink(info: zipfile.ZipInfo) -> bool:
    return stat.S_IFMT(info.external_attr >> 16) == stat.S_IFLNK


def _validated_members(archive: zipfile.ZipFile) -> list[tuple[zipfile.ZipInfo, PurePosixPath]]:
    members: list[tuple[zipfile.ZipInfo, PurePosixPath]] = []
    for info in archive.infolist():
        path = _safe_member_path(info.filename)
        if _is_symlink(info):
            raise CorpusBuildError(f"archive contains a symbolic link: {info.filename!r}")
        if not info.is_dir():
            members.append((info, path))
    return members


def _decode_chart(payload: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252"):
        try:
            return payload.decode(encoding)
        except UnicodeDecodeError:
            continue
    return payload.decode("utf-8", errors="replace")


def _audio_filename(chart_payload: bytes) -> PurePosixPath:
    section: str | None = None
    for raw_line in _decode_chart(chart_payload).replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = raw_line.strip()
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip().casefold()
            continue
        if section != "general" or ":" not in line:
            continue
        key, value = line.split(":", 1)
        if key.strip().casefold() != "audiofilename":
            continue
        filename = value.strip()
        if len(filename) >= 2 and filename[0] == filename[-1] and filename[0] in {'"', "'"}:
            filename = filename[1:-1]
        return _safe_member_path(filename)
    raise CorpusBuildError("exact chart does not define [General] AudioFilename")


def _read_member(
    archive: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    max_member_bytes: int,
) -> tuple[bytes, dict[str, Any]]:
    if info.file_size < 0 or info.file_size > max_member_bytes:
        raise CorpusBuildError(
            f"archive member {info.filename!r} is {info.file_size} bytes; "
            f"limit is {max_member_bytes}"
        )
    crc_error: str | None = None
    try:
        with archive.open(info, "r") as handle:
            payload = handle.read(max_member_bytes + 1)
    except zipfile.BadZipFile as exc:
        if "Bad CRC-32" not in str(exc):
            raise
        # A small number of legacy .osz files distributed identically by
        # several mirrors have a stale central-directory CRC.  Decompression,
        # declared length and a media signature are still checked below; the
        # mismatch is preserved in the per-file manifest instead of hidden.
        crc_error = str(exc)
        with archive.open(info, "r") as handle:
            handle._expected_crc = None  # type: ignore[attr-defined]
            payload = handle.read(max_member_bytes + 1)
    if len(payload) > max_member_bytes:
        raise CorpusBuildError(f"archive member {info.filename!r} exceeded extraction limit")
    if len(payload) != info.file_size:
        raise CorpusBuildError(
            f"archive member {info.filename!r} declared {info.file_size} bytes but yielded {len(payload)}"
        )
    actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
    return payload, {
        "zip_crc32_expected": f"{info.CRC:08x}",
        "zip_crc32_actual": f"{actual_crc:08x}",
        "zip_crc32_matches": actual_crc == info.CRC,
        "zip_crc_warning": crc_error,
    }


def _validate_audio_signature(filename: PurePosixPath, payload: bytes) -> None:
    # PurePosixPath('.mp3').suffix is empty even though old osu! maps do use
    # that literal filename.  Match the supported extension from the complete
    # basename.  Legacy encoders also commonly prepend a few hundred NUL bytes
    # before the first MPEG frame, so ignore at most 4096 bytes of NUL padding.
    lower_name = filename.name.casefold()
    suffix = next(
        (candidate for candidate in (".flac", ".mp3", ".ogg", ".oga", ".wav", ".m4a", ".aac") if lower_name.endswith(candidate)),
        "",
    )
    mp3_probe = payload[:4096]
    # Some legacy files prepend an ID3v1-sized TAG block instead of appending
    # it.  Treat exactly that 128-byte metadata block as a permitted prefix.
    if mp3_probe.startswith(b"TAG") and len(mp3_probe) >= 128:
        mp3_probe = mp3_probe[128:]
    mp3_probe = mp3_probe.lstrip(b"\x00")
    mp3_signature = mp3_probe.startswith(b"ID3") or (
        len(mp3_probe) >= 2
        and mp3_probe[0] == 0xFF
        and mp3_probe[1] & 0xE0 == 0xE0
        and mp3_probe[1] & 0x06 != 0
    )
    valid = {
        ".mp3": mp3_signature,
        ".ogg": payload.startswith(b"OggS"),
        ".oga": payload.startswith(b"OggS"),
        ".wav": payload.startswith(b"RIFF") and payload[8:12] == b"WAVE",
        ".flac": payload.startswith(b"fLaC"),
        ".m4a": len(payload) >= 12 and payload[4:8] == b"ftyp",
        ".aac": payload.startswith(b"ADIF") or (len(payload) >= 2 and payload[0] == 0xFF and payload[1] & 0xF0 == 0xF0),
    }
    if suffix not in valid or not valid[suffix]:
        raise CorpusBuildError(
            f"referenced audio {filename.as_posix()!r} does not have a recognised {suffix or 'audio'} signature"
        )


def _select_audio_member(
    members: list[tuple[zipfile.ZipInfo, PurePosixPath]],
    chart_member_path: PurePosixPath,
    audio_filename: PurePosixPath,
) -> tuple[zipfile.ZipInfo, PurePosixPath]:
    by_path: dict[str, list[tuple[zipfile.ZipInfo, PurePosixPath]]] = {}
    for item in members:
        by_path.setdefault(item[1].as_posix().casefold(), []).append(item)

    relative_to_chart = chart_member_path.parent / audio_filename
    candidates = by_path.get(relative_to_chart.as_posix().casefold(), [])
    if not candidates:
        candidates = by_path.get(audio_filename.as_posix().casefold(), [])
    if not candidates and len(audio_filename.parts) == 1:
        candidates = [item for item in members if item[1].name.casefold() == audio_filename.name.casefold()]
    if len(candidates) != 1:
        raise CorpusBuildError(
            f"AudioFilename {audio_filename.as_posix()!r} resolved to {len(candidates)} archive members"
        )
    return candidates[0]


def _replace_directory(staging: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    backup = destination.with_name(f".{destination.name}.old-{uuid.uuid4().hex}")
    if destination.exists():
        destination.replace(backup)
    try:
        staging.replace(destination)
    except BaseException:
        if backup.exists() and not destination.exists():
            backup.replace(destination)
        raise
    else:
        if backup.exists():
            shutil.rmtree(backup)


def _extract_exact_pair(
    archive_path: Path,
    destination: Path,
    source_record: dict[str, Any],
    *,
    max_member_bytes: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    expected_md5 = str(source_record["md5"]).lower()
    expected_sha256 = str(source_record["sha256"]).lower()
    staging_root = destination.parent / ".staging"
    staging = staging_root / f"{destination.name}-{uuid.uuid4().hex}"
    staging.mkdir(parents=True, exist_ok=False)
    try:
        with zipfile.ZipFile(archive_path) as archive:
            members = _validated_members(archive)
            chart_matches: list[
                tuple[zipfile.ZipInfo, PurePosixPath, bytes, dict[str, Any]]
            ] = []
            for info, member_path in members:
                if member_path.suffix.casefold() != ".osu":
                    continue
                payload, integrity = _read_member(
                    archive, info, max_member_bytes=max_member_bytes
                )
                actual_md5, actual_sha256 = _hash_bytes(payload)
                if actual_md5 == expected_md5 and actual_sha256 == expected_sha256:
                    chart_matches.append((info, member_path, payload, integrity))
            if len(chart_matches) > 1:
                raise CorpusBuildError(
                    f"expected exact chart revision appears {len(chart_matches)} times in archive"
                )
            recovery: dict[str, Any] | None = None
            if chart_matches:
                chart_info, chart_member_path, chart_payload, chart_integrity = chart_matches[0]
                chart_archive_name: str | None = chart_info.filename
                chart_source = "set_archive_exact_revision"
            else:
                local_value = source_record.get("path")
                if not local_value:
                    raise CorpusBuildError(
                        "archive lacks the exact chart revision and source manifest has no local chart path"
                    )
                local_chart = _project_relative_file(local_value, field="source manifest chart")
                if not local_chart.is_file():
                    raise CorpusBuildError(
                        f"archive lacks the exact chart revision and local chart is missing: {local_value}"
                    )
                chart_payload = local_chart.read_bytes()
                local_md5, local_sha256 = _hash_bytes(chart_payload)
                if local_md5 != expected_md5 or local_sha256 != expected_sha256:
                    raise CorpusBuildError(
                        "archive lacks the exact chart revision and local human_v2 chart hashes do not match"
                    )
                chart_member_path = PurePosixPath(".")
                chart_archive_name = None
                chart_source = "human_v2_manifest_pinned_local_revision"
                chart_integrity = {
                    "zip_crc32_expected": None,
                    "zip_crc32_actual": None,
                    "zip_crc32_matches": None,
                    "zip_crc_warning": None,
                }
                recovery = {
                    "kind": "archive_chart_revision_mismatch_audio_only_recovery",
                    "archive_exact_chart_match_count": 0,
                    "chart_source_path": str(local_value),
                    "chart_source_md5": local_md5,
                    "chart_source_sha256": local_sha256,
                    "chart_source_hashes_match_manifest": True,
                }
            audio_relative = _audio_filename(chart_payload)
            audio_info, audio_member_path = _select_audio_member(
                members, chart_member_path, audio_relative
            )
            audio_payload, audio_integrity = _read_member(
                archive, audio_info, max_member_bytes=max_member_bytes
            )
            _validate_audio_signature(audio_relative, audio_payload)
            if recovery is not None:
                recovery.update(
                    {
                        "audio_filename_from_exact_chart": audio_relative.as_posix(),
                        "archive_audio_member": audio_member_path.as_posix(),
                        "archive_audio_match_is_unique": True,
                        "archive_chart_bytes_used": False,
                    }
                )

        chart_target = staging / f"{int(source_record['beatmap_id'])}.osu"
        audio_target = staging.joinpath(*audio_relative.parts)
        if chart_target == audio_target:
            raise CorpusBuildError("AudioFilename collides with the retained chart filename")
        audio_target.parent.mkdir(parents=True, exist_ok=True)
        chart_target.write_bytes(chart_payload)
        audio_target.write_bytes(audio_payload)

        chart_md5, chart_sha256 = _hash_bytes(chart_payload)
        audio_md5, audio_sha256 = _hash_bytes(audio_payload)
        chart_record = {
            "archive_name": chart_archive_name,
            "source": chart_source,
            "path": str((destination / chart_target.name).relative_to(ROOT)),
            "bytes": len(chart_payload),
            "md5": chart_md5,
            "sha256": chart_sha256,
            **chart_integrity,
        }
        audio_record = {
            "audio_filename": audio_relative.as_posix(),
            "archive_name": audio_member_path.as_posix(),
            "path": str((destination.joinpath(*audio_relative.parts)).relative_to(ROOT)),
            "bytes": len(audio_payload),
            "md5": audio_md5,
            "sha256": audio_sha256,
            **audio_integrity,
        }
        _replace_directory(staging, destination)
        return chart_record, audio_record, recovery
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        try:
            staging_root.rmdir()
        except OSError:
            pass


def _download_archive(
    url: str,
    target: Path,
    *,
    retries: int,
    backoff: float,
    timeout: float,
    max_archive_bytes: int,
) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.part")
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            md5 = hashlib.md5()
            sha256 = hashlib.sha256()
            size = 0
            with urllib.request.urlopen(request, timeout=timeout) as response, temporary.open("wb") as output:
                content_length = response.headers.get("Content-Length")
                if content_length and int(content_length) > max_archive_bytes:
                    raise CorpusBuildError(
                        f"archive Content-Length {content_length} exceeds {max_archive_bytes}"
                    )
                while True:
                    block = response.read(CHUNK_BYTES)
                    if not block:
                        break
                    size += len(block)
                    if size > max_archive_bytes:
                        raise CorpusBuildError(f"archive exceeded {max_archive_bytes} bytes")
                    output.write(block)
                    md5.update(block)
                    sha256.update(block)
                output.flush()
                os.fsync(output.fileno())
            with zipfile.ZipFile(temporary) as archive:
                _validated_members(archive)
            temporary.replace(target)
            return {
                "path": str(target.relative_to(ROOT)),
                "bytes": size,
                "md5": md5.hexdigest(),
                "sha256": sha256.hexdigest(),
                "retrieval": "downloaded",
            }, errors
        except Exception as exc:
            errors.append(f"attempt {attempt}/{retries}: {type(exc).__name__}: {exc}")
            temporary.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(backoff * (2 ** (attempt - 1)))
    raise CorpusBuildError("; ".join(errors))


def _cached_output(
    existing: dict[str, Any] | None,
    source_record: dict[str, Any],
) -> dict[str, Any] | None:
    if not existing or existing.get("status") != "verified":
        return None
    chart = existing.get("chart") or {}
    audio = existing.get("audio") or {}
    try:
        chart_path = ROOT / chart["path"]
        audio_path = ROOT / audio["path"]
        chart_size, chart_md5, chart_sha256 = _hash_path(chart_path)
        audio_size, audio_md5, audio_sha256 = _hash_path(audio_path)
    except (KeyError, OSError):
        return None
    if (
        chart_size != int(chart.get("bytes", -1))
        or chart_md5 != str(source_record["md5"]).lower()
        or chart_sha256 != str(source_record["sha256"]).lower()
        or chart_md5 != str(chart.get("md5", "")).lower()
        or chart_sha256 != str(chart.get("sha256", "")).lower()
        or audio_size != int(audio.get("bytes", -1))
        or audio_md5 != str(audio.get("md5", "")).lower()
        or audio_sha256 != str(audio.get("sha256", "")).lower()
    ):
        return None
    result = dict(existing)
    result["status"] = "verified"
    result["retrieval"] = "cached_output"
    result["error"] = None
    result["verified_at"] = _utc_now()
    return result


def _archive_metadata(path: Path, retrieval: str) -> dict[str, Any]:
    size, md5, sha256 = _hash_path(path)
    with zipfile.ZipFile(path) as archive:
        _validated_members(archive)
    return {
        "path": str(path.relative_to(ROOT)),
        "bytes": size,
        "md5": md5,
        "sha256": sha256,
        "retrieval": retrieval,
    }


def _process_one(
    source_record: dict[str, Any],
    existing: dict[str, Any] | None,
    *,
    output: Path,
    archives: Path,
    split: str,
    mirror_template: str,
    mirror_label: str,
    retries: int,
    backoff: float,
    timeout: float,
    max_archive_bytes: int,
    max_member_bytes: int,
    delete_archives: bool,
) -> dict[str, Any]:
    set_id = int(source_record["set_id"])
    beatmap_id = int(source_record["beatmap_id"])
    url = mirror_template.format(set_id=set_id, beatmap_id=beatmap_id)
    common = {
        "set_id": set_id,
        "beatmap_id": beatmap_id,
        "sample_id": f"human-{split}:{set_id}:{beatmap_id}",
        "split": split,
        "source_url": url,
        "source_mirror": mirror_label,
        "expected_chart_md5": str(source_record["md5"]).lower(),
        "expected_chart_sha256": str(source_record["sha256"]).lower(),
    }
    cached = _cached_output(existing, source_record)
    if cached is not None:
        # Preserve the endpoint that actually supplied a cached chart/audio
        # pair.  This matters when a later repair pass is configured with a
        # different public mirror: cached rows must not silently acquire the
        # new mirror's provenance.
        return {**common, **cached}

    archive_path = archives / f"{set_id}.osz"
    archive_record: dict[str, Any] | None = None
    retrieval_errors: list[str] = []
    try:
        if archive_path.is_file():
            try:
                archive_record = _archive_metadata(archive_path, "cached_archive")
            except Exception as exc:
                retrieval_errors.append(f"discarded cached archive: {type(exc).__name__}: {exc}")
                archive_path.unlink(missing_ok=True)
        if archive_record is None:
            archive_record, download_errors = _download_archive(
                url,
                archive_path,
                retries=retries,
                backoff=backoff,
                timeout=timeout,
                max_archive_bytes=max_archive_bytes,
            )
            retrieval_errors.extend(download_errors)

        try:
            chart_record, audio_record, recovery = _extract_exact_pair(
                archive_path,
                output / str(set_id),
                source_record,
                max_member_bytes=max_member_bytes,
            )
        except Exception as first_exc:
            if archive_record.get("retrieval") != "cached_archive":
                raise
            retrieval_errors.append(
                f"cached archive extraction failed; refreshed: {type(first_exc).__name__}: {first_exc}"
            )
            archive_path.unlink(missing_ok=True)
            archive_record, download_errors = _download_archive(
                url,
                archive_path,
                retries=retries,
                backoff=backoff,
                timeout=timeout,
                max_archive_bytes=max_archive_bytes,
            )
            retrieval_errors.extend(download_errors)
            chart_record, audio_record, recovery = _extract_exact_pair(
                archive_path,
                output / str(set_id),
                source_record,
                max_member_bytes=max_member_bytes,
            )

        archive_record["retained"] = not delete_archives
        if delete_archives:
            archive_path.unlink(missing_ok=True)
            archive_record["path"] = None
        return {
            **common,
            "status": "verified",
            "retrieval": archive_record["retrieval"],
            "archive": archive_record,
            "chart": chart_record,
            "audio": audio_record,
            "materialization": (
                recovery["kind"] if recovery is not None else "archive_exact_chart_audio_pair"
            ),
            "recovery": recovery,
            "warnings": retrieval_errors,
            "error": None,
            "verified_at": _utc_now(),
        }
    except Exception as exc:
        return {
            **common,
            "status": "error",
            "retrieval": archive_record.get("retrieval") if archive_record else None,
            "archive": archive_record,
            "chart": None,
            "audio": None,
            "warnings": retrieval_errors,
            "error": f"{type(exc).__name__}: {exc}",
            "verified_at": _utc_now(),
        }


def _select_split_records(
    path: Path, split: str, limit: int | None
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    split = str(split).strip().casefold()
    if split == "final_test":
        raise CorpusBuildError("final_test chart/audio materialisation is forbidden")
    if split not in ALLOWED_SPLITS:
        raise CorpusBuildError(
            f"unsupported human audio split {split!r}; allowed: {sorted(ALLOWED_SPLITS)}"
        )
    source = json.loads(path.read_text(encoding="utf-8"))
    selected: list[dict[str, Any]] = []
    for record in source.get("records", []):
        if str(record.get("split") or "").strip().casefold() != split:
            continue
        if record.get("status") != "verified":
            raise CorpusBuildError(
                f"source manifest contains non-verified {split} set {record.get('set_id')}"
            )
        md5 = str(record.get("md5", "")).lower()
        expected_md5 = str(record.get("expected_md5", "")).lower()
        sha256 = str(record.get("sha256", "")).lower()
        if len(md5) != 32 or md5 != expected_md5 or len(sha256) != 64:
            raise CorpusBuildError(f"invalid source hashes for {split} set {record.get('set_id')}")
        selected.append(record)
    if limit is not None:
        selected = selected[:limit]
    if not selected:
        raise CorpusBuildError(f"source manifest has no selected {split} records")
    return source, selected


def _select_calibration_records(
    path: Path, limit: int | None
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compatibility wrapper for older callers; new code must pass a split explicitly."""

    return _select_split_records(path, "calibration", limit)


def _read_existing_records(
    path: Path, expected_split: str | None = None
) -> dict[int, dict[str, Any]]:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    declared_split = str(data.get("source_split") or "").strip().casefold()
    if expected_split is not None:
        expected_split = str(expected_split).strip().casefold()
        if expected_split not in ALLOWED_SPLITS:
            raise CorpusBuildError(f"refusing existing manifest for forbidden split {expected_split!r}")
        if declared_split and declared_split != expected_split:
            raise CorpusBuildError(
                f"existing corpus manifest split {declared_split!r} does not match requested "
                f"split {expected_split!r}: {path}"
            )
    result = {
        int(item["set_id"]): _normalise_existing_record(item)
        for item in data.get("records", [])
    }
    if expected_split is not None:
        wrong = sorted(
            set_id
            for set_id, item in result.items()
            if str(item.get("split") or "").strip().casefold() != expected_split
        )
        if wrong:
            raise CorpusBuildError(
                f"existing corpus contains rows outside requested split {expected_split!r}: {wrong[:20]}"
            )
    return result


def _mirror_label_from_source_url(value: Any) -> str | None:
    try:
        hostname = (urlparse(str(value)).hostname or "").casefold()
    except ValueError:
        return None
    if hostname == "mirror.hinamizawa.ai":
        return MIRROR_LABEL
    if hostname in {"api.nerinyan.moe", "dl.nerinyan.moe"}:
        return NERINYAN_LABEL
    if hostname == "dl.sayobot.cn" or hostname.endswith(".sayobot.cn"):
        return SAYOBOT_LABEL
    return hostname or None


def _normalise_existing_record(record: dict[str, Any]) -> dict[str, Any]:
    """Backfill provenance fields omitted by early resumable-corpus builds.

    This is a metadata-only migration.  It never manufactures evidence: an
    exact-archive classification is backfilled only when the legacy record
    retained the selected chart's archive member name, both frozen chart
    hashes, and the ZIP integrity fields.  The independent final audit then
    re-hashes every retained file against the preregistered source manifest.
    """

    result = dict(record)
    changes: list[str] = []
    row_split = str(result.get("split") or "").strip().casefold()
    if row_split in ALLOWED_SPLITS:
        expected_sample_id = (
            f"human-{row_split}:{int(result['set_id'])}:{int(result['beatmap_id'])}"
        )
        if result.get("sample_id") != expected_sample_id:
            result["sample_id"] = expected_sample_id
            changes.append("sample_id_from_explicit_split_and_ids")
    inferred_mirror = _mirror_label_from_source_url(result.get("source_url"))
    if inferred_mirror and result.get("source_mirror") != inferred_mirror:
        result["source_mirror"] = inferred_mirror
        changes.append("source_mirror_from_recorded_source_url_hostname")

    if result.get("status") == "verified":
        chart = dict(result.get("chart") or {})
        recovery = result.get("recovery")
        if not chart.get("source"):
            if isinstance(recovery, dict) and recovery.get("kind") == (
                "archive_chart_revision_mismatch_audio_only_recovery"
            ):
                chart["source"] = "human_v2_manifest_pinned_local_revision"
                changes.append("chart_source_from_explicit_audio_only_recovery")
            elif (
                chart.get("archive_name")
                and chart.get("md5")
                and chart.get("sha256")
                and "zip_crc32_actual" in chart
                and "zip_crc32_expected" in chart
            ):
                chart["source"] = "set_archive_exact_revision"
                changes.append("chart_source_from_legacy_selected_archive_member_record")
        result["chart"] = chart

        if not result.get("materialization"):
            if isinstance(recovery, dict) and recovery.get("kind"):
                result["materialization"] = recovery["kind"]
                changes.append("materialization_from_explicit_recovery_kind")
            elif chart.get("source") == "set_archive_exact_revision":
                result["materialization"] = "archive_exact_chart_audio_pair"
                changes.append("materialization_from_legacy_selected_archive_member_record")

    if changes:
        previous = result.get("provenance_backfill")
        previous_changes = []
        if isinstance(previous, dict):
            previous_changes = [str(item) for item in previous.get("changes", [])]
        result["provenance_backfill"] = {
            "schema_version": 1,
            "kind": "legacy_manifest_metadata_backfill",
            "changes": sorted(set(previous_changes + changes)),
            "retained_files_changed": False,
            "basis": (
                "recorded source URL and legacy selected-member/hash/ZIP-integrity fields; "
                "retained files are independently re-hashed by audit_whitebox_audio_corpus.py"
            ),
        }
    return result


def _replace_manifest_with_retry(temporary: Path, path: Path, attempts: int = 12) -> None:
    """Replace a manifest despite short-lived Windows reader/AV sharing locks."""

    for attempt in range(attempts):
        try:
            temporary.replace(path)
            return
        except OSError as exc:
            # WinError 5/32 and PermissionError are observed when a read-only
            # monitor or antivirus holds the old manifest without delete-share.
            retryable = isinstance(exc, PermissionError) or getattr(exc, "winerror", None) in {5, 32}
            if not retryable or attempt + 1 >= attempts:
                raise
            time.sleep(min(0.05 * (2**attempt), 1.0))


def _atomic_write_manifest(path: Path, metadata: dict[str, Any], records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(records, key=lambda item: int(item["set_id"]))
    payload = {
        **metadata,
        "updated_at": _utc_now(),
        "status_counts": {
            status: sum(1 for item in rows if item.get("status") == status)
            for status in sorted({str(item.get("status")) for item in rows})
        },
        "records": rows,
    }
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        _replace_manifest_with_retry(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Build an exact-revision human development or calibration chart/audio corpus from public archives."
        )
    )
    parser.add_argument("--source-manifest", type=Path, default=DEFAULT_SOURCE_MANIFEST)
    parser.add_argument(
        "--split",
        choices=("development", "calibration"),
        default="calibration",
        help="development is a training-negative corpus; calibration remains independent human-null data.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archives", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--backoff", type=float, default=1.5)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--delete-archives", action="store_true")
    parser.add_argument(
        "--retry-errors-only",
        action="store_true",
        help=(
            "Process only selected rows whose existing manifest status is not verified. "
            "All selected rows remain in the output manifest."
        ),
    )
    parser.add_argument("--mirror-template", default=MIRROR_TEMPLATE)
    parser.add_argument("--mirror-label", default=MIRROR_LABEL)
    parser.add_argument("--mirror-documentation", default=MIRROR_DOCUMENTATION)
    parser.add_argument("--max-archive-mib", type=int, default=1024)
    parser.add_argument("--max-member-mib", type=int, default=512)
    args = parser.parse_args()

    if args.workers < 1 or args.retries < 1:
        raise SystemExit("--workers and --retries must be positive")
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be positive")

    source_manifest = args.source_manifest.resolve()
    output = args.output.resolve()
    archives = (args.archives or output.with_name(f"{output.name}_archives")).resolve()
    manifest = (args.manifest or output / "manifest.json").resolve()
    source, selected = _select_split_records(source_manifest, args.split, args.limit)
    existing = _read_existing_records(manifest, args.split)
    selected_ids = {int(item["set_id"]) for item in selected}
    results = {set_id: item for set_id, item in existing.items() if set_id in selected_ids}
    work_records = selected
    if args.retry_errors_only:
        work_records = [
            record
            for record in selected
            if results.get(int(record["set_id"]), {}).get("status") != "verified"
        ]
    source_size, source_md5, source_sha256 = _hash_path(source_manifest)
    metadata = {
        "schema_version": 1,
        "purpose": (
            "white-box human training-negative development corpus"
            if args.split == "development"
            else "white-box independent human-null calibration corpus"
        ),
        "source_manifest": str(source_manifest),
        "source_manifest_bytes": source_size,
        "source_manifest_md5": source_md5,
        "source_manifest_sha256": source_sha256,
        "source_split": args.split,
        "selected_records": len(selected),
        "selection_order": "source manifest order, then --limit",
        "source_manifest_split_records": sum(
            1 for item in source.get("records", []) if item.get("split") == args.split
        ),
        "source_manifest_calibration_records": sum(
            1 for item in source.get("records", []) if item.get("split") == "calibration"
        ),
        "source_manifest_development_records": sum(
            1 for item in source.get("records", []) if item.get("split") == "development"
        ),
        "intended_use": (
            "model fitting as label-0 human development examples"
            if args.split == "development"
            else "post-fit threshold and conformal calibration only; never model fitting"
        ),
        "forbidden_split": "final_test",
        "independence_unit": "unique BeatmapSetID/source song",
        "split_isolation": {
            "selected_split": args.split,
            "allowed_materialisation_splits": sorted(ALLOWED_SPLITS),
            "forbidden_split": "final_test",
            "final_test_chart_or_audio_files_accessed": False,
        },
        "archive_source": "authoritative per-record source_mirror and source_url; mixed public mirrors allowed",
        "archive_source_provenance_policy": (
            "Each successful row retains the mirror label and URL that supplied its retained pair; "
            "a retry pass never relabels cached rows."
        ),
        "last_pass_archive_source": args.mirror_label,
        "last_pass_archive_source_documentation": args.mirror_documentation,
        "last_pass_mirror_template": args.mirror_template,
        "output": str(output),
        "archives": str(archives),
        "delete_archives": args.delete_archives,
        "last_pass_retry_errors_only": args.retry_errors_only,
        "last_pass_work_records": len(work_records),
    }
    _atomic_write_manifest(manifest, metadata, results.values())

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                _process_one,
                record,
                results.get(int(record["set_id"])),
                output=output,
                archives=archives,
                split=args.split,
                mirror_template=args.mirror_template,
                mirror_label=args.mirror_label,
                retries=args.retries,
                backoff=args.backoff,
                timeout=args.timeout,
                max_archive_bytes=args.max_archive_mib * 1024 * 1024,
                max_member_bytes=args.max_member_mib * 1024 * 1024,
                delete_archives=args.delete_archives,
            ): record
            for record in work_records
        }
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            record = futures[future]
            try:
                result = future.result()
            except BaseException as exc:
                result = {
                    "set_id": int(record["set_id"]),
                    "beatmap_id": int(record["beatmap_id"]),
                    "sample_id": (
                        f"human-{args.split}:{int(record['set_id'])}:{int(record['beatmap_id'])}"
                    ),
                    "split": args.split,
                    "source_url": args.mirror_template.format(
                        set_id=int(record["set_id"]), beatmap_id=int(record["beatmap_id"])
                    ),
                    "status": "error",
                    "error": f"worker failure: {type(exc).__name__}: {exc}",
                    "verified_at": _utc_now(),
                }
            results[int(record["set_id"])] = result
            _atomic_write_manifest(manifest, metadata, results.values())
            print(
                f"[{index:04d}/{len(work_records):04d}] set={record['set_id']} "
                f"beatmap={record['beatmap_id']} status={result['status']} "
                f"retrieval={result.get('retrieval')}",
                flush=True,
            )

    failures = [item for item in results.values() if item.get("status") != "verified"]
    print(manifest, flush=True)
    print(f"verified={len(results) - len(failures)} errors={len(failures)}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
