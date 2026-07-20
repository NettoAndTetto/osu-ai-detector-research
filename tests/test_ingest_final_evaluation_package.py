from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path

import pytest

from scripts import ingest_final_evaluation_package as ingest


def _json(value) -> bytes:
    return json.dumps(value, sort_keys=True).encode()


def _archive(tmp_path: Path, *, extra: str | None = None) -> tuple[Path, Path]:
    payload = "a" * 64
    summary_name = "artifacts/final_evaluation/evaluation_summary.json"
    summary = _json(
        {
            "freeze_payload_sha256": payload,
            "audit": {
                "semantic_viability": {
                    phase: {
                        "status": "passed",
                        "audio_backed_maps": 1,
                        "deep_eligible_maps": 1,
                        "calibrated_upstream_abstention_maps": 0,
                        "cohorts": {
                            ("human_final_test" if phase == "final" else "generated_holdout"): {
                                "maps": 1,
                                "exact_checkpoint_coverage_maps": 1,
                                "deep_eligible_maps": 1,
                                "calibrated_upstream_abstention_maps": 0,
                                "usable_maps": {"whitebox": 1, "deep_fusion": 1},
                            }
                        },
                    }
                    for phase in ("external", "final")
                }
            },
        }
    )
    members = [{"archive_name": summary_name, "bytes": len(summary)}]
    if extra:
        members.append({"archive_name": extra, "bytes": 1})
    manifest = _json({"freeze_payload_sha256": payload, "members": members})
    archive_path = tmp_path / "result.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        for name, data in ((summary_name, summary), (ingest.PACKAGE_MANIFEST, manifest)):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
        if extra:
            info = tarfile.TarInfo(extra)
            info.size = 1
            archive.addfile(info, io.BytesIO(b"x"))
    sha_path = tmp_path / "result.tar.gz.sha256"
    sha_path.write_text(f"{hashlib.sha256(archive_path.read_bytes()).hexdigest()}  result.tar.gz\n")
    return archive_path, sha_path


def test_ingest_accepts_exact_semantically_viable_package(tmp_path: Path) -> None:
    archive, sha = _archive(tmp_path)
    destination = tmp_path / "accepted"
    result = ingest.ingest(archive_path=archive, sha_path=sha, destination=destination)
    assert result["status"] == "accepted"
    assert (destination / "artifacts/final_evaluation/evaluation_summary.json").is_file()


def test_ingest_rejects_recovery_checkpoint_member(tmp_path: Path) -> None:
    archive, sha = _archive(tmp_path, extra="artifacts/final_evaluation/.checkpoints/raw.bin")
    with pytest.raises(ValueError, match="forbidden recovery checkpoints"):
        ingest.ingest(archive_path=archive, sha_path=sha, destination=tmp_path / "rejected")


def test_semantics_accepts_audited_calibrated_upstream_abstention() -> None:
    payload = "a" * 64
    summary = {
        "freeze_payload_sha256": payload,
        "audit": {
            "semantic_viability": {
                phase: {
                    "status": "passed",
                    "audio_backed_maps": 3,
                    "deep_eligible_maps": 2,
                    "calibrated_upstream_abstention_maps": 1,
                    "cohorts": {
                        ("human_final_test" if phase == "final" else "generated_holdout"): {
                            "maps": 3,
                            "exact_checkpoint_coverage_maps": 3,
                            "deep_eligible_maps": 2,
                            "calibrated_upstream_abstention_maps": 1,
                            "usable_maps": {"whitebox": 3, "deep_fusion": 2},
                        }
                    },
                }
                for phase in ("external", "final")
            }
        },
    }
    ingest._validate_semantics(summary, {"freeze_payload_sha256": payload})


def test_semantics_rejects_unaccounted_deep_fusion_gap() -> None:
    payload = "a" * 64
    summary = {
        "freeze_payload_sha256": payload,
        "audit": {
            "semantic_viability": {
                phase: {
                    "status": "passed",
                    "audio_backed_maps": 3,
                    "deep_eligible_maps": 2,
                    "calibrated_upstream_abstention_maps": 1,
                    "cohorts": {
                        ("human_final_test" if phase == "final" else "generated_holdout"): {
                            "maps": 3,
                            "exact_checkpoint_coverage_maps": 3,
                            "deep_eligible_maps": 2,
                            "calibrated_upstream_abstention_maps": 1,
                            "usable_maps": {"whitebox": 3, "deep_fusion": 1},
                        }
                    },
                }
                for phase in ("external", "final")
            }
        },
    }
    with pytest.raises(ValueError, match="unusable learned channel"):
        ingest._validate_semantics(summary, {"freeze_payload_sha256": payload})
