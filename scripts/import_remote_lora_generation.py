from __future__ import annotations

"""Authenticate and atomically import the remote official-LoRA robustness corpus."""

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from osu_ai_detector.corpus_integrity import verify_generation_manifests  # noqa: E402
from osu_ai_detector.evaluation_freeze import (  # noqa: E402
    project_token,
    validate_lora_robustness_manifest,
)


REMOTE_WORKSPACE = "/home/pkudsa/osu-ai-v32/workspace/osu_ai_detection"
REMOTE_SOURCE = f"{REMOTE_WORKSPACE}/data/paired_v3/lora_source_heldout"
GENERATOR_COMMIT = "f345d7dbd5e9fc94741c81e3f08dc2fd0d048a70"
PREREG = ROOT / "data/manifests/paired_v3_lora_robustness_preregistered.json"
SET_IDS = {821400, 1297624, 1781993, 1789344, 1889079, 1918584, 1949275, 2176903, 2295361, 2509519}
SEED_DIFFICULTIES = {505: (4.5, False), 606: (6.5, True)}
STAGES: dict[str, dict[str, Any]] = {
    "paired_v3_v30-current_lora-2025_external_generation": {
        "config": "v30",
        "model_path": "OliBomby/Mapperatorinator-v30",
        "model_revision": "a4c6e6e69c055711c2293d63161c0e52980e56a1",
        "adapter_name": "v30_2025",
        "lora_path": "OliBomby/Mapperatorinator-v30-LoRA-2025",
        "lora_revision": "f6e6dd796989ebf031d958f2cd24bec6261eadd4",
        "lora_weight_sha256": "a5fb086e03bab9f9f173d8bdba153df3a9dea0508f40a4a18172a43e38fada95",
        "lora_weight_bytes": 56_667_576,
    },
    "paired_v3_v30-current_lora-kroytz_external_generation": {
        "config": "v30",
        "model_path": "OliBomby/Mapperatorinator-v30",
        "model_revision": "a4c6e6e69c055711c2293d63161c0e52980e56a1",
        "adapter_name": "v30_kroytz",
        "lora_path": "OliBomby/Mapperatorinator-v30-LoRA-Kroytz",
        "lora_revision": "ae24b94087051574267571ff73b5c74c751838a7",
        "lora_weight_sha256": "36da19755e486adee4c0bfa689bbc87605566d5c00e75bc42fc62c6b666ef43c",
        "lora_weight_bytes": 56_667_576,
    },
    "paired_v3_v32-current_lora-kroytz_external_generation": {
        "config": "v32",
        "model_path": "OliBomby/Mapperatorinator-v32",
        "model_revision": "74f22583400d259bf424819e11027c17933efe54",
        "adapter_name": "v32_kroytz",
        "lora_path": "OliBomby/Mapperatorinator-v32-LoRA-Kroytz",
        "lora_revision": "c3f4197344834a48de4b4bc3b884b7037acb67ac",
        "lora_weight_sha256": "a74106a0d80263ec65ce4fa4fdb8a70655ec58a1310e2dec716b5e08f8882b62",
        "lora_weight_bytes": 44_851_864,
    },
    "paired_v3_v32-current_lora-voxell_external_generation": {
        "config": "v32",
        "model_path": "OliBomby/Mapperatorinator-v32",
        "model_revision": "74f22583400d259bf424819e11027c17933efe54",
        "adapter_name": "v32_voxell",
        "lora_path": "OliBomby/Mapperatorinator-v32-LoRA-Voxell",
        "lora_revision": "39b5408d39bf702068c71b93feda41713674bb32",
        "lora_weight_sha256": "69f235b453f26c882d621b52c6c92e23d951fae25374e80ed2c9a70a356f4537",
        "lora_weight_bytes": 95_583_184,
    },
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_members(archive: tarfile.TarFile) -> list[tarfile.TarInfo]:
    allowed_evidence = {
        "state/cache-validation.json",
        "state/partial-rebase-receipt.json",
        "state/generation-validation.json",
        "state/gpu_identity.txt",
        "state/started_utc.txt",
        "state/finished_utc.txt",
        "state/worker.exit",
        "logs/validation.log",
        "logs/package-validation.log",
        *(f"logs/{stage}.log" for stage in STAGES),
        *(f"data/manifests/{stage}.json" for stage in STAGES),
    }
    seen: set[str] = set()
    payloads: set[str] = set()
    members = archive.getmembers()
    for member in members:
        name = PurePosixPath(member.name)
        if name.is_absolute() or ".." in name.parts:
            raise ValueError(f"unsafe archive path: {member.name!r}")
        if member.issym() or member.islnk() or member.isdev() or member.isfifo():
            raise ValueError(f"archive contains a non-regular payload: {member.name!r}")
        normalized = name.as_posix().rstrip("/")
        if normalized in seen:
            raise ValueError(f"archive duplicates a payload path: {normalized}")
        seen.add(normalized)
        if member.isdir():
            continue
        if not member.isfile():
            raise ValueError(f"unsupported archive member: {member.name!r}")
        if normalized in allowed_evidence:
            payloads.add(normalized)
            continue
        parts = name.parts
        if (
            len(parts) == 6
            and parts[:2] == ("state", "partial-rebase-evidence")
            and parts[2].isdigit()
            and parts[3].startswith("seed")
            and parts[3][4:].isdigit()
            and parts[4] == "sample.json"
        ):
            raise ValueError(f"unexpected partial-rebase evidence depth: {normalized}")
        if (
            len(parts) == 5
            and parts[:2] == ("state", "partial-rebase-evidence")
            and parts[2].isdigit()
            and parts[3].startswith("seed")
            and parts[3][4:].isdigit()
            and parts[4] == "sample.json"
        ):
            payloads.add(normalized)
            continue
        if (
            len(parts) == 7
            and parts[:3] == ("data", "paired_v3", "generated")
            and parts[3] in STAGES
            and parts[4].isdigit()
            and parts[5].startswith("seed")
            and parts[5][4:].isdigit()
            and parts[6] in {"beatmap.osu", "sample.json"}
        ):
            payloads.add(normalized)
            continue
        raise ValueError(f"unexpected archive payload: {normalized}")
    if not allowed_evidence.issubset(payloads):
        raise ValueError(f"archive is missing evidence: {sorted(allowed_evidence - payloads)}")
    generated = [name for name in payloads if name.startswith("data/paired_v3/generated/")]
    if len(generated) != 160:
        raise ValueError(f"expected 160 generated files, observed {len(generated)}")
    return members


def _relative_remote(value: object, prefix: str, context: str) -> str:
    text = str(value or "").replace("\\", "/")
    prefix = prefix.rstrip("/")
    if not text.startswith(prefix + "/"):
        raise ValueError(f"{context} is outside the registered remote prefix: {text}")
    suffix = PurePosixPath(text[len(prefix) + 1 :])
    if not suffix.parts or ".." in suffix.parts:
        raise ValueError(f"{context} has an unsafe suffix")
    return suffix.as_posix()


def _sample_matches_manifest(sample: object, record: dict[str, Any]) -> bool:
    """Accept only the expected cache-marker delta from a reused sample.

    Mapperatorinator writes ``sample.json`` when an output is first generated.
    On a resumed run the aggregate manifest marks that same byte-verified row
    as ``cached`` without rewriting the sidecar's original ``generated``
    marker.  Every identity, input, output and metric field must still match.
    """

    if not isinstance(sample, dict):
        return False
    if sample == record:
        return True
    if record.get("status") != "cached" or sample.get("status") != "generated":
        return False
    normalized = dict(sample)
    normalized["status"] = "cached"
    return normalized == record


def _local_snapshots(hf_home: Path) -> dict[str, Path]:
    os.environ["HF_HOME"] = str(hf_home.resolve())
    os.environ["HUGGINGFACE_HUB_CACHE"] = str((hf_home / "hub").resolve())
    os.environ["HF_HUB_OFFLINE"] = "1"
    from huggingface_hub import snapshot_download

    result: dict[str, Path] = {}
    for stage, spec in STAGES.items():
        snapshot = Path(
            snapshot_download(
                repo_id=spec["lora_path"],
                revision=spec["lora_revision"],
                local_files_only=True,
            )
        ).resolve()
        weight = snapshot / "adapter_model.safetensors"
        if (
            not weight.is_file()
            or weight.stat().st_size != spec["lora_weight_bytes"]
            or _sha256(weight) != spec["lora_weight_sha256"]
        ):
            raise ValueError(f"local LoRA snapshot identity mismatch: {stage}")
        result[stage] = snapshot
    return result


def _validate_remote_receipt(staging: Path) -> tuple[Path, dict[str, Any]]:
    path = staging / "state/generation-validation.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    if (
        value.get("schema_version") != 1
        or value.get("status") != "verified_complete"
        or value.get("verified_rows") != 80
    ):
        raise ValueError("remote LoRA validation receipt is incomplete")
    descriptors = value.get("manifests")
    if not isinstance(descriptors, list) or len(descriptors) != 4:
        raise ValueError("remote LoRA validation receipt has no four-manifest binding")
    by_role = {str(item.get("role")): item for item in descriptors if isinstance(item, dict)}
    for index, stage in enumerate(STAGES, 1):
        manifest = staging / "data/manifests" / f"{stage}.json"
        descriptor = by_role.get(f"lora_robustness_child_{index}")
        if not isinstance(descriptor, dict):
            raise ValueError(f"remote receipt is missing LoRA child {index}")
        if descriptor.get("sha256") != _sha256(manifest) or descriptor.get("bytes") != manifest.stat().st_size:
            raise ValueError(f"remote receipt child {index} does not bind the packaged manifest")
    return path, value


def _rewrite_manifest(
    source: Path,
    destination: Path,
    *,
    stage: str,
    staged_output: Path,
    archive_sha256: str,
    log_sha256: str,
    validation_sha256: str,
    lora_snapshot_path: str,
) -> dict[str, str]:
    value = json.loads(source.read_text(encoding="utf-8"))
    spec = STAGES[stage]
    prereg_sha = _sha256(PREREG)
    expected_header = {
        "schema_version": 2,
        "generator_repository": "https://github.com/OliBomby/Mapperatorinator",
        "generator_commit": GENERATOR_COMMIT,
        "source_revision": "current",
        "config": spec["config"],
        "model_path": spec["model_path"],
        "model_revision": spec["model_revision"],
        "lora_adapter_name": spec["adapter_name"],
        "lora_path": spec["lora_path"],
        "lora_revision": spec["lora_revision"],
        "lora_weight_sha256": spec["lora_weight_sha256"],
        "preregistration_manifest_sha256": prereg_sha,
        "split": "test",
        "duration_ms": 45_000,
        "precision": "bf16",
        "seeds": [505, 606],
        "difficulties": [4.5, 6.5],
        "seed_difficulties": [
            {"seed": 505, "difficulty": 4.5},
            {"seed": 606, "difficulty": 6.5},
        ],
    }
    for field, expected in expected_header.items():
        if value.get(field) != expected:
            raise ValueError(f"{source.name}: {field} drifted: {value.get(field)!r}")
    prereg_suffix = _relative_remote(
        value.get("preregistration_manifest"), REMOTE_WORKSPACE, "preregistration manifest"
    )
    if prereg_suffix != "data/manifests/paired_v3_lora_robustness_preregistered.json":
        raise ValueError(f"{source.name}: preregistration path drifted")
    records = value.get("records")
    if not isinstance(records, list) or len(records) != 20:
        raise ValueError(f"{source.name}: expected 20 records")
    keys: set[tuple[int, int]] = set()
    for index, record in enumerate(records):
        if not isinstance(record, dict) or record.get("status") not in {"generated", "cached"}:
            raise ValueError(f"{source.name}: row {index} is incomplete")
        set_id, seed = int(record["set_id"]), int(record["seed"])
        key = (set_id, seed)
        keys.add(key)
        expected_difficulty, expected_hitsounded = SEED_DIFFICULTIES[seed]
        for field, expected in {
            "config": spec["config"],
            "source_revision": "current",
            "model_path": spec["model_path"],
            "model_revision": spec["model_revision"],
            "lora_adapter_name": spec["adapter_name"],
            "lora_path": spec["lora_path"],
            "lora_revision": spec["lora_revision"],
            "lora_weight_sha256": spec["lora_weight_sha256"],
            "difficulty": expected_difficulty,
            "hitsounded": expected_hitsounded,
        }.items():
            if record.get(field) != expected:
                raise ValueError(f"{source.name}: row {index} {field} drifted")
        output_prefix = f"{REMOTE_WORKSPACE}/data/paired_v3/generated/{stage}"
        output_suffix = _relative_remote(record.get("output"), output_prefix, f"row {index} output")
        if output_suffix != f"{set_id}/seed{seed}/beatmap.osu":
            raise ValueError(f"{source.name}: row {index} output layout drifted")
        output = staged_output / output_suffix
        sample = output.with_name("sample.json")
        if not output.is_file() or _sha256(output) != record.get("output_sha256"):
            raise ValueError(f"{source.name}: row {index} output bytes drifted")
        sample_record = json.loads(sample.read_text(encoding="utf-8"))
        if not _sample_matches_manifest(sample_record, record):
            raise ValueError(f"{source.name}: row {index} sample differs from the manifest")
        for field in ("reference", "audio"):
            suffix = _relative_remote(record.get(field), REMOTE_SOURCE, f"row {index} {field}")
            local = ROOT / "data/paired_v3/source" / suffix
            if not local.is_file() or _sha256(local) != record.get(f"{field}_sha256"):
                raise ValueError(f"{source.name}: row {index} {field} bytes drifted")
            record[field] = f"data/paired_v3/source/{suffix}"
        record["output"] = f"data/paired_v3/generated/{stage}/{output_suffix}"
        sample.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if keys != {(set_id, seed) for set_id in SET_IDS for seed in SEED_DIFFICULTIES}:
        raise ValueError(f"{source.name}: set/seed cross-product drifted")

    original_sha = _sha256(source)
    original_model_snapshot = value.get("model_snapshot_path")
    original_lora_snapshot = value.get("lora_snapshot_path")
    value["model_snapshot_path"] = f"hf://{spec['model_path']}@{spec['model_revision']}"
    value["lora_snapshot_path"] = lora_snapshot_path
    value["preregistration_manifest"] = "data/manifests/paired_v3_lora_robustness_preregistered.json"
    value["remote_transfer"] = {
        "schema_version": 2,
        "archive_sha256": archive_sha256,
        "original_manifest_sha256": original_sha,
        "generation_log_sha256": log_sha256,
        "validation_receipt_sha256": validation_sha256,
        "original_model_snapshot_path": original_model_snapshot,
        "original_lora_snapshot_path": original_lora_snapshot,
        "path_rebase": {
            f"{REMOTE_WORKSPACE}/data/paired_v3/generated/{stage}": f"data/paired_v3/generated/{stage}",
            REMOTE_SOURCE: "data/paired_v3/source",
        },
    }
    destination.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"original_sha256": original_sha, "rewritten_sha256": _sha256(destination)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--archive-sha256", required=True)
    parser.add_argument(
        "--hf-home", type=Path, default=Path.home() / ".cache/huggingface"
    )
    parser.add_argument(
        "--receipt", type=Path, default=ROOT / "artifacts/lora_generation_import_receipt.json"
    )
    args = parser.parse_args()
    archive_path = args.archive.resolve(strict=True)
    archive_sha = _sha256(archive_path)
    if archive_sha != args.archive_sha256.casefold():
        raise SystemExit("remote LoRA archive SHA-256 mismatch")
    snapshots = _local_snapshots(args.hf_home)

    targets = {stage: ROOT / "data/paired_v3/generated" / stage for stage in STAGES}
    manifests = {stage: ROOT / "data/manifests" / f"{stage}.json" for stage in STAGES}
    snapshot_targets = {
        stage: ROOT / "artifacts/lora-robustness/snapshots" / stage for stage in STAGES
    }
    evidence = {
        stage: ROOT / "artifacts/lora-robustness/imported" / stage for stage in STAGES
    }
    run_evidence = ROOT / "artifacts/lora-robustness/imported/_run"
    existing = [
        path
        for path in [
            *targets.values(),
            *manifests.values(),
            *snapshot_targets.values(),
            *evidence.values(),
            run_evidence,
        ]
        if path.exists()
    ]
    if existing:
        raise SystemExit(f"refusing to overwrite an existing LoRA import: {existing}")

    staging_parent = ROOT / "artifacts/importing"
    staging_parent.mkdir(parents=True, exist_ok=True)
    installed: list[Path] = []
    rewritten: dict[str, dict[str, str]] = {}
    with tempfile.TemporaryDirectory(prefix="lora-generation-", dir=staging_parent) as raw:
        staging = Path(raw)
        with tarfile.open(archive_path, "r:gz") as archive:
            members = _safe_members(archive)
            archive.extractall(staging, members=members, filter="data")
        if (staging / "state/worker.exit").read_text(encoding="utf-8").strip() != "0":
            raise ValueError("remote LoRA worker did not exit successfully")
        validation_path, _validation = _validate_remote_receipt(staging)
        validation_sha = _sha256(validation_path)
        staged_manifests: dict[str, Path] = {}
        for stage in STAGES:
            source = staging / "data/manifests" / f"{stage}.json"
            log = staging / "logs" / f"{stage}.log"
            if "(20 ok, 0 errors)" not in log.read_text(encoding="utf-8"):
                raise ValueError(f"{stage}: generation log has no complete summary")
            destination = staging / f"rewritten-{stage}.json"
            rewritten[stage] = _rewrite_manifest(
                source,
                destination,
                stage=stage,
                staged_output=staging / "data/paired_v3/generated" / stage,
                archive_sha256=archive_sha,
                log_sha256=_sha256(log),
                validation_sha256=validation_sha,
                lora_snapshot_path=(
                    f"artifacts/lora-robustness/snapshots/{stage}"
                ),
            )
            rewritten[stage]["generation_log_sha256"] = _sha256(log)
            rewritten[stage]["validation_receipt_sha256"] = validation_sha
            staged_manifests[stage] = destination

        try:
            for stage, target in snapshot_targets.items():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(snapshots[stage], target, symlinks=False)
                weight = target / "adapter_model.safetensors"
                spec = STAGES[stage]
                if (
                    not weight.is_file()
                    or weight.stat().st_size != spec["lora_weight_bytes"]
                    or _sha256(weight) != spec["lora_weight_sha256"]
                ):
                    raise ValueError(f"installed project-local LoRA snapshot drifted: {stage}")
                installed.append(target)
            for stage, target in targets.items():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(staging / "data/paired_v3/generated" / stage), str(target))
                installed.append(target)
            verification_paths: list[Path] = []
            for stage, source in staged_manifests.items():
                value = json.loads(source.read_text(encoding="utf-8"))
                value.pop("remote_transfer", None)
                verification = staging / f"verify-{stage}.json"
                verification.write_text(
                    json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
                verification_paths.append(verification)
            if len(verify_generation_manifests(verification_paths, project_root=ROOT)) != 80:
                raise ValueError("local core verifier did not accept all 80 LoRA rows")
            descriptors = [
                {
                    "role": f"lora_robustness_child_{index}",
                    "token": project_token(ROOT, path),
                    "sha256": _sha256(path),
                    "bytes": path.stat().st_size,
                }
                for index, path in enumerate(verification_paths, 1)
            ]
            validate_lora_robustness_manifest(ROOT, descriptors)

            for stage, target in evidence.items():
                target.parent.mkdir(parents=True, exist_ok=True)
                staged_evidence = staging / f"evidence-{stage}"
                staged_evidence.mkdir()
                shutil.copy2(
                    staging / "data/manifests" / f"{stage}.json",
                    staged_evidence / "original-generation-manifest.json",
                )
                shutil.copy2(staging / "logs" / f"{stage}.log", staged_evidence / "generation.log")
                shutil.copy2(validation_path, staged_evidence / "remote-validation.json")
                shutil.copy2(
                    staging / "state/cache-validation.json",
                    staged_evidence / "cache-validation.json",
                )
                shutil.move(str(staged_evidence), str(target))
                installed.append(target)
            run_evidence.parent.mkdir(parents=True, exist_ok=True)
            staged_run = staging / "evidence-run"
            staged_run.mkdir()
            for name in (
                "cache-validation.json",
                "generation-validation.json",
                "gpu_identity.txt",
                "started_utc.txt",
                "finished_utc.txt",
                "worker.exit",
                "partial-rebase-receipt.json",
            ):
                shutil.copy2(staging / "state" / name, staged_run / name)
            shutil.copytree(
                staging / "state/partial-rebase-evidence",
                staged_run / "partial-rebase-evidence",
            )
            (staged_run / "archive.sha256").write_text(archive_sha + "\n", encoding="ascii")
            shutil.move(str(staged_run), str(run_evidence))
            installed.append(run_evidence)
            for stage, target in manifests.items():
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_suffix(target.suffix + f".importing-{os.getpid()}")
                shutil.copy2(staged_manifests[stage], temporary)
                temporary.replace(target)
                installed.append(target)
        except Exception:
            for path in reversed(installed):
                if path.is_dir():
                    shutil.rmtree(path)
                elif path.exists():
                    path.unlink()
            raise

    receipt = {
        "schema_version": 1,
        "status": "verified",
        "imported_at_utc": datetime.now(timezone.utc).isoformat(),
        "archive": str(archive_path),
        "archive_sha256": archive_sha,
        "generator_commit": GENERATOR_COMMIT,
        "verified_rows": 80,
        "run_evidence_root": str(run_evidence),
        "stages": {
            stage: {
                **rewritten[stage],
                "manifest": str(manifests[stage]),
                "manifest_sha256": _sha256(manifests[stage]),
                "output_root": str(targets[stage]),
                "lora_snapshot_root": str(snapshot_targets[stage]),
                "evidence_root": str(evidence[stage]),
            }
            for stage in STAGES
        },
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.receipt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
