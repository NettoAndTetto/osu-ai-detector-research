from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pytest

from scripts.validate_remote_current_generation import (
    FAILURE_ERROR,
    FAILURE_KEY,
    GENERATOR_COMMIT,
    validate,
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fixture(tmp_path: Path) -> argparse.Namespace:
    stage = "v32-current-2026-05-18"
    source_root = tmp_path / "source"
    output_root = tmp_path / "generated" / stage
    set_ids = [FAILURE_KEY[0], *range(1, 40)]
    reference_records = []
    records = []
    for set_id in set_ids:
        folder = source_root / str(set_id)
        folder.mkdir(parents=True)
        reference_bytes = f"reference-{set_id}".encode()
        audio_bytes = f"audio-{set_id}".encode()
        reference = folder / "reference.osu"
        audio = folder / "audio.ogg"
        reference.write_bytes(reference_bytes)
        audio.write_bytes(audio_bytes)
        identity = {
            "reference": str(reference.resolve()),
            "reference_sha256": _sha(reference_bytes),
            "audio": str(audio.resolve()),
            "audio_sha256": _sha(audio_bytes),
        }
        for seed, difficulty in ((101, 2.8), (202, 4.2), (303, 5.6)):
            reference_records.append({"set_id": set_id, "seed": seed, **identity})
            common = {
                "config": "v32",
                "source_revision": "current",
                "model_path": "OliBomby/Mapperatorinator-v32",
                "model_revision": "74f22583400d259bf424819e11027c17933efe54",
                "lora_adapter_name": None,
                "lora_path": None,
                "lora_revision": None,
                "lora_weight_sha256": None,
            }
            if (set_id, seed) == FAILURE_KEY:
                records.append(
                    {
                        "status": "error",
                        **common,
                        "set_id": set_id,
                        "seed": seed,
                        "error": FAILURE_ERROR,
                    }
                )
                continue
            output = output_root / str(set_id) / f"seed{seed}" / "beatmap.osu"
            output.parent.mkdir(parents=True, exist_ok=True)
            output_bytes = f"output-{set_id}-{seed}".encode()
            output.write_bytes(output_bytes)
            record = {
                "status": "generated",
                **common,
                "set_id": set_id,
                "seed": seed,
                "difficulty": difficulty,
                "hitsounded": seed == 202,
                **identity,
                "range_ms": [0, 45_000],
                "output": str(output.resolve()),
                "output_sha256": _sha(output_bytes),
                "objects": 1,
                "elapsed_seconds": 1.0,
            }
            output.with_name("sample.json").write_text(json.dumps(record), encoding="utf-8")
            records.append(record)
    reference_manifest = tmp_path / "reference.json"
    reference_manifest.write_text(json.dumps({"records": reference_records}), encoding="utf-8")
    manifest = tmp_path / "generation.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "generator_repository": "https://github.com/OliBomby/Mapperatorinator",
                "generator_commit": GENERATOR_COMMIT,
                "source_revision": "current",
                "config": "v32",
                "corpus_variant": "v32",
                "model_path": "OliBomby/Mapperatorinator-v32",
                "model_revision": "74f22583400d259bf424819e11027c17933efe54",
                "lora_adapter_name": None,
                "lora_path": None,
                "lora_revision": None,
                "lora_weight_sha256": None,
                "preregistration_manifest": None,
                "preregistration_manifest_sha256": None,
                "split": "train",
                "duration_ms": 45_000,
                "precision": "bf16",
                "seeds": [101, 202, 303],
                "difficulties": [2.8, 4.2, 5.6],
                "seed_difficulties": [
                    {"seed": 101, "difficulty": 2.8},
                    {"seed": 202, "difficulty": 4.2},
                    {"seed": 303, "difficulty": 5.6},
                ],
                "records": records,
            }
        ),
        encoding="utf-8",
    )
    log = tmp_path / "generation.log"
    log.write_text(
        f"[112/120] {FAILURE_KEY[0]} seed={FAILURE_KEY[1]}: {FAILURE_ERROR}\n"
        f"Manifest: {manifest} (119 ok, 1 errors)\n",
        encoding="utf-8",
    )
    return argparse.Namespace(
        stage=stage,
        manifest=manifest,
        output_root=output_root,
        source_root=source_root,
        reference_manifest=reference_manifest,
        log=log,
        receipt=tmp_path / "receipt.json",
    )


def test_closed_remote_attrition_validator_authenticates_exact_corpus(tmp_path: Path) -> None:
    receipt = validate(_fixture(tmp_path))
    assert receipt["counts"] == {"planned": 120, "usable": 119, "errors": 1}
    assert receipt["failure"]["error"] == FAILURE_ERROR


def test_closed_remote_attrition_validator_rejects_a_second_error(tmp_path: Path) -> None:
    args = _fixture(tmp_path)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    manifest["records"][1]["status"] = "error"
    manifest["records"][1]["error"] = "RuntimeError: extra"
    args.manifest.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="unregistered status"):
        validate(args)


def test_current_mini_validator_accepts_the_observed_complete_run(tmp_path: Path) -> None:
    args = _fixture(tmp_path)
    args.stage = "v32-mini-current-2026-05-18"
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    manifest["config"] = "v32-mini"
    manifest["corpus_variant"] = "v32-mini"
    manifest["model_path"] = "OliBomby/Mapperatorinator-v32-mini"
    manifest["model_revision"] = "7807f0dc70cab671be012e1f5ddf945b0b8b7278"
    for index, record in enumerate(manifest["records"]):
        record["config"] = "v32-mini"
        record["model_path"] = "OliBomby/Mapperatorinator-v32-mini"
        record["model_revision"] = "7807f0dc70cab671be012e1f5ddf945b0b8b7278"
        if (record["set_id"], record["seed"]) != FAILURE_KEY:
            Path(record["output"]).with_name("sample.json").write_text(
                json.dumps(record), encoding="utf-8"
            )
            continue
        source_folder = args.source_root / str(FAILURE_KEY[0])
        reference = source_folder / "reference.osu"
        audio = source_folder / "audio.ogg"
        output = (
            args.output_root
            / str(FAILURE_KEY[0])
            / f"seed{FAILURE_KEY[1]}"
            / "beatmap.osu"
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output_bytes = b"mini-complete-output"
        output.write_bytes(output_bytes)
        replacement = {
            "status": "generated",
            "config": "v32-mini",
            "source_revision": "current",
            "model_path": "OliBomby/Mapperatorinator-v32-mini",
            "model_revision": "7807f0dc70cab671be012e1f5ddf945b0b8b7278",
            "lora_adapter_name": None,
            "lora_path": None,
            "lora_revision": None,
            "lora_weight_sha256": None,
            "set_id": FAILURE_KEY[0],
            "seed": FAILURE_KEY[1],
            "difficulty": 2.8,
            "hitsounded": False,
            "reference": str(reference.resolve()),
            "reference_sha256": _sha(reference.read_bytes()),
            "audio": str(audio.resolve()),
            "audio_sha256": _sha(audio.read_bytes()),
            "range_ms": [0, 45_000],
            "output": str(output.resolve()),
            "output_sha256": _sha(output_bytes),
            "objects": 1,
            "elapsed_seconds": 1.0,
        }
        output.with_name("sample.json").write_text(
            json.dumps(replacement), encoding="utf-8"
        )
        manifest["records"][index] = replacement
    args.manifest.write_text(json.dumps(manifest), encoding="utf-8")
    args.log.write_text(
        f"Manifest: {args.manifest} (120 ok, 0 errors)\n", encoding="utf-8"
    )

    receipt = validate(args)
    assert receipt["status"] == "verified_complete"
    assert receipt["counts"] == {"planned": 120, "usable": 120, "errors": 0}
    assert receipt["failure"] is None
