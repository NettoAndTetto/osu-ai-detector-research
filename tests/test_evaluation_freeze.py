from __future__ import annotations

import copy
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from osu_ai_detector import evaluation_freeze as freeze
from osu_ai_detector.whitebox import SCHEMA_VERSION as WHITEBOX_RESULT_SCHEMA
from osu_ai_detector.whitebox_model import CHECKPOINT_IDENTITY_SCHEMA_VERSION
from osu_ai_detector.whitebox_protocol import (
    canonical_search_protocol,
    search_protocol_sha256,
)
from scripts import build_final_test_audio_corpus as final_builder
from scripts import calibrate_whitebox_detector as whitebox_calibrator
from scripts import train_whitebox_detector as whitebox_trainer


def test_freeze_hashes_whitebox_protocol_implementation():
    assert "whitebox_protocol" in freeze.CRITICAL_SOURCE_ROLES


def test_checkpoint_names_allow_mapperatorinator_hyphenated_config(tmp_path: Path):
    revision = "1" * 40
    snapshot = tmp_path / revision
    _write(snapshot / "config.json", b"{}\n")
    _write(snapshot / "model.safetensors", b"weights\n")
    _write(snapshot / "tokenizer.json", b"{}\n")

    descriptor = freeze.describe_checkpoint(
        "v32-mini",
        "OliBomby/Mapperatorinator-v32-mini",
        revision,
        snapshot,
    )

    assert descriptor["name"] == "v32-mini"


@pytest.mark.parametrize("name", ["V32-mini", "v32.mini", "v32/min", "-v32"])
def test_checkpoint_names_reject_non_config_stems(tmp_path: Path, name: str):
    revision = "1" * 40
    snapshot = tmp_path / revision
    _write(snapshot / "config.json", b"{}\n")
    _write(snapshot / "model.safetensors", b"weights\n")
    _write(snapshot / "tokenizer.json", b"{}\n")

    with pytest.raises(freeze.FreezeError, match="checkpoint name"):
        freeze.describe_checkpoint(
            name,
            "OliBomby/Mapperatorinator-v32-mini",
            revision,
            snapshot,
        )


def _write(path: Path, payload: bytes = b"test\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def _search_protocol(content_model_id: str, content_model_sha256: str) -> dict:
    return canonical_search_protocol(
        {
            "schema_version": "osu-ai-detector.whitebox-search-protocol/v1",
            "candidate_interval_selection": {
                "schema_version": 2,
                "method": (
                    "first + last + densest + non-redundant top content windows"
                ),
                "label_free": True,
                "parameters": {
                    "content_windows": 3,
                    "edge_duration_ms": 30_000,
                    "dense_duration_ms": 45_000,
                    "join_gap_ms": 4_000,
                },
                "selection_policy": {
                    "schema_version": 1,
                    "method": (
                        "nearest_audio_contexts_to_each_merged_interval_centre"
                    ),
                    "windows_per_interval": 1,
                    "overlap_required": True,
                    "deduplicate_overlapping_proposals": True,
                },
                "content_model_id": content_model_id,
                "content_model_sha256": content_model_sha256,
            },
            "execution": {
                "result_schema_version": WHITEBOX_RESULT_SCHEMA,
                "precision": "bf16",
                "attention_implementation": "sdpa",
                "start_ms": None,
                "end_ms": None,
                "max_windows": None,
                "windows_per_interval": 1,
                "forward_batch_size": 1,
                "interval_binding_policy": (
                    "exact_ordered_candidate_intervals_equal_result_settings_intervals"
                ),
            },
        }
    )


def _human_row(index: int, *, split: str = "final_test", status: str = "verified") -> dict:
    payload = f"synthetic-chart-{index}".encode()
    md5 = hashlib.md5(payload).hexdigest()
    sha256 = hashlib.sha256(payload).hexdigest()
    return {
        "set_id": index + 1,
        "beatmap_id": index + 10001,
        "split": split,
        "status": status,
        "md5": md5,
        "expected_md5": md5,
        "sha256": sha256,
        "path": f"synthetic/final/{index + 1}/{index + 10001}.osu",
    }


def _git_vendor(root: Path) -> Path:
    vendor = root / "vendor" / "Mapperatorinator"
    for relative in freeze.VENDOR_REQUIRED_FILES + ("configs/inference/v29.yaml",):
        payload = (
            b"model_path: 'OliBomby/Mapperatorinator-v29.1'\n"
            if relative == "configs/inference/v29.yaml"
            else f"{relative}\n".encode()
        )
        _write(vendor / Path(relative), payload)
    subprocess.run(["git", "init", "-q", str(vendor)], check=True)
    subprocess.run(["git", "-C", str(vendor), "config", "user.email", "test@example.invalid"], check=True)
    subprocess.run(["git", "-C", str(vendor), "config", "user.name", "Test"], check=True)
    subprocess.run(["git", "-C", str(vendor), "add", "."], check=True)
    subprocess.run(["git", "-C", str(vendor), "commit", "-qm", "synthetic vendor"], check=True)
    return vendor


@pytest.fixture(scope="module")
def _base_frozen_workspace(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic-freeze-base").resolve()
    human_manifest = root / "data" / "human.json"
    human_manifest.parent.mkdir(parents=True)
    human_manifest.write_text(
        json.dumps({"records": [_human_row(index) for index in range(3000)]}),
        encoding="utf-8",
    )

    learned = sorted(freeze.LEARNED_CHANNELS)
    human_sha = freeze.sha256_path(human_manifest)
    models: dict[str, Path] = {}
    training: dict[str, Path] = {}
    calibration: dict[str, Path] = {}
    pre_hashes = {
        role: hashlib.sha256(f"synthetic-pre-calibration-{role}".encode()).hexdigest()
        for role in learned
    }
    thresholds = {
        "elevated_np_fpr_1pct_delta_5pct": {
            "supported": True,
            "threshold": 0.9,
            "operator": ">",
            "n": 3000,
        },
        "high_np_fpr_0_1pct_delta_5pct": {
            "supported": True,
            "threshold": 0.99,
            "operator": ">",
            "n": 3000,
        },
    }
    for role in learned:
        oof_report = {"schema_version": 1, "channel": role, "synthetic": True}
        model_calibration = {
            "protocol": "synthetic test calibration",
            "pre_calibration_model_sha256": pre_hashes[role],
            "human_scores": [0.0] * 3000,
            "minimum_conformal_p": 1 / 3001,
            "thresholds": thresholds,
            "human_manifest_sha256": human_sha,
        }
        if role == "whitebox":
            model_calibration.pop("human_manifest_sha256")
            checkpoint_settings = {
                "v29": {
                    "temperature": 0.9,
                    "top_p": 0.9,
                    "schema_version": WHITEBOX_RESULT_SCHEMA,
                    "condition_view": "symmetric_stripped_v1",
                }
            }
            model_calibration.update(
                {
                    "human_audio_manifest_sha256": "e" * 64,
                    "required_checkpoints": ["v29"],
                    "required_checkpoint_settings": checkpoint_settings,
                    "required_checkpoint_settings_sha256": hashlib.sha256(
                        freeze.canonical_json_bytes(checkpoint_settings)
                    ).hexdigest(),
                }
            )
        model_value = {
            "schema_version": 1,
            "model_id": f"synthetic-{role}",
            "training": {"synthetic": True},
            "calibration": model_calibration,
        }
        if role == "whitebox":
            model_value["oof_report"] = oof_report
        model_path = root / "models" / f"{role}.json"
        _write(model_path, json.dumps(model_value).encode())
        models[role] = model_path

        train_value = oof_report if role == "whitebox" else {
            "schema_version": 1,
            "model_sha256": pre_hashes[role],
        }
        training_path = root / "reports" / f"{role}.train.json"
        _write(training_path, json.dumps(train_value).encode())
        training[role] = training_path

        calibration_value = {
            "schema_version": 1,
            "pre_calibration_model_sha256": pre_hashes[role],
            "calibrated_model_sha256": freeze.sha256_path(model_path),
            "maps": 3000,
            "independent_sets": 3000,
            "thresholds": thresholds,
        }
        if role == "whitebox":
            calibration_value.update(
                {
                    "required_checkpoints": ["v29"],
                    "required_checkpoint_settings_sha256": model_calibration[
                        "required_checkpoint_settings_sha256"
                    ],
                }
            )
        calibration_path = root / "reports" / f"{role}.cal.json"
        _write(calibration_path, json.dumps(calibration_value).encode())
        calibration[role] = calibration_path
    registry = {
        "schema_version": 1,
        "registry_id": "synthetic",
        "exact_revisions": [
            {
                "sha256": "1" * 64,
                "md5": "2" * 32,
                "bytes": 123,
                "exact_verified_positive": True,
            }
        ],
    }
    models["revision_registry"] = _write(
        root / "models" / "revision_registry.json", json.dumps(registry).encode()
    )
    heldout = {"paired_v3": _write(root / "data" / "heldout.json")}
    incidents = {"revision_incidents": _write(root / "data" / "incidents.json")}
    hard_negatives = {"hard_negatives": _write(root / "data" / "hard-negatives.json")}
    sources = {
        role: _write(root / "source" / f"{role}.py", f"# {role}\n".encode())
        for role in freeze.CRITICAL_SOURCE_ROLES
    }
    vendor = _git_vendor(root)
    snapshot = root / "cache" / ("1" * 40)
    _write(snapshot / "config.json", b"{}\n")
    _write(snapshot / "tokenizer.json", b'{"synthetic":true}\n')
    _write(snapshot / "model.safetensors", b"synthetic weights\n")
    checkpoint = freeze.describe_checkpoint(
        "v29", "OliBomby/Mapperatorinator-v29.1", "1" * 40, snapshot
    )
    runtime_identity = {
        "schema_version": CHECKPOINT_IDENTITY_SCHEMA_VERSION,
        "status": "ok",
        "checkpoint": "v29",
        "config_name": "v29",
        "configured_model_source": str(snapshot),
        "source_kind": "local_snapshot",
        "repo_id": "OliBomby/Mapperatorinator-v29.1",
        "requested_revision": None,
        "resolved_revision": "1" * 40,
        **checkpoint["runtime_snapshot"],
    }
    runtime_identity["identity_sha256"] = freeze._whitebox_checkpoint_identity_sha256(
        runtime_identity
    )
    identities = {"v29": runtime_identity}
    identities_hash = freeze._whitebox_checkpoint_identities_sha256(identities)
    required_search_protocol = _search_protocol(
        "synthetic-content", freeze.sha256_path(models["content"])
    )
    required_search_protocol_hash = search_protocol_sha256(required_search_protocol)
    whitebox_model = json.loads(models["whitebox"].read_text(encoding="utf-8"))
    whitebox_model["calibration"].update(
        {
            "required_checkpoint_identities": identities,
            "required_checkpoint_identities_sha256": identities_hash,
            "required_search_protocol": required_search_protocol,
            "required_search_protocol_sha256": required_search_protocol_hash,
        }
    )
    models["whitebox"].write_text(json.dumps(whitebox_model), encoding="utf-8")
    whitebox_report = json.loads(calibration["whitebox"].read_text(encoding="utf-8"))
    whitebox_report.update(
        {
            "calibrated_model_sha256": freeze.sha256_path(models["whitebox"]),
            "required_checkpoint_identities": identities,
            "required_checkpoint_identities_sha256": identities_hash,
            "required_search_protocol": required_search_protocol,
            "required_search_protocol_sha256": required_search_protocol_hash,
        }
    )
    calibration["whitebox"].write_text(json.dumps(whitebox_report), encoding="utf-8")
    extraction = {
        "checkpoints": ["v29"],
        "precision": "bf16",
        "device": "cuda",
        "temperature": 0.9,
        "top_p": 0.9,
        "attention_implementation": "sdpa",
        "seed": 1337,
        "result_schema_version": WHITEBOX_RESULT_SCHEMA,
        "condition_view": "symmetric_stripped_v1",
        "windows_per_candidate_interval": 1,
        "forward_batch_size": 1,
        "label_free_interval_selection": True,
        "selection_method": "synthetic_label_free",
        "content_model_id": "synthetic-content",
        "content_model_sha256": freeze.sha256_path(models["content"]),
        "required_search_protocol": required_search_protocol,
        "required_search_protocol_sha256": required_search_protocol_hash,
        "include_token_details": False,
        "max_windows_public": None,
    }
    payload = freeze.build_payload(
        root=root,
        production_models=models,
        training_reports=training,
        calibration_reports=calibration,
        human_manifest=human_manifest,
        generated_heldout_manifests=heldout,
        incident_manifests=incidents,
        hard_negative_manifests=hard_negatives,
        critical_sources=sources,
        vendor_root=vendor,
        checkpoints=[checkpoint],
        whitebox_extraction=extraction,
    )
    freeze_path = root / "artifacts" / "evaluation-freeze.json"
    envelope = freeze.write_freeze_once(freeze_path, payload)
    return {
        "root": root,
        "human": human_manifest,
        "models": models,
        "sources": sources,
        "vendor": vendor,
        "snapshot": snapshot,
        "payload": payload,
        "envelope": envelope,
        "freeze": freeze_path,
    }


@pytest.fixture
def frozen_workspace(_base_frozen_workspace, tmp_path: Path):
    """Cheap isolated clone; the expensive synthetic git/freeze is built once."""

    base = _base_frozen_workspace
    root = tmp_path / "workspace"
    shutil.copytree(base["root"], root)

    def rebased(path: Path) -> Path:
        return root / path.relative_to(base["root"])

    return {
        "root": root,
        "human": rebased(base["human"]),
        "models": {role: rebased(path) for role, path in base["models"].items()},
        "sources": {role: rebased(path) for role, path in base["sources"].items()},
        "vendor": rebased(base["vendor"]),
        "snapshot": rebased(base["snapshot"]),
        "payload": base["payload"],
        "envelope": base["envelope"],
        "freeze": rebased(base["freeze"]),
    }


def _gate(workspace, role: str = "final_audio_builder"):
    return freeze.verify_freeze(
        workspace["freeze"],
        root=workspace["root"],
        consumer_role=role,
        consumer_path=workspace["sources"][role],
        checkpoint_snapshots={"v29": workspace["snapshot"]},
    )


def test_missing_freeze_never_unlocks(frozen_workspace):
    workspace = frozen_workspace
    with pytest.raises(freeze.FreezeError, match="required and missing"):
        freeze.verify_freeze(
            workspace["root"] / "missing.json",
            root=workspace["root"],
            consumer_role="final_audio_builder",
            consumer_path=workspace["sources"]["final_audio_builder"],
            checkpoint_snapshots={"v29": workspace["snapshot"]},
        )


def test_freeze_gate_treats_human_manifest_as_opaque_bytes(frozen_workspace, monkeypatch):
    workspace = frozen_workspace
    original = Path.read_text
    human = workspace["human"].resolve()

    def guarded_read_text(self, *args, **kwargs):
        if self.resolve() == human:
            raise AssertionError("final records were parsed before the gate returned")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", guarded_read_text)
    gate = _gate(workspace)
    assert gate["payload"]["protocol"]["human_manifest_parsed_before_freeze"] is False


def test_any_frozen_artifact_or_consumer_self_modification_relocks(frozen_workspace):
    workspace = frozen_workspace
    original_model = workspace["models"]["content"].read_bytes()
    workspace["models"]["content"].write_text("changed", encoding="utf-8")
    with pytest.raises(freeze.FreezeError, match="frozen file changed"):
        _gate(workspace)

    # A separate copy isolates the self-modification check from the model mutation.
    workspace["models"]["content"].write_bytes(original_model)
    workspace["sources"]["final_audio_builder"].write_text("# changed builder\n", encoding="utf-8")
    with pytest.raises(freeze.FreezeError, match="frozen file changed"):
        _gate(workspace)


def test_checkpoint_snapshot_change_relocks(frozen_workspace):
    workspace = frozen_workspace
    (workspace["snapshot"] / "config.json").write_text('{"changed":true}', encoding="utf-8")
    with pytest.raises(freeze.FreezeError, match="snapshot changed"):
        _gate(workspace)


def test_structurally_present_but_uncalibrated_model_cannot_be_frozen(frozen_workspace):
    workspace = frozen_workspace
    model = json.loads(workspace["models"]["content"].read_text(encoding="utf-8"))
    model.pop("calibration")
    workspace["models"]["content"].write_text(json.dumps(model), encoding="utf-8")
    payload = copy.deepcopy(workspace["payload"])
    descriptors = payload["artifacts"]["production_models"]
    content = next(row for row in descriptors if row["role"] == "content")
    content["bytes"] = workspace["models"]["content"].stat().st_size
    content["sha256"] = freeze.sha256_path(workspace["models"]["content"])
    with pytest.raises(freeze.FreezeError, match="not calibrated"):
        freeze.validate_payload(
            payload,
            root=workspace["root"],
            verify_files=True,
            checkpoint_snapshots={"v29": workspace["snapshot"]},
            require_checkpoint_snapshots=True,
        )


def test_old_freeze_without_required_search_protocol_fails_closed(frozen_workspace):
    workspace = frozen_workspace
    payload = copy.deepcopy(workspace["payload"])
    extraction = payload["protocol"]["whitebox_extraction"]
    extraction.pop("required_search_protocol")
    extraction.pop("required_search_protocol_sha256")
    with pytest.raises(freeze.FreezeError, match="search protocol is invalid"):
        freeze.validate_payload(
            payload,
            root=workspace["root"],
            verify_files=False,
        )


def test_old_freeze_without_bound_content_model_id_fails_closed(frozen_workspace):
    workspace = frozen_workspace
    payload = copy.deepcopy(workspace["payload"])
    payload["protocol"]["whitebox_extraction"].pop("content_model_id")
    with pytest.raises(freeze.FreezeError, match="content-model ID"):
        freeze.validate_payload(
            payload,
            root=workspace["root"],
            verify_files=False,
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("sample_shards_per_checkpoint", 0, "sample_shards_per_checkpoint"),
        ("sample_shards_per_checkpoint", 9, "sample_shards_per_checkpoint"),
        ("max_parallel_whitebox_workers", 0, "max_parallel_whitebox_workers"),
        ("max_parallel_whitebox_workers", 21, "max_parallel_whitebox_workers"),
    ),
)
def test_whitebox_parallel_schedule_is_range_checked(
    frozen_workspace, field, value, message
):
    payload = copy.deepcopy(frozen_workspace["payload"])
    payload["protocol"]["whitebox_extraction"][field] = value
    with pytest.raises(freeze.FreezeError, match=message):
        freeze.validate_payload(
            payload,
            root=frozen_workspace["root"],
            verify_files=False,
        )


def test_frozen_search_protocol_must_bind_exact_content_model_bytes(frozen_workspace):
    workspace = frozen_workspace
    payload = copy.deepcopy(workspace["payload"])
    extraction = payload["protocol"]["whitebox_extraction"]
    protocol = copy.deepcopy(extraction["required_search_protocol"])
    protocol["candidate_interval_selection"]["content_model_sha256"] = "f" * 64
    extraction["content_model_sha256"] = "f" * 64
    extraction["required_search_protocol"] = protocol
    extraction["required_search_protocol_sha256"] = search_protocol_sha256(protocol)
    with pytest.raises(freeze.FreezeError, match="frozen content model"):
        freeze.validate_payload(
            payload,
            root=workspace["root"],
            verify_files=False,
        )


def test_whitebox_model_and_report_search_protocols_must_match(frozen_workspace):
    workspace = frozen_workspace
    payload = copy.deepcopy(workspace["payload"])
    descriptors = payload["artifacts"]["calibration_reports"]
    descriptor = next(row for row in descriptors if row["role"] == "whitebox")
    report_path = freeze.resolve_project_token(workspace["root"], descriptor["token"])
    report = json.loads(report_path.read_text(encoding="utf-8"))
    protocol = copy.deepcopy(report["required_search_protocol"])
    protocol["candidate_interval_selection"]["content_model_id"] = "other-content"
    report["required_search_protocol"] = protocol
    report["required_search_protocol_sha256"] = search_protocol_sha256(protocol)
    report_path.write_text(json.dumps(report), encoding="utf-8")
    descriptor["bytes"] = report_path.stat().st_size
    descriptor["sha256"] = freeze.sha256_path(report_path)
    with pytest.raises(freeze.FreezeError, match="model/report search protocols differ"):
        freeze.validate_payload(
            payload,
            root=workspace["root"],
            verify_files=True,
            checkpoint_snapshots={"v29": workspace["snapshot"]},
            require_checkpoint_snapshots=True,
        )


def test_freeze_rerun_is_idempotent_but_never_overwrites(frozen_workspace):
    workspace = frozen_workspace
    assert (
        freeze.write_freeze_once(workspace["freeze"], workspace["payload"])["payload_sha256"]
        == workspace["envelope"]["payload_sha256"]
    )
    changed = json.loads(json.dumps(workspace["payload"]))
    changed["protocol"]["whitebox_extraction"]["selection_method"] = "changed"
    with pytest.raises(freeze.FreezeError, match="refusing to replace"):
        freeze.write_freeze_once(workspace["freeze"], changed)


def test_semantically_equivalent_freeze_reformatting_still_relocks(frozen_workspace):
    workspace = frozen_workspace
    value = json.loads(workspace["freeze"].read_text(encoding="utf-8"))
    workspace["freeze"].write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(freeze.FreezeError, match="canonical immutable encoding"):
        freeze.load_freeze(workspace["freeze"])


@pytest.mark.parametrize(
    "token",
    [
        "C:/absolute/file.json",
        "project:///absolute",
        "project://../escape",
        "project://dir/../escape",
        "project://C:/stream",
        "project://dir\\file",
        "project://dir//file",
    ],
)
def test_project_path_tokens_fail_closed(tmp_path, token):
    with pytest.raises(freeze.FreezeError):
        freeze.resolve_project_token(tmp_path, token)


def test_final_selector_accepts_only_complete_unique_verified_split(frozen_workspace):
    workspace = frozen_workspace
    _, rows = final_builder.select_final_records(
        workspace["human"], root=workspace["root"]
    )
    assert len(rows) == 3000
    assert len({row["set_id"] for row in rows}) == 3000

    partial = workspace["root"] / "data" / "partial.json"
    partial.write_text(json.dumps({"records": rows[:-1]}), encoding="utf-8")
    with pytest.raises(freeze.FreezeError, match="exactly 3000"):
        final_builder.select_final_records(partial, root=workspace["root"])

    duplicate_rows = [dict(row) for row in rows]
    duplicate_rows[-1]["set_id"] = duplicate_rows[0]["set_id"]
    duplicate = workspace["root"] / "data" / "duplicate.json"
    duplicate.write_text(json.dumps({"records": duplicate_rows}), encoding="utf-8")
    with pytest.raises(freeze.FreezeError, match="duplicate final BeatmapSetID"):
        final_builder.select_final_records(duplicate, root=workspace["root"])

    mixed_rows = [dict(row) for row in rows]
    mixed_rows[0]["status"] = "error"
    mixed = workspace["root"] / "data" / "mixed.json"
    mixed.write_text(json.dumps({"records": mixed_rows}), encoding="utf-8")
    with pytest.raises(freeze.FreezeError, match="non-verified"):
        final_builder.select_final_records(mixed, root=workspace["root"])


def _partial_final_manifest(
    workspace, gate, *, records: list[dict] | None = None, name: str = "manifest.json"
) -> Path:
    builder = freeze.frozen_role(gate["payload"], "critical_sources", "final_audio_builder")
    output = workspace["root"] / "final-output"
    path = workspace["root"] / "final-output" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source_split": "final_test",
        "source_manifest": gate["payload"]["artifacts"]["human_preregistered_manifest"]["token"],
        "source_manifest_sha256": gate["payload"]["artifacts"]["human_preregistered_manifest"]["sha256"],
        "evaluation_freeze_payload_sha256": gate["payload_sha256"],
        "evaluation_freeze_file_sha256": gate["freeze_file_sha256"],
        "final_audio_builder": builder["token"],
        "final_audio_builder_sha256": builder["sha256"],
        "output": freeze.project_token(workspace["root"], output),
        "selected_records": 3000,
        "expected_unique_set_ids": 3000,
        "complete": True,
        "training_or_calibration_use_forbidden": True,
        "status_counts": {"verified": 3000},
        "final_file_audit": {
            "all_chart_hashes_match_preregistration": True,
            "all_audio_hashes_match_manifest": True,
        },
        "records": records or [],
    }
    path.write_text(json.dumps(manifest), encoding="utf-8")
    freeze.write_final_audio_manifest_seal_once(path, root=workspace["root"], gate=gate)
    return path


def test_final_audio_manifest_rejects_partial_and_split_mixing_before_file_use(frozen_workspace):
    workspace = frozen_workspace
    gate = _gate(workspace)
    partial = _partial_final_manifest(workspace, gate)
    with pytest.raises(freeze.FreezeError, match="exactly 3000 rows"):
        freeze.validate_final_audio_manifest(partial, root=workspace["root"], gate=gate)

    bogus = [
        {
            "set_id": index + 1,
            "beatmap_id": index + 10001,
            "sample_id": f"human-final_test:{index + 1}:{index + 10001}",
            "split": "development" if index == 0 else "final_test",
            "status": "verified",
            "chart": {},
            "audio": {},
        }
        for index in range(3000)
    ]
    mixed = _partial_final_manifest(workspace, gate, records=bogus, name="mixed.json")
    with pytest.raises(freeze.FreezeError, match="mixes split/status"):
        freeze.validate_final_audio_manifest(mixed, root=workspace["root"], gate=gate)


def test_completed_audio_manifest_cannot_change_after_sealing(frozen_workspace):
    workspace = frozen_workspace
    gate = _gate(workspace)
    manifest = _partial_final_manifest(workspace, gate, name="sealed.json")
    manifest.write_bytes(manifest.read_bytes() + b" \n")
    with pytest.raises(freeze.FreezeError, match="changed after sealing"):
        freeze.verify_final_audio_manifest_seal(
            manifest, root=workspace["root"], gate=gate
        )


def test_final_authorization_rejects_option_or_manifest_hash_change(frozen_workspace):
    workspace = frozen_workspace
    gate = _gate(workspace, "whitebox_extractor")
    partial = _partial_final_manifest(workspace, gate)
    with pytest.raises(freeze.FreezeError, match="option changed: precision"):
        freeze.authorize_final_extraction(
            freeze_path=workspace["freeze"],
            root=workspace["root"],
            extractor_path=workspace["sources"]["whitebox_extractor"],
            audio_manifest_path=partial,
            checkpoint="v29",
            checkpoint_snapshots={"v29": workspace["snapshot"]},
            vendor_root=workspace["vendor"],
            content_model=workspace["models"]["content"],
            precision="fp32",
            device="cuda",
            temperature=0.9,
            top_p=0.9,
            attention_implementation="sdpa",
            seed=1337,
            result_schema_version=WHITEBOX_RESULT_SCHEMA,
            condition_view="symmetric_stripped_v1",
            windows_per_candidate_interval=1,
            forward_batch_size=1,
            include_token_details=False,
            max_windows_public=None,
        )


def test_final_authorization_rejects_forward_batch_size_change(frozen_workspace):
    workspace = frozen_workspace
    gate = _gate(workspace, "whitebox_extractor")
    partial = _partial_final_manifest(workspace, gate)
    with pytest.raises(freeze.FreezeError, match="option changed: forward_batch_size"):
        freeze.authorize_final_extraction(
            freeze_path=workspace["freeze"],
            root=workspace["root"],
            extractor_path=workspace["sources"]["whitebox_extractor"],
            audio_manifest_path=partial,
            checkpoint="v29",
            checkpoint_snapshots={"v29": workspace["snapshot"]},
            vendor_root=workspace["vendor"],
            content_model=workspace["models"]["content"],
            precision="bf16",
            device="cuda",
            temperature=0.9,
            top_p=0.9,
            attention_implementation="sdpa",
            seed=1337,
            result_schema_version=WHITEBOX_RESULT_SCHEMA,
            condition_view="symmetric_stripped_v1",
            windows_per_candidate_interval=1,
            forward_batch_size=2,
            include_token_details=False,
            max_windows_public=None,
        )


def test_trainer_explicitly_refuses_evaluation_only_rows(tmp_path):
    corpus = tmp_path / "final.jsonl"
    corpus.write_text(
        json.dumps(
            {
                "sample": {
                    "sample_id": "human-final_test:1:2",
                    "label": "human_final_test",
                    "source_split": "final_test",
                    "evaluation_only": True,
                },
                "result": {"status": "ok"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="may never enter white-box training"):
        whitebox_trainer.load_corpus([corpus])


def test_calibrator_explicitly_refuses_evaluation_only_rows():
    with pytest.raises(ValueError, match="may never enter white-box calibration"):
        whitebox_calibrator._reject_evaluation_only_sample(
            {
                "sample_id": "human-final_test:1:2",
                "label": "human_final_test",
                "source_split": "final_test",
                "evaluation_only": True,
            }
        )


def test_lora_base_models_require_frozen_v30_and_v32_full_checkpoints():
    identity = {
        "base_models": {
            "v30": {"repository": "repo/v30", "revision": "3" * 40},
            "v32": {"repository": "repo/v32", "revision": "5" * 40},
        }
    }
    checkpoints = {
        "v30": {"model_id": "repo/v30", "revision": "3" * 40},
        "v32": {"model_id": "repo/v32", "revision": "5" * 40},
        "v32-mini": {"model_id": "repo/v32-mini", "revision": "7" * 40},
    }
    freeze._validate_lora_checkpoint_bindings(identity, checkpoints)
    with pytest.raises(freeze.FreezeError, match="V32 full checkpoint"):
        freeze._validate_lora_checkpoint_bindings(
            identity,
            {name: row for name, row in checkpoints.items() if name != "v32"},
        )
