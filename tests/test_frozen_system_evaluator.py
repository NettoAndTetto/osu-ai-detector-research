from __future__ import annotations

import hashlib
import gzip
import json
from pathlib import Path

import pytest

from osu_ai_detector.evaluation_freeze import FreezeError, project_token
from osu_ai_detector.whitebox import CHECKPOINT_IDENTITY_SCHEMA_VERSION
from osu_ai_detector.whitebox_model import checkpoint_identity_sha256
from osu_ai_detector.whitebox_protocol import (
    canonical_search_protocol,
    derive_search_protocol,
    search_protocol_sha256,
)
from scripts import evaluate_frozen_system as evaluator
from scripts import migrate_external_deep_checkpoint as checkpoint_migration
from scripts import migrate_whitebox_resume_checkpoints as whitebox_migration


def test_whitebox_sample_shards_are_contiguous_balanced_and_complete():
    samples = [{"sample_id": f"s-{index}"} for index in range(10)]
    shards = evaluator._contiguous_whitebox_shards(samples, 3)
    assert [offset for offset, _ in shards] == [0, 4, 7]
    assert [len(rows) for _, rows in shards] == [4, 3, 3]
    assert [row for _, rows in shards for row in rows] == samples


def test_raw_whitebox_migration_allows_only_discriminator_source_change():
    base = {
        "artifacts": {
            "critical_sources": [
                {"role": "whitebox_discriminator", "sha256": "a" * 64},
                {"role": "whitebox_engine", "sha256": "b" * 64},
            ]
        },
        "protocol": {"sample_shards_per_checkpoint": 8},
    }
    changed = json.loads(json.dumps(base))
    changed["artifacts"]["critical_sources"][0]["sha256"] = "c" * 64
    roles = frozenset({"whitebox_discriminator"})

    assert whitebox_migration.normalized_contract(
        base, roles
    ) == whitebox_migration.normalized_contract(changed, roles)
    with pytest.raises(FreezeError, match="unsupported source-only migration role"):
        whitebox_migration.normalized_contract(
            base, frozenset({"deep_fusion_engine"})
        )


def test_raw_whitebox_migration_allows_new_nonscoring_package_manifest_role():
    old = {
        "artifacts": {
            "critical_sources": [
                {"role": "final_evaluator", "sha256": "a" * 64},
            ]
        }
    }
    new = json.loads(json.dumps(old))
    new["artifacts"]["critical_sources"].append(
        {"role": "final_package_manifest_builder", "sha256": "b" * 64}
    )
    ignored = frozenset({"final_evaluator", "final_package_manifest_builder"})
    assert whitebox_migration.normalized_contract(
        old, ignored
    ) == whitebox_migration.normalized_contract(new, ignored)


def test_whitebox_shard_transport_merge_restores_original_order(tmp_path):
    completed = []
    offset = 0
    expected_ids = []
    for shard_index, count in enumerate((3, 2, 2)):
        path = tmp_path / f"v31-{shard_index}.jsonl.gz"
        rows = []
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            for local_index in range(count):
                sample_id = f"sample-{offset + local_index}"
                expected_ids.append(sample_id)
                row = {
                    "checkpoint": "v31",
                    "sample_id": sample_id,
                    "result": {"status": "ok"},
                }
                rows.append(row)
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        completed.append(
            {
                "checkpoint": "v31",
                "shard_index": shard_index,
                "shard_count": 3,
                "sample_offset": offset,
                "records": count,
                "output": str(path),
                "sha256": evaluator.sha256_path(path),
            }
        )
        offset += count
    output = tmp_path / "v31.jsonl.gz"
    merged = evaluator._merge_whitebox_shard_transports(
        checkpoint="v31",
        expected_records=7,
        completed=list(reversed(completed)),
        output=output,
    )
    assert merged["records"] == 7
    assert merged["shards"] == 3
    with gzip.open(output, "rt", encoding="utf-8") as handle:
        observed = [json.loads(line)["sample_id"] for line in handle]
    assert observed == expected_ids


def test_completed_whitebox_shard_is_durably_reused_and_identity_checked(tmp_path):
    samples = [{"sample_id": "one"}, {"sample_id": "two"}]
    output = tmp_path / "v31.shard.jsonl.gz"
    with gzip.open(output, "wt", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(
                json.dumps(
                    {
                        "checkpoint": "v31",
                        "sample_id": sample["sample_id"],
                        "result": {"status": "ok"},
                    },
                    sort_keys=True,
                )
                + "\n"
            )
    payload = {
        "checkpoint": "v31",
        "shard_index": 0,
        "shard_count": 1,
        "sample_offset": 0,
        "samples": samples,
        "output": str(output),
    }

    cached = evaluator._load_cached_whitebox_shard(payload)

    assert cached is not None
    assert cached["records"] == 2
    assert cached["sha256"] == evaluator.sha256_path(output)
    payload["samples"] = [{"sample_id": "changed"}, {"sample_id": "two"}]
    with pytest.raises(
        FreezeError, match="seal sample_sequence_sha256 mismatch|identity mismatch"
    ):
        evaluator._load_cached_whitebox_shard(payload)


def test_whitebox_intra_shard_progress_resumes_per_sample_and_trims_torn_tail(tmp_path):
    samples = [{"sample_id": "one"}, {"sample_id": "two"}, {"sample_id": "three"}]
    progress = tmp_path / "progress.jsonl"
    with progress.open("wb") as handle:
        for sample in samples[:2]:
            handle.write(
                evaluator.canonical_json_bytes(
                    {
                        "checkpoint": "v31",
                        "sample_id": sample["sample_id"],
                        "result": {"status": "ok"},
                    }
                )
                + b"\n"
            )
        handle.write(b'{"checkpoint":"v31","sample_id":"three"')

    resumed = evaluator._validated_whitebox_progress(
        progress, checkpoint="v31", samples=samples
    )

    assert resumed == 2
    assert progress.read_bytes().endswith(b"\n")
    wrong = list(samples)
    wrong[0] = {"sample_id": "changed"}
    with pytest.raises(FreezeError, match="identity mismatch"):
        evaluator._validated_whitebox_progress(
            progress, checkpoint="v31", samples=wrong
        )


def _outcome(channel: str, *, high: bool = False, elevated: bool = False, abstain: bool = False):
    return {
        "channel": channel,
        "status": "abstain" if abstain else "ok",
        "decision_usable": not abstain,
        "score": None if abstain else (0.99 if high else 0.9 if elevated else 0.1),
        "human_null_p_value": None if abstain else 1 / 3001,
        "high": high and not abstain,
        "elevated": (elevated or high) and not abstain,
        "abstain": abstain,
        "abstention_reasons": ["synthetic unavailable"] if abstain else [],
        "threshold_flags": {},
    }


def _row(
    sample_id: str,
    cohort: str,
    set_id: int,
    *,
    beatmap_id: int | None = None,
    creator: str = "creator",
    variant: str | None = None,
    high: bool = False,
    deep_high: bool = False,
    registry_exact: bool = False,
):
    channels = {
        channel: _outcome(channel, high=(high if channel != "deep_fusion" else deep_high))
        for channel in evaluator.CHANNELS
    }
    channels["map_only_blind_learned"] = _outcome(
        "map_only_blind_learned", high=False
    )
    digest = hashlib.sha256(sample_id.encode()).hexdigest()
    return {
        "sample": {
            "sample_id": sample_id,
            "cohort": cohort,
            "set_id": set_id,
            "beatmap_id": beatmap_id,
            "chart_sha256": digest,
            "generator_version": "v30",
            "source_revision": "commit-a",
            "difficulty": "4.2",
            "seed": 101,
            "variant": variant,
            "label": "synthetic",
            "revision_verdict": None,
        },
        "creator": creator,
        "channels": channels,
        "raw": {
            "map_only_report": {
                "analysis_channels": {
                    "cheap_fusion_v1": {
                        "status": "ok",
                        "available": True,
                        "decision_usable": True,
                        "calibrated": True,
                        "score": 0.1,
                        "abstention_reasons": [],
                    },
                    "public_revision_registry": {
                        "status": (
                            "exact_verified_public_positive" if registry_exact else "not_matched"
                        ),
                        "known_exact_positive": registry_exact,
                        "exact_match": registry_exact,
                    }
                }
            },
            "whitebox_result": {},
            "whitebox_discriminator": {},
            "deep_fusion": {},
        },
        "audit": {"map_only_and_deep_combined_with_or": False},
    }


def _spec(name: str, cohort: str, set_id: int, *, variant: str | None = None):
    return evaluator.SampleSpec(
        sample_id=name,
        cohort=cohort,
        set_id=set_id,
        beatmap_id=set_id + 1000,
        chart_path=Path(f"{name}.osu"),
        chart_sha256=hashlib.sha256(name.encode()).hexdigest(),
        variant=variant,
        label="synthetic",
    )


class _IdentityReport:
    def __init__(self, identity):
        self.identity = identity

    def to_dict(self, *, include_features):
        assert include_features is True
        return {
            "map_identity": self.identity,
            "analysis_channels": {},
            "verdict": "inconclusive",
            "evidence_score": 0.0,
        }


class _IdentityDetector:
    def __init__(self, identity):
        self.identity = identity

    def analyze(self, _path):
        return _IdentityReport(self.identity)


def _identity_spec(tmp_path, *, cohort="human_final_test"):
    chart = tmp_path / "legacy.osu"
    chart.write_text("osu file format v5\n", encoding="utf-8")
    digest = evaluator.sha256_path(chart)
    return evaluator.SampleSpec(
        sample_id="human-final_test:55:77",
        cohort=cohort,
        set_id=55,
        beatmap_id=77,
        chart_path=chart,
        chart_sha256=digest,
        label="human_final_test" if cohort == "human_final_test" else "synthetic",
    )


def test_final_map_only_allows_legacy_identity_fields_when_exact_hash_is_frozen(tmp_path):
    spec = _identity_spec(tmp_path)
    detector = _IdentityDetector(
        {"sha256": spec.chart_sha256, "beatmap_id": None, "beatmapset_id": None}
    )

    row = evaluator.score_map_only([spec], detector=detector)[0]

    audit = row["audit"]["identity_reconciliation"]
    assert audit["beatmap_id_status"] == "legacy_field_absent"
    assert audit["set_id_status"] == "legacy_field_absent"


def test_final_map_only_audits_catalogue_alias_but_external_stays_strict(tmp_path):
    spec = _identity_spec(tmp_path)
    detector = _IdentityDetector(
        {"sha256": spec.chart_sha256, "beatmap_id": 88, "beatmapset_id": 55}
    )

    row = evaluator.score_map_only([spec], detector=detector)[0]
    assert (
        row["audit"]["identity_reconciliation"]["beatmap_id_status"]
        == "frozen_catalogue_alias"
    )

    external = dataclass_replace(spec, cohort="verified_human_hard_negative")
    with pytest.raises(FreezeError, match="BeatmapID differs"):
        evaluator.score_map_only([external], detector=detector)


def test_external_checkpoint_migration_contract_allows_only_evaluator_source_change():
    base = {
        "kind": "one_shot_blind_human_evaluation",
        "protocol": {"expected_maps": 3000},
        "whitebox": {"checkpoints": ["v31"]},
        "artifacts": {
            "critical_sources": [
                {"role": "final_evaluator", "token": "project://scripts/e.py", "sha256": "a"},
                {"role": "detector_engine", "token": "project://src/d.py", "sha256": "b"},
            ],
            "production_models": [{"role": "whitebox", "sha256": "c"}],
        },
    }
    patched = json.loads(json.dumps(base))
    patched["artifacts"]["critical_sources"][0]["sha256"] = "fixed"
    assert checkpoint_migration.external_contract(base) == checkpoint_migration.external_contract(
        patched
    )

    changed_model = json.loads(json.dumps(patched))
    changed_model["artifacts"]["production_models"][0]["sha256"] = "changed"
    assert checkpoint_migration.external_contract(base) != checkpoint_migration.external_contract(
        changed_model
    )

    parser_fixed = json.loads(json.dumps(base))
    parser_fixed["artifacts"]["critical_sources"].append(
        {"role": "parser_engine", "token": "project://src/p.py", "sha256": "old"}
    )
    parser_new = json.loads(json.dumps(parser_fixed))
    parser_new["artifacts"]["critical_sources"][-1]["sha256"] = "new"
    assert checkpoint_migration.external_contract(parser_fixed) != checkpoint_migration.external_contract(
        parser_new
    )
    roles = frozenset({"final_evaluator", "parser_engine"})
    assert checkpoint_migration.external_contract(
        parser_fixed, ignored_source_roles=roles
    ) == checkpoint_migration.external_contract(parser_new, ignored_source_roles=roles)


def test_public_revision_semantics_allows_exact_non_positive_context_revision():
    row = _row("context", "public_set_candidate", 2373111, beatmap_id=5124110)
    registry = row["raw"]["map_only_report"]["analysis_channels"][
        "public_revision_registry"
    ]
    registry.update(
        {
            "status": "exact_context_revision",
            "known_exact_positive": False,
            "exact_match": {
                "sha256": row["sample"]["chart_sha256"],
                "exact_verified_positive": False,
                "label": "set_level_candidate",
            },
        }
    )

    audit = evaluator.verify_public_revision_semantics([row])

    assert audit["exact_registry_hits"] == 0
    assert audit["all_non_exact_identity_or_replacement_audits"] == [
        {
            "sample_id": "context",
            "cohort": "public_set_candidate",
            "set_id": 2373111,
            "beatmap_id": 5124110,
            "sha256": row["sample"]["chart_sha256"],
            "registry_status": "exact_context_revision",
            "known_exact_positive": False,
            "positive_inheritance": "explicitly_forbidden_and_not_observed",
        }
    ]


def test_public_revision_semantics_rejects_positive_exact_match_in_non_positive_cohort():
    row = _row("mislabelled", "public_set_candidate", 10, beatmap_id=20)
    registry = row["raw"]["map_only_report"]["analysis_channels"][
        "public_revision_registry"
    ]
    registry.update(
        {
            "status": "exact_context_revision",
            "known_exact_positive": False,
            "exact_match": {"exact_verified_positive": True},
        }
    )

    with pytest.raises(evaluator.FreezeError, match="inherited an exact-positive label"):
        evaluator.verify_public_revision_semantics([row])


def test_unsealed_phase_rows_are_validated_then_recovered_atomically(tmp_path):
    root = tmp_path.resolve()
    output = root / "out"
    spec = _spec("recover", "generated_holdout", 1)
    row = _row("recover", "generated_holdout", 1, beatmap_id=1001)
    row["sample"]["chart_sha256"] = spec.chart_sha256
    gate = {"payload_sha256": "a" * 64, "freeze_file_sha256": "b" * 64}
    rows_path, seal_path = evaluator._phase_checkpoint_paths(
        output, gate["payload_sha256"], "external", "map_only"
    )
    evaluator._write_gzip_jsonl_once(rows_path, [row], "interrupted phase rows")
    assert not seal_path.exists()

    recovered = evaluator._load_phase_checkpoint(
        root=root,
        output=output,
        gate=gate,
        phase="external",
        stage="map_only",
        specs=[spec],
    )

    assert recovered == [row]
    assert seal_path.is_file()


def test_map_only_chunks_resume_without_recomputing_completed_chunks(tmp_path):
    root = tmp_path.resolve()
    output = root / "out"
    specs = [_spec(f"sample-{index}", "generated_holdout", index) for index in range(205)]
    gate = {"payload_sha256": "a" * 64, "freeze_file_sha256": "b" * 64}
    calls: list[str] = []
    fail_once = {"enabled": True}

    def score(chunk, *, detector):
        calls.append(chunk[0].sample_id)
        if chunk[0].sample_id == "sample-200" and fail_once["enabled"]:
            fail_once["enabled"] = False
            raise RuntimeError("synthetic map-only interruption")
        result = []
        for spec in chunk:
            row = _row(spec.sample_id, spec.cohort, spec.set_id, beatmap_id=spec.beatmap_id)
            row["sample"]["chart_sha256"] = spec.chart_sha256
            result.append(row)
        return result

    with pytest.raises(RuntimeError, match="map-only interruption"):
        evaluator._score_map_with_checkpoints(
            root=root,
            output=output,
            gate=gate,
            phase="external",
            specs=specs,
            detector=object(),
            score_map=score,
        )

    rows = evaluator._score_map_with_checkpoints(
        root=root,
        output=output,
        gate=gate,
        phase="external",
        specs=specs,
        detector=object(),
        score_map=score,
    )

    assert len(rows) == 205
    assert calls == ["sample-0", "sample-100", "sample-200", "sample-200"]


def test_clopper_pearson_reports_nonzero_zero_event_upper_bound_without_scipy():
    interval = evaluator.clopper_pearson(0, 3000)
    assert interval["rate"] == 0
    assert interval["two_sided"]["lower"] == 0
    assert interval["two_sided"]["upper"] > 0
    assert interval["one_sided_upper"] == pytest.approx(1 - 0.05 ** (1 / 3000), rel=1e-9)


def test_synthetic_success_summary_keeps_map_and_deep_separate_and_reports_all_slices():
    external = [
        _row("generated-a", "generated_holdout", 10, high=True),
        _row("generated-b", "generated_holdout", 10, deep_high=True),
        _row("public-exact", "public_exact_positive", 20, beatmap_id=2020, registry_exact=True),
        _row("candidate-a", "public_set_candidate", 21, beatmap_id=2021),
        _row("candidate-b", "public_set_candidate", 21, beatmap_id=2022),
        _row("replacement", "replacement_revision", 20, beatmap_id=2020),
        _row("hard", "verified_human_hard_negative", 30, beatmap_id=3030),
    ]
    for index, variant in enumerate(sorted(evaluator.REQUIRED_STRESS_VARIANTS), 100):
        external.append(_row(f"stress-{variant}", "stress_variant", index, variant=variant))
    final = [
        _row("final-a", "human_final_test", 1, beatmap_id=1001, creator="same", high=True),
        _row("final-b", "human_final_test", 2, beatmap_id=1002, creator="same"),
        _row("final-c", "human_final_test", 3, beatmap_id=1003, creator="other"),
    ]
    summary = evaluator.summarize_system(
        external_rows=external,
        final_rows=final,
        external_audit={"missing_reported_revisions": [{"beatmap_id": 99}]},
        freeze_payload_sha256="a" * 64,
        revision_audit={
            "exact_registry_hits": 1,
            "replacement_revision_mismatches": [{"sample_id": "replacement"}],
        },
    )
    assert summary["human_final_test"]["channel_metrics"]["map_only_complete"]["high"][
        "operational_all_maps"
    ]["events"] == 1
    assert summary["human_final_test"]["creator_cluster_audit"]["unique_creators"] == 2
    assert summary["generated_heldout"]["source_song_clusters"] == 1
    assert summary["generated_heldout"]["seed_audit"]["independence_claim"].startswith("none")
    assert set(summary["stress_variants"]["variants"]) == evaluator.REQUIRED_STRESS_VARIANTS
    assert summary["public_set_level_candidates"]["individual_positive_metrics_emitted"] is False
    assert summary["reported_but_missing_revisions"]["replacement_substitution"] == "forbidden"
    assert summary["decision_policy"]["map_or_deep_statistic_computed"] is False


def test_semantic_viability_requires_usable_whitebox_and_deep_fusion_per_audio_row():
    rows = [
        _row("generated", "generated_holdout", 1),
        _row("stress", "stress_variant", 2, variant="global_reflection"),
    ]
    for row in rows:
        row["audit"].update(
            {
                "whitebox_required_checkpoints": ["v29", "v30", "v31", "v32", "v32-mini"],
                "whitebox_observed_checkpoints": ["v29", "v30", "v31", "v32", "v32-mini"],
            }
        )

    audit = evaluator.require_audio_deep_semantic_viability(rows, phase="external")
    assert audit["status"] == "passed"
    assert audit["audio_backed_maps"] == 2

    rows[0]["channels"]["whitebox"] = _outcome("whitebox", abstain=True)
    rows[0]["channels"]["deep_fusion"] = _outcome("deep_fusion", abstain=True)
    with pytest.raises(
        FreezeError,
        match=r"generated_holdout/deep_fusion=1.*generated_holdout/whitebox=1",
    ):
        evaluator.require_audio_deep_semantic_viability(rows, phase="external")


def test_semantic_viability_audits_strict_calibrated_upstream_abstention():
    rows = [_row("eligible", "human_final_test", 1), _row("outside", "human_final_test", 2)]
    for row in rows:
        row["audit"].update(
            {
                "whitebox_required_checkpoints": ["v29", "v30"],
                "whitebox_observed_checkpoints": ["v29", "v30"],
            }
        )
    cheap = rows[1]["raw"]["map_only_report"]["analysis_channels"]["cheap_fusion_v1"]
    cheap.update(
        {
            "status": "abstain",
            "available": True,
            "decision_usable": False,
            "calibrated": False,
            "score": None,
            "abstention_reasons": [
                "content_v2 is outside its calibrated representation support"
            ],
        }
    )
    rows[1]["channels"]["deep_fusion"] = _outcome("deep_fusion", abstain=True)
    audit = evaluator.require_audio_deep_semantic_viability(rows, phase="final")
    assert audit["deep_eligible_maps"] == 1
    assert audit["calibrated_upstream_abstention_maps"] == 1
    assert audit["cohorts"]["human_final_test"]["usable_maps"]["whitebox"] == 2

    cheap["abstention_reasons"] = ["synthetic implementation failure"]
    with pytest.raises(FreezeError, match="deep_fusion_upstream_contract=1"):
        evaluator.require_audio_deep_semantic_viability(rows, phase="final")


def test_semantic_viability_rejects_nominal_channels_without_exact_checkpoint_coverage():
    row = _row("final", "human_final_test", 1)
    row["audit"].update(
        {
            "whitebox_required_checkpoints": ["v29", "v30"],
            "whitebox_observed_checkpoints": ["v29"],
        }
    )
    with pytest.raises(FreezeError, match="checkpoint_coverage=1"):
        evaluator.require_audio_deep_semantic_viability([row], phase="final")


def test_missing_stress_variant_fails_before_final_unlock():
    specs = [
        _spec(f"stress-{variant}", "stress_variant", index, variant=variant)
        for index, variant in enumerate(sorted(evaluator.REQUIRED_STRESS_VARIANTS - {"global_reflection"}), 1)
    ]
    with pytest.raises(FreezeError, match="coverage is incomplete.*global_reflection"):
        evaluator.validate_stress_coverage(specs)


def test_duplicate_and_final_pollution_are_rejected_from_external_specs():
    base = [
        _spec("generated", "generated_holdout", 1),
        _spec("public", "public_exact_positive", 2),
        _spec("hard", "verified_human_hard_negative", 3),
    ]
    duplicate = evaluator.SampleSpec(
        **{
            **base[-1].__dict__,
            "sample_id": "different-id",
            "chart_sha256": base[0].chart_sha256,
        }
    )
    with pytest.raises(FreezeError, match="duplicate exact chart revision"):
        evaluator.validate_external_specs(base + [duplicate])
    leaked = _spec("human-final_test:9:9", "human_final_test", 9)
    with pytest.raises(FreezeError, match="final-test leakage"):
        evaluator.validate_external_specs(base + [leaked])
    final = dataclass_replace(
        _spec("human-final_test:1:1001", "human_final_test", 1),
        label="human_final_test",
    )
    with pytest.raises(FreezeError, match="BeatmapSetIDs leaked"):
        evaluator._assert_no_final_external_overlap(base, [final])


def test_final_specs_reject_missing_duplicate_and_mixed_labels():
    one = _spec("human-final_test:1:1001", "human_final_test", 1)
    one = dataclass_replace(one, label="human_final_test")
    two = dataclass_replace(
        one,
        sample_id="human-final_test:2:1002",
        set_id=2,
        beatmap_id=1002,
        chart_sha256="b" * 64,
    )
    evaluator.validate_final_specs([one, two], expected=2)
    with pytest.raises(FreezeError, match="exactly 3"):
        evaluator.validate_final_specs([one, two], expected=3)
    with pytest.raises(FreezeError, match="duplicated"):
        evaluator.validate_final_specs([one, one], expected=2)
    with pytest.raises(FreezeError, match="polluted"):
        evaluator.validate_final_specs([one, dataclass_replace(two, label="generated")], expected=2)
    contaminated = _row(
        "final-registered",
        "human_final_test",
        9,
        beatmap_id=1009,
        registry_exact=True,
    )
    with pytest.raises(FreezeError, match="registered exact public positive"):
        evaluator.verify_final_human_semantics([contaminated])


def dataclass_replace(value, **changes):
    import dataclasses

    return dataclasses.replace(value, **changes)


def _identity(checkpoint: str = "v29"):
    identity = {
        "schema_version": CHECKPOINT_IDENTITY_SCHEMA_VERSION,
        "status": "ok",
        "checkpoint": checkpoint,
        "config_name": checkpoint,
        "source_kind": "local_snapshot",
        "repo_id": "OliBomby/synthetic",
        "resolved_revision": "1" * 40,
        "resolved_snapshot_sha256": "2" * 64,
        "resolved_model_weights_sha256": "3" * 64,
        "resolved_tokenizer_sha256": "4" * 64,
    }
    return identity | {"identity_sha256": checkpoint_identity_sha256(identity)}


def _whitebox_search_protocol(
    *, content_model_id: str = "synthetic-content", content_sha256: str = "a" * 64
):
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
                "content_model_sha256": content_sha256,
            },
            "execution": {
                "result_schema_version": evaluator.WHITEBOX_RESULT_SCHEMA,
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


def _whitebox_checkpoint_result(checkpoint: str = "v29") -> dict:
    selection = {
        **_whitebox_search_protocol()["candidate_interval_selection"],
        "content_model_calibrated": True,
        "intervals_ms": [[0, 30_000]],
        "interval_details": [],
        "total_selected_ms": 30_000,
        "chart_object_range_ms": [1_000, 10_000],
    }
    result = {
        "schema_version": evaluator.WHITEBOX_RESULT_SCHEMA,
        "status": "ok",
        "settings": {
            "temperature": 0.9,
            "top_p": 0.9,
            "device": "cuda",
            "precision": "bf16",
            "attention_implementation": "sdpa",
            "start_ms": None,
            "end_ms": None,
            "intervals_ms": [[0, 30_000]],
            "windows_per_interval": 1,
            "max_windows": None,
            "include_token_details": False,
            "forward_batch_size": 1,
        },
        "candidate_interval_selection": selection,
        "checkpoints": [
            {
                "checkpoint": checkpoint,
                "checkpoint_identity": _identity(checkpoint),
                "status": "ok",
            }
        ],
        "errors": [],
    }
    protocol = derive_search_protocol(result)
    result["search_protocol"] = protocol
    result["search_protocol_sha256"] = search_protocol_sha256(protocol)
    return result


def test_checkpoint_identity_mismatch_fails_closed():
    expected = _identity()
    evaluator.verify_runtime_identity(expected, expected, "v29")
    transported = dict(expected) | {
        "source_kind": "huggingface_cache_snapshot",
        "configured_model_source": "OliBomby/synthetic",
    }
    transported["identity_sha256"] = checkpoint_identity_sha256(transported)
    evaluator.verify_runtime_identity(transported, expected, "v29")
    changed = dict(expected)
    changed["resolved_model_weights_sha256"] = "5" * 64
    changed["identity_sha256"] = checkpoint_identity_sha256(changed)
    with pytest.raises(FreezeError, match="identity mismatch"):
        evaluator.verify_runtime_identity(changed, expected, "v29")


def test_whitebox_merge_preserves_and_validates_complete_search_binding():
    first = _whitebox_checkpoint_result("v29")
    second = _whitebox_checkpoint_result("v30")
    merged = evaluator._merge_whitebox_results([first, second])
    assert merged["status"] == "ok"
    assert merged["settings"] == first["settings"]
    assert merged["candidate_interval_selection"] == first[
        "candidate_interval_selection"
    ]
    assert merged["search_protocol"] == first["search_protocol"]
    assert merged["search_protocol_sha256"] == first["search_protocol_sha256"]


def test_whitebox_merge_cannot_treat_checkpoint_failure_as_complete():
    failed = _whitebox_checkpoint_result("v32")
    failed["status"] = "error"
    failed["checkpoints"][0] = {
        "checkpoint": "v32",
        "config_name": "v32",
        "status": "error",
        "error": {
            "stage": "scoring",
            "type": "TypeError",
            "message": "synthetic loader failure",
        },
    }

    merged = evaluator._merge_whitebox_results([failed])

    assert merged["status"] == "error"
    assert "required checkpoint result is not ok: error" in merged["errors"]


def test_whitebox_merge_rejects_missing_or_checkpoint_specific_search_protocol():
    missing = _whitebox_checkpoint_result("v29")
    missing.pop("search_protocol")
    missing.pop("search_protocol_sha256")
    with pytest.raises(FreezeError, match="lacks search_protocol"):
        evaluator._merge_whitebox_results([missing])

    bad_hash = _whitebox_checkpoint_result("v29")
    bad_hash["search_protocol_sha256"] = "0" * 64
    with pytest.raises(FreezeError, match="digest is inconsistent"):
        evaluator._merge_whitebox_results([bad_hash])

    first = _whitebox_checkpoint_result("v29")
    changed = _whitebox_checkpoint_result("v30")
    changed["settings"]["device"] = "cpu"
    # The protocol is still internally valid because device is preserved by
    # merge-level equality rather than the searched-statistic protocol hash.
    with pytest.raises(FreezeError, match="inconsistent settings"):
        evaluator._merge_whitebox_results([first, changed])

    mismatched_intervals = _whitebox_checkpoint_result("v30")
    mismatched_intervals["settings"]["intervals_ms"] = [[40_000, 50_000]]
    with pytest.raises(FreezeError, match="does not exactly match"):
        evaluator._merge_whitebox_results([first, mismatched_intervals])


def test_every_audio_cohort_uses_same_label_free_search_not_known_range(
    tmp_path: Path, monkeypatch
):
    root = tmp_path.resolve()
    content_path = _json_file(
        root / "models" / "content.json",
        {"schema_version": 1, "model_id": "synthetic-content"},
    )
    content_sha = evaluator.sha256_path(content_path)
    protocol = _whitebox_search_protocol(content_sha256=content_sha)
    protocol_hash = search_protocol_sha256(protocol)
    expected_identity = _identity("v29")
    whitebox_path = _json_file(
        root / "models" / "whitebox.json",
        {
            "schema_version": 1,
            "model_id": "synthetic-whitebox",
            "calibration": {
                "required_checkpoint_identities": {"v29": expected_identity},
                "required_search_protocol": protocol,
                "required_search_protocol_sha256": protocol_hash,
            },
        },
    )
    vendor = root / "vendor"
    vendor.mkdir()
    snapshot = root / "snapshot"
    snapshot.mkdir()
    extraction = {
        "checkpoints": ["v29"],
        "precision": "bf16",
        "device": "cuda",
        "temperature": 0.9,
        "top_p": 0.9,
        "attention_implementation": "sdpa",
        "seed": 1337,
        "result_schema_version": evaluator.WHITEBOX_RESULT_SCHEMA,
        "condition_view": "symmetric_stripped_v1",
        "windows_per_candidate_interval": 1,
        "forward_batch_size": 1,
        "label_free_interval_selection": True,
        "selection_method": "synthetic",
        "content_model_id": "synthetic-content",
        "content_model_sha256": content_sha,
        "required_search_protocol": protocol,
        "required_search_protocol_sha256": protocol_hash,
        "include_token_details": False,
        "max_windows_public": None,
    }
    gate = {
        "payload": {
            "protocol": {"whitebox_extraction": extraction},
            "artifacts": {
                "production_models": [_descriptor(root, content_path, "content")]
            },
            "whitebox": {
                "vendor": {"root_token": project_token(root, vendor)},
                "checkpoints": [
                    {
                        "name": "v29",
                        "model_id": "OliBomby/synthetic",
                        "revision": "1" * 40,
                    }
                ],
            },
        }
    }
    chart = _write(
        root / "case" / "map.osu",
        b"osu file format v14\n\n"
        b"[General]\nAudioFilename: audio.mp3\nMode: 0\n\n"
        b"[Metadata]\nTitle:T\nArtist:A\nCreator:C\nVersion:H\n"
        b"BeatmapID:1\nBeatmapSetID:1\n\n"
        b"[Difficulty]\nCircleSize:4\nOverallDifficulty:8\nApproachRate:9\n"
        b"SliderMultiplier:1.4\nSliderTickRate:1\n\n"
        b"[TimingPoints]\n0,500,4,2,1,100,1,0\n\n"
        b"[HitObjects]\n64,192,1000,1,0,0:0:0:0:\n"
        b"128,192,20000,1,0,0:0:0:0:\n"
        b"192,192,60000,1,0,0:0:0:0:\n",
    )
    audio = _write(root / "case" / "audio.mp3", b"synthetic audio")

    calls = []

    class FakeEngine:
        def __init__(self, options):
            self.options = options

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def availability(self):
            return {"available": True}

        def score(self, _chart, _audio):
            calls.append(self.options)
            checkpoint = self.options.checkpoints[0].config_name
            return {
                "schema_version": evaluator.WHITEBOX_RESULT_SCHEMA,
                "status": "ok",
                "settings": {
                    "temperature": self.options.temperature,
                    "top_p": self.options.top_p,
                    "device": self.options.device,
                    "precision": self.options.precision,
                    "attention_implementation": (
                        self.options.attention_implementation
                    ),
                    "start_ms": self.options.start_ms,
                    "end_ms": self.options.end_ms,
                    "intervals_ms": [list(pair) for pair in self.options.intervals_ms],
                    "windows_per_interval": self.options.windows_per_interval,
                    "max_windows": self.options.max_windows,
                    "include_token_details": self.options.include_token_details,
                    "forward_batch_size": self.options.forward_batch_size,
                },
                "checkpoints": [
                    {
                        "checkpoint": checkpoint,
                        "checkpoint_identity": expected_identity,
                    }
                ],
                "errors": [],
            }

    class FakeDiscriminator:
        @classmethod
        def from_path(cls, _path):
            return cls()

        def score(self, _result):
            return {"status": "ok", "available": True, "decision_usable": False}

    class FakeDetector:
        def analyze_deep_fusion(self, *_args, **_kwargs):
            return {"status": "abstain", "available": False, "decision_usable": False}

    monkeypatch.setattr(evaluator, "WhiteboxEngine", FakeEngine)
    monkeypatch.setattr(evaluator, "WhiteboxDiscriminator", FakeDiscriminator)
    monkeypatch.setattr(
        evaluator,
        "normalize_channel",
        lambda channel, _raw: _outcome(channel, abstain=True),
    )
    cohorts = (
        "generated_holdout",
        "stress_variant",
        "lora_robustness",
        "public_exact_positive",
        "public_set_candidate",
        "replacement_revision",
        "verified_human_hard_negative",
        "human_final_test",
    )
    rows = []
    for index, cohort in enumerate(cohorts, 1):
        row = _row(f"audio-{cohort}", cohort, index)
        row["sample"].update(
            {
                "chart_path": str(chart),
                "audio_path": str(audio),
                "audio_sha256": evaluator.sha256_path(audio),
                # This range is positive-label metadata for several real
                # manifests. It must never control the calibrated search.
                "start_ms": 12_345,
                "end_ms": 23_456,
            }
        )
        row["raw"]["map_only_report"] = {
            "analysis_channels": {
                "content_v2": {
                    "available": True,
                    "calibrated": True,
                    "model_id": "synthetic-content",
                    "windows": [
                        {"score": 0.9, "start_ms": 10_000, "end_ms": 25_000}
                    ],
                },
                "cheap_fusion_v1": {},
            }
        }
        rows.append(row)

    evaluator.score_audio_deep(
        rows,
        root=root,
        gate=gate,
        checkpoint_snapshots={"v29": snapshot},
        detector=FakeDetector(),
        whitebox_model_path=whitebox_path,
    )

    assert len(calls) == len(cohorts)
    assert all(call.start_ms is None and call.end_ms is None for call in calls)
    assert all(call.max_windows is None and call.intervals_ms for call in calls)
    assert all(call.windows_per_interval == 1 for call in calls)
    for row in rows:
        selection = row["raw"]["whitebox_result"][
            "candidate_interval_selection"
        ]
        assert selection["content_model_id"] == "synthetic-content"
        assert selection["content_model_sha256"] == content_sha
        assert row["raw"]["whitebox_result"]["search_protocol_sha256"] == protocol_hash
        assert row["audit"]["manifest_known_range_usage"].endswith(
            "not_used_for_whitebox_scoring"
        )
        assert row["audit"]["manifest_known_range_localization"][
            "selection_was_computed_before_and_without_this_range"
        ] is True
        assert row["audit"]["whitebox_known_ranges_controlled_scoring"] is False
    csv_text = evaluator._csv_bytes(rows).decode("utf-8-sig")
    assert "whitebox_search_protocol_sha256" in csv_text.splitlines()[0]
    assert protocol_hash in csv_text
    assert "localization_audit_only_not_used_for_whitebox_scoring" in csv_text

    # A known positive interval must not become a fallback when the frozen
    # label-free proposer is unavailable.
    blocked = _row("known-range-without-proposal", "generated_holdout", 999)
    blocked["sample"].update(
        {
            "chart_path": str(chart),
            "audio_path": str(audio),
            "audio_sha256": evaluator.sha256_path(audio),
            "start_ms": 12_345,
            "end_ms": 23_456,
        }
    )
    blocked["raw"]["map_only_report"] = {
        "analysis_channels": {
            "content_v2": {"available": False},
            "cheap_fusion_v1": {},
        }
    }
    calls_before = len(calls)
    evaluator.score_audio_deep(
        [blocked],
        root=root,
        gate=gate,
        checkpoint_snapshots={"v29": snapshot},
        detector=FakeDetector(),
        whitebox_model_path=whitebox_path,
    )
    assert len(calls) == calls_before
    assert blocked["raw"]["whitebox_result"]["status"] == "error"
    assert "label-free content interval selection is unavailable" in " ".join(
        blocked["raw"]["whitebox_result"]["errors"]
    )


def test_external_audio_is_used_only_when_exactly_manifest_bound(tmp_path: Path):
    root = tmp_path.resolve()
    audio = _write(root / "case" / "audio.mp3", b"audio")
    assert evaluator._bound_audio(root, {}, label="case") == (None, None)
    with pytest.raises(FreezeError, match="partial/unbound"):
        evaluator._bound_audio(root, {"audio_path": str(audio)}, label="case")
    path, digest = evaluator._bound_audio(
        root,
        {
            "audio": {
                "path": str(audio),
                "sha256": evaluator.sha256_path(audio),
                "bytes": audio.stat().st_size,
            }
        },
        label="case",
    )
    assert path == audio
    assert digest == evaluator.sha256_path(audio)


def test_generated_training_overlap_fails_while_hard_negative_exposure_is_disclosed(tmp_path: Path):
    root = tmp_path.resolve()
    report = _write(
        root / "train.json",
        json.dumps(
            {
                "rows": [
                    {"group": "set:10", "label": 1},
                    {"group": "set:30", "label": 0},
                ],
                "excluded_preregistered_heldout_set_ids": [10],
            }
        ).encode(),
    )
    gate = {
        "payload": {
            "artifacts": {
                "training_reports": [_descriptor(root, report, "content")]
            }
        }
    }
    specs = [
        _spec("generated", "generated_holdout", 10),
        _spec("hard", "verified_human_hard_negative", 30),
    ]
    with pytest.raises(FreezeError, match="leaked into content training rows"):
        evaluator.audit_training_overlap(root=root, gate=gate, specs=specs)

    report.write_text(
        json.dumps(
            {
                "rows": [
                    {"group": "set:11", "label": 1},
                    {"group": "set:30", "label": 0},
                ],
                "excluded_preregistered_heldout_set_ids": [10],
            }
        ),
        encoding="utf-8",
    )
    gate["payload"]["artifacts"]["training_reports"] = [
        _descriptor(root, report, "content")
    ]
    audit = evaluator.audit_training_overlap(root=root, gate=gate, specs=specs)
    assert audit["channels"]["content"]["generated_heldout_overlap"] == []
    assert audit["channels"]["content"]["verified_hard_negative_training_overlap"] == [30]
    leaked_final = dataclass_replace(
        _spec("human-final_test:11:1011", "human_final_test", 11),
        label="human_final_test",
    )
    with pytest.raises(FreezeError, match="final human BeatmapSetIDs leaked"):
        evaluator.audit_final_training_overlap(
            root=root, gate=gate, final_specs=[leaked_final]
        )
    clean_final = dataclass_replace(
        _spec("human-final_test:99:1099", "human_final_test", 99),
        label="human_final_test",
    )
    assert evaluator.audit_final_training_overlap(
        root=root, gate=gate, final_specs=[clean_final]
    )["outcome"].startswith("passed")


def test_lora_never_fit_training_overlap_is_fail_closed(tmp_path: Path):
    root = tmp_path.resolve()
    report = _write(
        root / "train.json",
        json.dumps(
            {
                "rows": [{"group": "set:10", "label": 1}],
                "excluded_preregistered_heldout_set_ids": [10],
            }
        ).encode(),
    )
    gate = {
        "payload": {
            "artifacts": {
                "training_reports": [_descriptor(root, report, "content")]
            }
        }
    }
    lora = dataclass_replace(
        _spec("lora", "lora_robustness", 10),
        never_fit=True,
        label="generated_external_never_fit",
    )
    with pytest.raises(FreezeError, match="generated heldout source sets leaked"):
        evaluator.audit_training_overlap(root=root, gate=gate, specs=[lora])

    report.write_text(
        json.dumps(
            {
                "rows": [{"group": "set:11", "label": 1}],
                "excluded_preregistered_heldout_set_ids": [10],
            }
        ),
        encoding="utf-8",
    )
    gate["payload"]["artifacts"]["training_reports"] = [
        _descriptor(root, report, "content")
    ]
    audit = evaluator.audit_training_overlap(root=root, gate=gate, specs=[lora])
    assert audit["lora_robustness_never_fit_sets"] == 1
    assert audit["channels"]["content"]["generated_heldout_overlap"] == []


def test_final_evaluator_rejects_synthetic_optional_lora_profile():
    with pytest.raises(FreezeError, match="production 4×20 LoRA"):
        evaluator.require_production_lora_profile(
            {
                "payload": {
                    "protocol": {
                        "external_robustness_profile": (
                            "synthetic_compatibility_optional_lora"
                        )
                    },
                    "artifacts": {},
                }
            }
        )


def _write(path: Path, data: bytes = b"synthetic\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _descriptor(root: Path, path: Path, role: str | None = None):
    value = evaluator._file_descriptor(root, path)
    return ({"role": role} | value) if role else value


def _lora_role_stubs() -> list[dict[str, str]]:
    return [
        {"role": f"lora_robustness_child_{index}"} for index in range(1, 5)
    ]


def _json_file(path: Path, value: object) -> Path:
    return _write(
        path,
        (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    )


def _synthetic_lora_children(root: Path) -> tuple[list[dict], list[Path]]:
    sets = list(range(1001, 1011))
    seed_contract = [
        {"seed": 505, "difficulty": 4.5, "hitsounded": False},
        {"seed": 606, "difficulty": 6.5, "hitsounded": True},
    ]
    split = _json_file(
        root / "data" / "split.json",
        {
            "heldout_generated_test_set_ids": sets,
            "policy": {
                "heldout_generated_test": "Must not be used for fitting or calibration."
            },
        },
    )
    adapter_specs = []
    base_models = {
        "v30": {
            "repository": "OliBomby/Mapperatorinator-v30",
            "revision": "9" * 40,
        },
        "v32": {
            "repository": "OliBomby/Mapperatorinator-v32",
            "revision": "b" * 40,
        },
    }
    for name, config, repository, revision, weight_bytes in (
        (
            "v30_2025",
            "v30",
            "OliBomby/Mapperatorinator-v30-LoRA-2025",
            "c" * 40,
            b"v30-2025",
        ),
        (
            "v30_kroytz",
            "v30",
            "OliBomby/Mapperatorinator-v30-LoRA-Kroytz",
            "d" * 40,
            b"v30-kroytz",
        ),
        (
            "v32_kroytz",
            "v32",
            "OliBomby/Mapperatorinator-v32-LoRA-Kroytz",
            "e" * 40,
            b"v32-kroytz",
        ),
        (
            "v32_voxell",
            "v32",
            "OliBomby/Mapperatorinator-v32-LoRA-Voxell",
            "f" * 40,
            b"v32-voxell",
        ),
    ):
        snapshot = root / "snapshots" / name
        weight = _write(snapshot / "adapter_model.safetensors", weight_bytes)
        adapter_specs.append(
            {
                "name": name,
                "config": config,
                "base_model_repository": base_models[config]["repository"],
                "base_model_revision": base_models[config]["revision"],
                "repository": repository,
                "revision": revision,
                "adapter_weight_sha256": evaluator.sha256_path(weight),
                "adapter_weight_bytes": len(weight_bytes),
                "snapshot": snapshot,
            }
        )
    prereg = _json_file(
        root / "data" / "lora-preregistered.json",
        {
            "created_before_any_lora_output_generation_or_detector_score_review": True,
            "purpose": "Synthetic never-fit external test fixture.",
            "base_models": base_models,
            "generator": {
                "repository": "https://github.com/OliBomby/Mapperatorinator",
                "source_revision": "current",
                "duration_ms": 45_000,
                "precision": "bf16",
            },
            "adapters": [
                {key: value for key, value in adapter.items() if key != "snapshot"}
                for adapter in adapter_specs
            ],
            "source_split_manifest": str(split),
            "source_split_manifest_sha256": evaluator.sha256_path(split),
            "source_role": "heldout_generated_test",
            "set_ids": sets,
            "seed_difficulties": seed_contract,
            "expected_outputs_per_adapter": 20,
            "expected_outputs_total": 80,
            "evaluation_policy": {
                "primary_unit": "BeatmapSetID/source song",
                "decision_rule": "Never tune after seeing this cohort.",
            },
        },
    )
    child_paths: list[Path] = []
    for adapter in adapter_specs:
        records = []
        base_model = base_models[adapter["config"]]
        for set_id in sets:
            reference = _write(
                root / "data" / "source" / str(set_id) / "reference.osu",
                f"reference-{set_id}".encode(),
            )
            audio = _write(
                root / "data" / "source" / str(set_id) / "audio.mp3",
                f"audio-{set_id}".encode(),
            )
            for contract in seed_contract:
                seed = contract["seed"]
                output = _write(
                    root
                    / "data"
                    / "generated"
                    / adapter["name"]
                    / str(set_id)
                    / str(seed)
                    / "beatmap.osu",
                    f"{adapter['name']}-{set_id}-{seed}".encode(),
                )
                records.append(
                    {
                        "status": "generated",
                        "config": adapter["config"],
                        "source_revision": "current",
                        "model_path": base_model["repository"],
                        "model_revision": base_model["revision"],
                        "generator_commit": "a" * 40,
                        "lora_adapter_name": adapter["name"],
                        "lora_path": adapter["repository"],
                        "lora_revision": adapter["revision"],
                        "lora_weight_sha256": adapter["adapter_weight_sha256"],
                        "set_id": set_id,
                        "seed": seed,
                        "difficulty": contract["difficulty"],
                        "hitsounded": contract["hitsounded"],
                        "reference": str(reference),
                        "reference_sha256": evaluator.sha256_path(reference),
                        "audio": str(audio),
                        "audio_sha256": evaluator.sha256_path(audio),
                        "range_ms": [0, 45_000],
                        "output": str(output),
                        "output_sha256": evaluator.sha256_path(output),
                        "objects": 10,
                    }
                )
        manifest = {
            "schema_version": 2,
            "generator_repository": "https://github.com/OliBomby/Mapperatorinator",
            "generator_commit": "a" * 40,
            "source_revision": "current",
            "config": adapter["config"],
            "corpus_variant": f"{adapter['config']}-lora-{adapter['name']}",
            "model_path": base_model["repository"],
            "model_revision": base_model["revision"],
            "lora_adapter_name": adapter["name"],
            "lora_path": adapter["repository"],
            "lora_revision": adapter["revision"],
            "lora_weight_sha256": adapter["adapter_weight_sha256"],
            "lora_snapshot_path": str(adapter["snapshot"]),
            "preregistration_manifest": str(prereg),
            "preregistration_manifest_sha256": evaluator.sha256_path(prereg),
            "split": "test",
            "duration_ms": 45_000,
            "precision": "bf16",
            "seed_difficulties": [
                {"seed": row["seed"], "difficulty": row["difficulty"]}
                for row in seed_contract
            ],
            "seeds": [row["seed"] for row in seed_contract],
            "difficulties": [row["difficulty"] for row in seed_contract],
            "records": records,
        }
        child_paths.append(
            _json_file(root / "data" / f"lora-{adapter['name']}.json", manifest)
        )
    descriptors = [
        _descriptor(root, path, f"lora_robustness_child_{index}")
        for index, path in enumerate(sorted(child_paths), 1)
    ]
    return descriptors, sorted(child_paths)


def test_lora_robustness_four_child_contract_and_cluster_reporting(tmp_path: Path):
    root = tmp_path.resolve()
    descriptors, _ = _synthetic_lora_children(root)
    verified = evaluator.validate_lora_robustness_manifest(root, descriptors)
    assert len(verified["records"]) == 80
    assert set(verified["adapters"]) == {
        "v30_2025",
        "v30_kroytz",
        "v32_kroytz",
        "v32_voxell",
    }
    specs, audit = evaluator._load_lora_robustness_manifest(root, descriptors)
    assert len(specs) == 80
    assert len({spec.set_id for spec in specs}) == 10
    assert all(spec.never_fit and spec.cohort == "lora_robustness" for spec in specs)
    assert audit["cross_product"].startswith("4 adapters × 10")

    scored = []
    for spec in specs:
        row = _row(spec.sample_id, spec.cohort, spec.set_id)
        row["sample"].update(evaluator._public_spec(spec))
        scored.append(row)
    final = [_row("human", "human_final_test", 9001, beatmap_id=9002)]
    summary = evaluator.summarize_system(
        external_rows=scored,
        final_rows=final,
        external_audit={
            "missing_reported_revisions": [],
            "lora_robustness": audit,
            "training_leakage": {"outcome": "synthetic zero overlap"},
        },
        freeze_payload_sha256="f" * 64,
        revision_audit={"exact_registry_hits": 0},
    )
    lora = summary["lora_robustness_external_never_fit"]
    assert lora["configured"] is True
    assert lora["maps"] == 80
    assert lora["source_set_clusters"] == 10
    assert set(lora["by_adapter"]) == {
        "v30_2025",
        "v30_kroytz",
        "v32_kroytz",
        "v32_voxell",
    }
    assert all(entry["source_set_clusters"] == 10 for entry in lora["by_adapter"].values())
    assert set(lora["by_config"]) == {"v30", "v32"}


def test_lora_robustness_rejects_post_prereg_adapter_revision_change(tmp_path: Path):
    root = tmp_path.resolve()
    _descriptors, paths = _synthetic_lora_children(root)
    child = json.loads(paths[0].read_text(encoding="utf-8"))
    child["lora_revision"] = "e" * 40
    for row in child["records"]:
        row["lora_revision"] = "e" * 40
    _json_file(paths[0], child)
    descriptors = [
        _descriptor(root, path, f"lora_robustness_child_{index}")
        for index, path in enumerate(paths, 1)
    ]
    with pytest.raises(FreezeError, match="adapter/base/config lineage mismatch"):
        evaluator.validate_lora_robustness_manifest(root, descriptors)


def test_lora_robustness_rejects_missing_row_without_replacement(tmp_path: Path):
    root = tmp_path.resolve()
    _descriptors, paths = _synthetic_lora_children(root)
    child = json.loads(paths[0].read_text(encoding="utf-8"))
    child["records"].pop()
    _json_file(paths[0], child)
    descriptors = [
        _descriptor(root, path, f"lora_robustness_child_{index}")
        for index, path in enumerate(paths, 1)
    ]
    with pytest.raises(FreezeError, match="required 80 rows"):
        evaluator.validate_lora_robustness_manifest(root, descriptors)


def test_authorization_output_scope_and_one_shot_claim_replay(tmp_path: Path, monkeypatch):
    root = tmp_path.resolve()
    freeze_path = _write(root / "freeze.json")
    evaluator_file = _write(root / "source" / "evaluator.py")
    manifest = _write(root / "final" / "manifest.json")
    seal = _write(root / "final" / "manifest.json.seal.json")
    auth_path = root / "authorization.json"
    output = root / "out"
    gate = {
        "payload_sha256": "a" * 64,
        "freeze_file_sha256": "b" * 64,
        "payload": {
            "protocol": {
                "external_robustness_profile": "production_required_4x20_lora"
            },
            "artifacts": {
                "critical_sources": [_descriptor(root, evaluator_file, "final_evaluator")],
                "lora_robustness_manifests": _lora_role_stubs(),
            }
        },
    }
    monkeypatch.setattr(evaluator, "verify_final_audio_manifest_seal", lambda *args, **kwargs: {})
    payload = {
        "action": "evaluate_final_human_once_after_external_cohorts",
        "acknowledgement": "accepted_exact_phrase",
        "nonce": "c" * 64,
        "freeze_token": project_token(root, freeze_path),
        "freeze_payload_sha256": gate["payload_sha256"],
        "freeze_file_sha256": gate["freeze_file_sha256"],
        "evaluator": _descriptor(root, evaluator_file, "final_evaluator"),
        "final_audio_manifest": _descriptor(root, manifest),
        "final_audio_manifest_seal": _descriptor(root, seal),
        "output_directory": project_token(root, output),
        "one_shot": True,
        "external_first": True,
        "threshold_or_policy_changes_forbidden": True,
    }
    auth = evaluator._canonical_envelope(evaluator.AUTHORIZATION_SCHEMA, payload)
    evaluator._write_json_once(auth_path, auth, "test authorization")
    verified = evaluator.verify_authorization(
        root=root,
        freeze_path=freeze_path,
        authorization_path=auth_path,
        gate=gate,
        final_audio_manifest=manifest,
        output_dir=output,
    )
    with pytest.raises(FreezeError, match="output_directory"):
        evaluator.verify_authorization(
            root=root,
            freeze_path=freeze_path,
            authorization_path=auth_path,
            gate=gate,
            final_audio_manifest=manifest,
            output_dir=root / "wrong-output",
        )
    freeze_copy = _write(root / "copied-freeze.json", freeze_path.read_bytes())
    with pytest.raises(FreezeError, match="freeze_token"):
        evaluator.verify_authorization(
            root=root,
            freeze_path=freeze_copy,
            authorization_path=auth_path,
            gate=gate,
            final_audio_manifest=manifest,
            output_dir=output,
        )
    receipt = _write(root / "out" / "external.receipt.json")
    claim_path = root / "out" / "one_shot.claim.json"
    evaluator.consume_authorization_once(
        root=root,
        claim_path=claim_path,
        gate=gate,
        authorization_path=auth_path,
        authorization=verified,
        external_receipt_path=receipt,
    )
    with pytest.raises(FreezeError, match="already been consumed"):
        evaluator.consume_authorization_once(
            root=root,
            claim_path=claim_path,
            gate=gate,
            authorization_path=auth_path,
            authorization=verified,
            external_receipt_path=receipt,
        )


def test_consumed_claim_blocks_new_authorization_from_copied_freeze(
    tmp_path: Path, monkeypatch
):
    root = tmp_path.resolve()
    freeze_a = _write(root / "freeze-a.json")
    freeze_b = _write(root / "freeze-b.json", freeze_a.read_bytes())
    evaluator_file = _write(root / "source" / "evaluator.py")
    manifest = _write(root / "final" / "manifest.json")
    _write(root / "final" / "manifest.json.seal.json")
    gate = {
        "payload_sha256": "a" * 64,
        "freeze_file_sha256": "b" * 64,
        "payload": {
            "protocol": {
                "external_robustness_profile": "production_required_4x20_lora"
            },
            "artifacts": {
                "critical_sources": [_descriptor(root, evaluator_file, "final_evaluator")],
                "lora_robustness_manifests": _lora_role_stubs(),
            }
        },
    }
    monkeypatch.setattr(evaluator, "verify_freeze", lambda *args, **kwargs: gate)
    monkeypatch.setattr(
        evaluator, "verify_final_audio_manifest_seal", lambda *args, **kwargs: {}
    )
    first_authorization_path = root / "authorization-a.json"
    first = evaluator.create_authorization(
        root=root,
        freeze_path=freeze_a,
        checkpoint_snapshots={"v29": root / "snapshot"},
        final_audio_manifest=manifest,
        output_dir=root / "out-a",
        authorization_path=first_authorization_path,
        nonce="c" * 64,
        acknowledgement=evaluator.AUTHORIZATION_PHRASE,
        evaluator_path=evaluator_file,
    )
    receipt = _write(root / "out-a" / "external.receipt.json")
    claim_path = evaluator.global_claim_path(root, gate["payload_sha256"])
    evaluator.consume_authorization_once(
        root=root,
        claim_path=claim_path,
        gate=gate,
        authorization_path=first_authorization_path,
        authorization=first,
        external_receipt_path=receipt,
    )
    with pytest.raises(FreezeError, match="already has a consumed"):
        evaluator.create_authorization(
            root=root,
            freeze_path=freeze_b,
            checkpoint_snapshots={"v29": root / "snapshot"},
            final_audio_manifest=manifest,
            output_dir=root / "out-b",
            authorization_path=root / "authorization-b.json",
            nonce="d" * 64,
            acknowledgement=evaluator.AUTHORIZATION_PHRASE,
            evaluator_path=evaluator_file,
        )


def test_authorize_hashes_final_manifest_as_opaque_bytes_only(tmp_path: Path, monkeypatch):
    root = tmp_path.resolve()
    freeze_path = _write(root / "freeze.json")
    evaluator_file = _write(root / "source" / "evaluator.py")
    manifest = _write(root / "final" / "manifest.json", b"\x00not-json-final-records")
    _write(root / "final" / "manifest.json.seal.json", b"opaque-seal")
    gate = {
        "payload_sha256": "a" * 64,
        "freeze_file_sha256": "b" * 64,
        "payload": {
            "protocol": {
                "external_robustness_profile": "production_required_4x20_lora"
            },
            "artifacts": {
                "critical_sources": [_descriptor(root, evaluator_file, "final_evaluator")],
                "lora_robustness_manifests": _lora_role_stubs(),
            }
        },
    }
    monkeypatch.setattr(evaluator, "verify_freeze", lambda *args, **kwargs: gate)
    monkeypatch.setattr(evaluator, "verify_final_audio_manifest_seal", lambda *args, **kwargs: {})
    authorization = root / "authorization.json"
    result = evaluator.create_authorization(
        root=root,
        freeze_path=freeze_path,
        checkpoint_snapshots={"v29": root / "snapshot"},
        final_audio_manifest=manifest,
        output_dir=root / "out",
        authorization_path=authorization,
        nonce="c" * 64,
        acknowledgement=evaluator.AUTHORIZATION_PHRASE,
        evaluator_path=evaluator_file,
    )
    assert result["payload"]["final_audio_manifest"]["sha256"] == evaluator.sha256_path(manifest)
    assert authorization.is_file()


def test_missing_authorization_and_completion_read_only_seal_semantics(tmp_path: Path):
    root = tmp_path.resolve()
    with pytest.raises(FreezeError, match="required and missing"):
        evaluator._load_canonical_envelope(
            root / "missing.json", evaluator.AUTHORIZATION_SCHEMA, "authorization"
        )
    freeze_path = _write(root / "freeze.json")
    auth = root / "authorization.json"
    authorization = evaluator._canonical_envelope(
        evaluator.AUTHORIZATION_SCHEMA,
        {"freeze_token": project_token(root, freeze_path)},
    )
    evaluator._write_json_once(auth, authorization, "test authorization")
    files = {
        role: _descriptor(root, _write(root / "out" / name, role.encode()))
        for role, name in {
        "evaluation_rows_jsonl_gz": "rows.gz",
        "evaluation_summary_json": "summary.json",
        "evaluation_rows_csv": "rows.csv",
        "evaluation_report_markdown": "report.md",
        }.items()
    }
    gate = {"payload_sha256": "a" * 64}
    external_rows = _write(root / "out" / "external-rows.gz")
    external_summary = _write(root / "out" / "external-summary.json")
    receipt = evaluator._canonical_envelope(
        evaluator.EXTERNAL_RECEIPT_SCHEMA,
        {
            "freeze_payload_sha256": "a" * 64,
            "semantic_viability": {"status": "passed"},
            "files": {
                "rows": _descriptor(root, external_rows),
                "summary": _descriptor(root, external_summary),
            },
        },
    )
    receipt_path = root / "out" / "external.json"
    evaluator._write_json_once(receipt_path, receipt, "test external receipt")
    claim = evaluator._canonical_envelope(
        evaluator.CLAIM_SCHEMA,
        {
            "freeze_token": project_token(root, freeze_path),
            "freeze_payload_sha256": "a" * 64,
            "authorization": _descriptor(root, auth),
            "external_receipt": _descriptor(root, receipt_path),
        },
    )
    claim_path = evaluator.global_claim_path(root, "a" * 64)
    evaluator._write_json_once(claim_path, claim, "test claim")
    files["external_receipt"] = _descriptor(root, receipt_path)
    files["one_shot_claim"] = _descriptor(root, claim_path)
    completion = evaluator._canonical_envelope(
        evaluator.COMPLETION_SEAL_SCHEMA,
        {
            "freeze_token": project_token(root, freeze_path),
            "freeze_payload_sha256": "a" * 64,
            "authorization_sha256": evaluator.sha256_path(auth),
            "semantic_viability": {
                "external": {"status": "passed"},
                "final": {"status": "passed"},
            },
            "files": files,
        },
    )
    seal = root / "out" / "completion.seal.json"
    evaluator._write_json_once(seal, completion, "test completion")
    assert evaluator._verify_completion(
        root=root, path=seal, gate=gate, authorization_path=auth
    )["payload_sha256"] == completion["payload_sha256"]
    Path(root / "out" / "summary.json").write_text("changed", encoding="utf-8")
    with pytest.raises(FreezeError, match="changed"):
        evaluator._verify_completion(root=root, path=seal, gate=gate, authorization_path=auth)


def test_report_artifacts_are_deterministic_and_contain_full_channel_rows():
    row = _row("final", "human_final_test", 1, beatmap_id=2)
    first = evaluator._gzip_jsonl_bytes([row])
    second = evaluator._gzip_jsonl_bytes([row])
    assert first == second
    import gzip

    decoded = json.loads(gzip.decompress(first).decode().strip())
    assert set(evaluator.CHANNELS).issubset(decoded["channels"])
    assert decoded["audit"]["map_only_and_deep_combined_with_or"] is False


def test_streamed_jsonl_matches_in_memory_encoding_and_is_immutable(tmp_path: Path):
    rows = [_row("one", "generated_holdout", 1), _row("two", "human_final_test", 2)]
    target = tmp_path / "rows.jsonl.gz"
    assert evaluator._write_gzip_jsonl_once(target, rows, "test rows") is True
    assert target.read_bytes() == evaluator._gzip_jsonl_bytes(rows)
    assert evaluator._write_gzip_jsonl_once(target, rows, "test rows") is False
    with pytest.raises(FreezeError, match="refusing to replace"):
        evaluator._write_gzip_jsonl_once(
            target, rows + [_row("three", "human_final_test", 3)], "test rows"
        )


def test_compact_whitebox_evidence_preserves_aggregates_and_binds_omitted_windows():
    full = {
        "schema_version": evaluator.WHITEBOX_RESULT_SCHEMA,
        "status": "ok",
        "checkpoints": [
            {
                "checkpoint": "v29",
                "status": "ok",
                "checkpoint_identity": {"identity_sha256": "a" * 64},
                "overall": {"nll": {"mean": 1.25}},
                "families": {"t": {"token_count": 2}},
                "contexts": {"timing": {"token_count": 1}},
                "windows": [
                    {"window_index": 0, "token_count": 2, "summary": {"x": 1}}
                ],
            }
        ],
        "candidate_interval_selection": {"intervals_ms": [[0, 45_000]]},
        "search_protocol_sha256": "b" * 64,
    }
    compact = evaluator._compact_whitebox_evidence(full)
    checkpoint = compact["checkpoints"][0]
    assert "windows" not in checkpoint
    assert checkpoint["overall"] == full["checkpoints"][0]["overall"]
    assert checkpoint["families"] == full["checkpoints"][0]["families"]
    retention = checkpoint["window_evidence_retention"]
    assert retention["window_count"] == 1
    assert retention["raw_windows_omitted_after_discriminator_scoring"] is True
    assert compact["evidence_retention"]["omitted_raw_windows"] == 1
    assert compact["evidence_retention"]["full_pre_discriminator_result_sha256"] == (
        evaluator._sha256_bytes(evaluator.canonical_json_bytes(full))
    )


def test_deep_checkpoint_persists_each_row_and_releases_detailed_evidence(
    tmp_path: Path, monkeypatch
):
    root = tmp_path.resolve()
    output = root / "out"
    specs = [_spec("one", "human_final_test", 1), _spec("two", "human_final_test", 2)]
    rows = [
        _row(spec.sample_id, spec.cohort, spec.set_id, beatmap_id=spec.beatmap_id)
        for spec in specs
    ]
    for row, spec in zip(rows, specs, strict=True):
        row["sample"]["chart_sha256"] = spec.chart_sha256
    gate = {
        "payload_sha256": "a" * 64,
        "freeze_file_sha256": "b" * 64,
    }

    def fake_score(values, *, completed_row_sink, completed_prefix, **kwargs):
        assert completed_prefix == 0
        for index in range(completed_prefix, len(values)):
            values[index]["raw"]["whitebox_result"] = {"large": "x" * 100_000}
            values[index]["raw"]["whitebox_discriminator"] = {"status": "ok"}
            values[index]["raw"]["deep_fusion"] = {"status": "ok"}
            completed_row_sink(index, values[index])

    monkeypatch.setattr(evaluator, "score_audio_deep", fake_score)
    compact = evaluator._score_deep_with_durable_checkpoint(
        rows,
        root=root,
        output=output,
        gate=gate,
        phase="final",
        specs=specs,
        checkpoint_snapshots={},
        detector=object(),
        whitebox_model_path=root / "whitebox.json",
        checkpoint_dir=output / "whitebox",
    )
    rows_path, seal_path = evaluator._phase_checkpoint_paths(
        output, gate["payload_sha256"], "final", "deep_scored"
    )
    assert rows_path.is_file() and seal_path.is_file()
    assert not (rows_path.parent / ".deep_scored.rows.progress.jsonl").exists()
    assert all("whitebox_result" not in row["raw"] for row in compact)
    detailed = evaluator._read_checkpoint_rows(rows_path)
    assert all(len(row["raw"]["whitebox_result"]["large"]) == 100_000 for row in detailed)


def test_deep_checkpoint_resumes_only_unpersisted_suffix(tmp_path: Path, monkeypatch):
    root = tmp_path.resolve()
    output = root / "out"
    specs = [_spec("one", "human_final_test", 1), _spec("two", "human_final_test", 2)]
    gate = {"payload_sha256": "c" * 64, "freeze_file_sha256": "d" * 64}

    def fresh_rows():
        values = [
            _row(spec.sample_id, spec.cohort, spec.set_id, beatmap_id=spec.beatmap_id)
            for spec in specs
        ]
        for value, spec in zip(values, specs, strict=True):
            value["sample"]["chart_sha256"] = spec.chart_sha256
        return values

    calls = []

    def interrupted(values, *, completed_row_sink, completed_prefix, **kwargs):
        calls.append(completed_prefix)
        values[0]["raw"]["whitebox_result"] = {"persisted": 0}
        completed_row_sink(0, values[0])
        raise RuntimeError("synthetic interruption")

    monkeypatch.setattr(evaluator, "score_audio_deep", interrupted)
    with pytest.raises(RuntimeError, match="synthetic interruption"):
        evaluator._score_deep_with_durable_checkpoint(
            fresh_rows(), root=root, output=output, gate=gate, phase="final",
            specs=specs, checkpoint_snapshots={}, detector=object(),
            whitebox_model_path=root / "whitebox.json", checkpoint_dir=output / "whitebox",
        )

    def resumed(values, *, completed_row_sink, completed_prefix, **kwargs):
        calls.append(completed_prefix)
        assert completed_prefix == 1
        values[1]["raw"]["whitebox_result"] = {"persisted": 1}
        completed_row_sink(1, values[1])

    monkeypatch.setattr(evaluator, "score_audio_deep", resumed)
    evaluator._score_deep_with_durable_checkpoint(
        fresh_rows(), root=root, output=output, gate=gate, phase="final",
        specs=specs, checkpoint_snapshots={}, detector=object(),
        whitebox_model_path=root / "whitebox.json", checkpoint_dir=output / "whitebox",
    )
    assert calls == [0, 1]
    rows_path, _ = evaluator._phase_checkpoint_paths(
        output, gate["payload_sha256"], "final", "deep_scored"
    )
    assert [row["raw"]["whitebox_result"]["persisted"] for row in evaluator._read_checkpoint_rows(rows_path)] == [0, 1]


def test_small_synthetic_end_to_end_orders_external_before_one_shot_final_and_rerun_is_read_only(
    tmp_path: Path, monkeypatch
):
    root = tmp_path.resolve()
    output = root / "out"
    freeze_path = _write(root / "freeze.json")
    final_manifest = _write(root / "final" / "manifest.json")
    _write(root / "final" / "manifest.json.seal.json")
    authorization_path = root / "authorization.json"
    evaluator_path = _write(root / "source" / "evaluator.py")
    snapshot = root / "snapshot"
    snapshot.mkdir()
    gate = {
        "payload_sha256": "a" * 64,
        "freeze_file_sha256": "b" * 64,
        "envelope": {"schema": "synthetic-freeze"},
        "payload": {
            "protocol": {
                "expected_maps": 2,
                "external_robustness_profile": "production_required_4x20_lora",
            },
            "artifacts": {"lora_robustness_manifests": _lora_role_stubs()},
        },
    }
    auth = evaluator._canonical_envelope(
        evaluator.AUTHORIZATION_SCHEMA,
        {
            "freeze_token": project_token(root, freeze_path),
            "final_audio_manifest": _descriptor(root, final_manifest),
            "final_audio_manifest_seal": _descriptor(
                root, root / "final" / "manifest.json.seal.json"
            ),
        },
    )
    evaluator._write_json_once(authorization_path, auth, "synthetic authorization")
    events: list[str] = []

    external_specs = [
        _spec("generated", "generated_holdout", 10),
        _spec("public", "public_exact_positive", 20),
        _spec("candidate", "public_set_candidate", 21),
        _spec("replacement", "replacement_revision", 20),
        _spec("hard", "verified_human_hard_negative", 30),
    ] + [
        _spec(f"stress-{name}", "stress_variant", 100 + index, variant=name)
        for index, name in enumerate(sorted(evaluator.REQUIRED_STRESS_VARIANTS))
    ]
    external_audit = {
        "missing_reported_revisions": [],
        "cohort_counts": dict(
            sorted(
                __import__("collections").Counter(spec.cohort for spec in external_specs).items()
            )
        ),
    }

    final_validated = []
    for index in (1, 2):
        chart = _write(root / "final" / f"{index}.osu", f"chart-{index}".encode())
        audio = _write(root / "final" / f"{index}.mp3", f"audio-{index}".encode())
        final_validated.append(
            {
                "set_id": index,
                "beatmap_id": 1000 + index,
                "chart_path": chart,
                "audio_path": audio,
                "chart": {"sha256": evaluator.sha256_path(chart)},
                "audio": {"sha256": evaluator.sha256_path(audio)},
            }
        )

    monkeypatch.setattr(evaluator, "verify_freeze", lambda *args, **kwargs: gate)
    monkeypatch.setattr(evaluator, "verify_authorization", lambda **kwargs: auth)
    monkeypatch.setattr(
        evaluator,
        "load_external_specs",
        lambda **kwargs: (external_specs, external_audit),
    )
    monkeypatch.setattr(evaluator, "_detector", lambda *args, **kwargs: (object(), root / "wb.json"))
    monkeypatch.setattr(
        evaluator,
        "validate_final_audio_manifest",
        lambda *args, **kwargs: (
            events.append(
                "final_open_after_claim"
                if evaluator.global_claim_path(root, gate["payload_sha256"]).is_file()
                else "final_open_too_early"
            )
            or final_validated
        ),
    )
    monkeypatch.setattr(
        evaluator,
        "build_lineage",
        lambda *args, **kwargs: {
            "freeze": {"payload_sha256": "a" * 64},
            "production_models": {},
        },
    )
    monkeypatch.setattr(
        evaluator,
        "audit_final_training_overlap",
        lambda **kwargs: {"outcome": "synthetic zero overlap"},
    )

    def fake_map(specs, *, detector):
        phase = "final" if specs and specs[0].cohort == "human_final_test" else "external"
        events.append(f"{phase}_map")
        rows = []
        for spec in specs:
            rows.append(
                _row(
                    spec.sample_id,
                    spec.cohort,
                    spec.set_id,
                    beatmap_id=spec.beatmap_id,
                    creator=("creator-a" if spec.set_id == 1 else "creator-b"),
                    variant=spec.variant,
                    registry_exact=spec.cohort == "public_exact_positive",
                )
            )
            rows[-1]["sample"].update(
                {
                    "chart_sha256": spec.chart_sha256,
                    "generator_version": spec.generator_version or "v30",
                    "source_revision": spec.source_revision or "commit-a",
                    "difficulty": spec.difficulty or "4.2",
                    "seed": spec.seed if spec.seed is not None else 101,
                    "variant": spec.variant,
                }
            )
        return rows

    fail_final_once = {"enabled": True}

    def fake_deep(rows, **kwargs):
        phase = "final" if rows and rows[0]["sample"]["cohort"] == "human_final_test" else "external"
        events.append(f"{phase}_deep")
        if phase == "final" and fail_final_once["enabled"]:
            fail_final_once["enabled"] = False
            raise RuntimeError("synthetic interruption after one-shot claim")
        for row in rows:
            row["audit"].update(
                {
                    "whitebox_required_checkpoints": ["v29"],
                    "whitebox_observed_checkpoints": ["v29"],
                }
            )

    with pytest.raises(RuntimeError, match="synthetic interruption"):
        evaluator.run_evaluation(
            root=root,
            freeze_path=freeze_path,
            checkpoint_snapshots={"v29": snapshot},
            final_audio_manifest=final_manifest,
            authorization_path=authorization_path,
            output_dir=output,
            evaluator_path=evaluator_path,
            score_map=fake_map,
            score_deep=fake_deep,
        )
    assert evaluator.global_claim_path(root, gate["payload_sha256"]).is_file()

    first = evaluator.run_evaluation(
        root=root,
        freeze_path=freeze_path,
        checkpoint_snapshots={"v29": snapshot},
        final_audio_manifest=final_manifest,
        authorization_path=authorization_path,
        output_dir=output,
        evaluator_path=evaluator_path,
        score_map=fake_map,
        score_deep=fake_deep,
    )
    assert first["status"] == "complete"
    assert events[:2] == ["external_map", "external_deep"]
    assert events[2:] == [
        "final_open_after_claim",
        "final_map",
        "final_deep",
        "final_open_after_claim",
        "final_deep",
    ]
    assert (output / "completion.seal.json").is_file()

    monkeypatch.setattr(
        evaluator,
        "load_external_specs",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("read-only rerun reopened external/final inputs")),
    )
    second = evaluator.run_evaluation(
        root=root,
        freeze_path=freeze_path,
        checkpoint_snapshots={"v29": snapshot},
        final_audio_manifest=final_manifest,
        authorization_path=authorization_path,
        output_dir=output,
        evaluator_path=evaluator_path,
        score_map=fake_map,
        score_deep=fake_deep,
    )
    assert second["status"] == "already_complete_verified_read_only"
    assert second["final_data_reopened"] is False
    with pytest.raises(FreezeError, match="consumed"):
        evaluator.run_evaluation(
            root=root,
            freeze_path=freeze_path,
            checkpoint_snapshots={"v29": snapshot},
            final_audio_manifest=final_manifest,
            authorization_path=authorization_path,
            output_dir=root / "different-output",
            evaluator_path=evaluator_path,
            score_map=fake_map,
            score_deep=fake_deep,
        )
