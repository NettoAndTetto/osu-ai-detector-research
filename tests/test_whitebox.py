import hashlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import osu_ai_detector.whitebox as whitebox_module

from osu_ai_detector.whitebox import (
    WhiteboxCheckpoint,
    WhiteboxEngine,
    WhiteboxOptions,
    aggregate_token_records,
    apply_condition_view,
    distribution_metrics,
    nucleus_statistics,
    quantile_summary,
    run_summary,
    select_interval_window_indices,
    temperature_normalization_statistics,
)


ROOT = Path(__file__).resolve().parents[1]


def test_symmetric_condition_view_removes_all_label_specific_metadata():
    native = SimpleNamespace(
        gamemode=0, beatmap_id=123, difficulty=6.2, mapper_id=44, year=2025,
        hitsounded=True, hp_drain_rate=6.0, circle_size=4.0,
        overall_difficulty=8.0, approach_rate=9.0, slider_multiplier=1.9,
        slider_tick_rate=2.0, keycount=7, hold_note_ratio=0.5,
        scroll_speed_ratio=1.2, descriptors=["tech"], negative_descriptors=["easy"],
    )
    stripped, audit = apply_condition_view(native, "symmetric_stripped_v1")
    assert stripped is not native
    assert stripped.gamemode == 0
    assert stripped.beatmap_id is None
    assert stripped.mapper_id is None
    assert stripped.difficulty is None
    assert stripped.descriptors is None
    assert stripped.slider_multiplier == 1.4
    assert audit["label_symmetric"] is True
    assert audit["deployment_allowed"] is True


def test_local_checkpoint_subfolder_compat_normalizes_only_resolved_paths():
    local_checkpoint = Path("snapshot") / "gamemode=0"
    responses = iter(
        [
            (local_checkpoint, None),
            (local_checkpoint, "gamemode=0"),
            ("remote/model", None),
        ]
    )
    module = SimpleNamespace(
        resolve_model_checkpoint_path=lambda *args, **kwargs: next(responses)
    )

    assert whitebox_module._install_local_checkpoint_subfolder_compat(module) is True
    assert module.resolve_model_checkpoint_path("unused") == (local_checkpoint, "")
    assert module.resolve_model_checkpoint_path("unused") == (
        local_checkpoint,
        "gamemode=0",
    )
    with pytest.raises(RuntimeError, match="concrete local Path"):
        module.resolve_model_checkpoint_path("unused")
    assert whitebox_module._install_local_checkpoint_subfolder_compat(module) is False


def test_quantile_summary_uses_linear_quantiles_and_population_std():
    result = quantile_summary([0, 10, None, float("nan")])
    assert result["count"] == 2
    assert result["mean"] == pytest.approx(5)
    assert result["std_population"] == pytest.approx(5)
    assert result["p25"] == pytest.approx(2.5)
    assert result["p50"] == pytest.approx(5)
    assert result["p95"] == pytest.approx(9.5)


def test_run_summary_reports_boundaries_and_longest_runs():
    result = run_summary([False, True, True, False, True, True, True, False])
    assert result["observations"] == 8
    assert result["positives"] == 5
    assert result["run_count"] == 2
    assert result["longest_run"] == 3
    assert result["mean_run_length"] == pytest.approx(2.5)
    assert result["longest_runs"][0] == {"start_index": 4, "end_index": 6, "length": 3}


def test_nucleus_statistics_matches_transformers_lower_tail_rule():
    # For top_p=.8 the .05 and .13 lower tail is removable (mass .18),
    # leaving only the .82 token.  This exercises the <= 1-top_p rule.
    high = nucleus_statistics([0.82, 0.13, 0.05], 0, top_p=0.8)
    low = nucleus_statistics([0.82, 0.13, 0.05], 1, top_p=0.8)
    assert high["in_nucleus"] is True
    assert low["in_nucleus"] is False
    assert high["nucleus_size"] == 1
    assert high["nucleus_mass"] == pytest.approx(0.82)
    assert high["lower_tail_removed_mass"] == pytest.approx(0.18)
    assert low["target_cumulative_mass_before"] == pytest.approx(0.82)


def test_distribution_metrics_exact_curvature_for_binary_distribution():
    logits = [math.log(0.75), math.log(0.25)]
    common = distribution_metrics(logits, 0, temperature=1.0, top_p=0.9)
    rare = distribution_metrics(logits, 1, temperature=1.0, top_p=0.9)
    assert common["probability"] == pytest.approx(0.75)
    assert common["nll"] == pytest.approx(-math.log(0.75))
    assert common["rank"] == 1
    assert common["log_rank"] == pytest.approx(0.0)
    assert common["entropy"] == pytest.approx(-0.75 * math.log(0.75) - 0.25 * math.log(0.25))
    assert common["margin"] == pytest.approx(math.log(3))
    assert common["curvature_z"] == pytest.approx(math.sqrt(1 / 3))
    assert rare["curvature_z"] == pytest.approx(-math.sqrt(3))


def test_distribution_metrics_marks_zero_variance_curvature_undefined():
    result = distribution_metrics([0.0, 0.0], 0)
    assert result["probability"] == pytest.approx(0.5)
    assert result["rank"] == 1  # rank counts only strictly greater logits
    assert result["margin"] == pytest.approx(0)
    assert result["curvature_defined"] is False
    assert result["curvature_z"] is None


def test_temperature_normalization_matches_closed_form_and_is_shift_invariant():
    logits = [math.log(0.8), math.log(0.2)]
    expected = math.log(0.85)
    result = temperature_normalization_statistics(logits, 0, temperature=0.5)
    shifted = temperature_normalization_statistics(
        [value + 10_000 for value in logits], 0, temperature=0.5
    )
    neutral = temperature_normalization_statistics(logits, 0, temperature=1.0)
    assert result["target_base_log_probability"] == pytest.approx(math.log(0.8))
    assert result["log_temperature_normalizer"] == pytest.approx(math.log(0.68))
    assert result["temp_test"] == pytest.approx(expected)
    assert shifted["temp_test"] == pytest.approx(result["temp_test"], abs=1e-11)
    assert neutral["log_temperature_normalizer"] == pytest.approx(0.0)
    assert neutral["temp_test"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    "logits,target,temperature,error",
    [
        ([], 0, 0.9, ValueError),
        ([0.0], 1, 0.9, IndexError),
        ([0.0], 0, 0.0, ValueError),
        ([float("nan")], 0, 0.9, ValueError),
        ([float("-inf"), 0.0], 0, 0.9, ValueError),
    ],
)
def test_temperature_normalization_rejects_invalid_inputs(
    logits, target, temperature, error
):
    with pytest.raises(error):
        temperature_normalization_statistics(
            logits, target, temperature=temperature
        )


def _record(window, family, context, in_nucleus, rank, curvature):
    return {
        "window_index": window,
        "family": family,
        "context": context,
        "raw": {
            "probability": 0.2,
            "log_probability": -1.6,
            "nll": 1.6,
            "rank": rank,
            "entropy": 2.0,
            "margin": -0.5,
            "expected_log_probability": -2.0,
            "log_probability_variance": 0.36,
            "curvature_z": 2 / 3,
        },
        "family_conditioned": {
            "probability": 0.5,
            "log_probability": -0.7,
            "nll": 0.7,
            "rank": rank,
            "entropy": 1.0,
            "margin": 0.2,
            "expected_log_probability": -1.0,
            "log_probability_variance": 0.25,
            "curvature_z": curvature,
            "in_nucleus": in_nucleus,
            "nucleus_size": 2,
            "nucleus_mass": 0.95,
            "target_cumulative_mass_before": 0.2,
            "target_cumulative_mass_through": 0.7,
            "lower_tail_removed_mass": 0.05,
        },
        "generation_policy": {
            "probability": 0.55,
            "log_probability": -0.6,
            "nll": 0.6,
            "rank": rank,
            "log_rank": math.log(rank),
            "entropy": 0.9,
            "margin": 0.3,
            "expected_log_probability": -0.9,
            "log_probability_variance": 0.16,
            "curvature_z": 0.75,
            "in_sampling_support": in_nucleus,
            "support_size": 3,
            "support_mass_before_renormalization": 0.92,
            "sample_probability": 0.6 if in_nucleus else 0.0,
            "sample_nll": -math.log(0.6) if in_nucleus else None,
            "target_cumulative_mass_before": 0.2,
            "target_cumulative_mass_through": 0.75,
            "removed_mass": 0.08,
            "top_k": 0,
            "top_p": 0.9,
            "raw_scoring_log_probability": -1.6,
            "expected_raw_scoring_log_probability": -1.9,
            "raw_scoring_log_probability_variance": 0.25,
        },
        "local_normalization": {
            "tau_0_9": {
                "temperature": 0.9,
                "target_base_log_probability": -0.8,
                "log_temperature_normalizer": -0.1,
                "temp_test": 0.25,
            },
            "tau_0_1": {
                "temperature": 0.1,
                "target_base_log_probability": -0.8,
                "log_temperature_normalizer": -7.0,
                "temp_test": 0.2,
            },
        },
    }


def test_detectllm_lrr_is_ratio_of_means_and_rank_one_is_undefined() -> None:
    records = [
        _record(0, "t", "timing", True, 1, 0.2),
        _record(0, "t", "timing", True, 4, 0.3),
    ]
    records[0]["family_conditioned"]["nll"] = 1.0
    records[1]["family_conditioned"]["nll"] = 3.0
    result = aggregate_token_records(records, total_windows=1)
    lrr = result["families"]["t"]["detectllm_lrr"]["family_conditioned"]
    assert lrr["mean_nll"] == pytest.approx(2.0)
    assert lrr["mean_log_rank"] == pytest.approx(math.log(4) / 2)
    assert lrr["value"] == pytest.approx(2.0 / (math.log(4) / 2))

    rank_one = aggregate_token_records([records[0]], total_windows=1)
    undefined = rank_one["overall"]["detectllm_lrr"]["family_conditioned"]
    assert undefined["defined"] is False
    assert undefined["value"] is None
    assert undefined["undefined_reason"] == "all observed tokens have rank 1"


def test_fast_detectgpt_discrepancy_standardizes_after_sequence_sum() -> None:
    records = [
        _record(0, "t", "timing", True, 2, 0.6),
        _record(0, "t", "timing", True, 3, -0.2),
    ]
    records[0]["family_conditioned"].update(
        log_probability=-0.5,
        expected_log_probability=-1.0,
        log_probability_variance=0.25,
    )
    records[1]["family_conditioned"].update(
        log_probability=-2.0,
        expected_log_probability=-1.5,
        log_probability_variance=1.0,
    )
    result = aggregate_token_records(records, total_windows=1)
    statistic = result["overall"]["fast_detectgpt_sequence_discrepancy"][
        "family_conditioned"
    ]
    assert statistic["numerator"] == pytest.approx(0.0)
    assert statistic["variance_sum"] == pytest.approx(1.25)
    assert statistic["value"] == pytest.approx(0.0)


def test_generation_policy_support_and_policy_aware_discrepancy_are_aggregated() -> None:
    records = [
        _record(0, "t", "timing", True, 2, 0.2),
        _record(0, "t", "timing", False, 4, -0.1),
    ]
    result = aggregate_token_records(records, total_windows=1)["overall"]
    policy = result["generation_policy"]
    assert policy["available_token_count"] == 2
    assert policy["sampling_support"]["in_support_fraction"] == pytest.approx(0.5)
    assert policy["runs"]["sampling_support_violations"]["longest_run"] == 1
    discrepancy = result[
        "fast_detectgpt_policy_aware_sequence_discrepancy"
    ]
    assert discrepancy["numerator"] == pytest.approx(0.6)
    assert discrepancy["variance_sum"] == pytest.approx(0.5)
    assert discrepancy["value"] == pytest.approx(0.6 / math.sqrt(0.5))


def test_aggregate_token_records_reports_family_coverage_and_runs():
    records = [
        _record(0, "hitsound", "map", True, 1, 1.2),
        _record(0, "hitsound", "map", False, 2, -0.2),
        _record(1, "pos_x", "map", False, 3, None),
    ]
    result = aggregate_token_records(records, total_windows=2)
    assert result["coverage"] == {"token_count": 3, "total_windows": 2, "windows_with_tokens": 2}
    assert result["families"]["hitsound"]["coverage"]["token_fraction"] == pytest.approx(2 / 3)
    assert result["families"]["hitsound"]["coverage"]["window_fraction"] == pytest.approx(0.5)
    assert result["overall"]["sampling"]["in_nucleus_count"] == 1
    assert result["overall"]["runs"]["top_p_violations"]["longest_run"] == 2
    assert result["overall"]["local_normalization"]["tau_0_9"]["temp_test"]["mean"] == pytest.approx(0.25)


def test_batched_teacher_forcing_preserves_left_padded_prompt_alignment():
    torch = pytest.importorskip("torch")

    class Processor:
        tokenizer = SimpleNamespace(pad_id=0)

        def __init__(self):
            self.batch_sizes = []

        def stack_prompts(self, cond_prompts, _uncond_prompts):
            maximum = max(int(prompt.size(1)) for prompt in cond_prompts)
            padded = [
                torch.nn.functional.pad(prompt, (maximum - int(prompt.size(1)), 0))
                for prompt in cond_prompts
            ]
            return torch.cat(padded, dim=0), None, maximum

        def model_forward(self, kwargs):
            decoder = kwargs["decoder_input_ids"]
            self.batch_sizes.append(int(decoder.size(0)))
            return decoder.unsqueeze(-1).to(torch.float32)

    prompts = [torch.tensor([[11, 12]]), torch.tensor([[21, 22, 23]]), torch.tensor([[31]])]
    processor = Processor()
    outputs = list(
        whitebox_module._batched_teacher_forcing_logits(
            torch,
            processor,
            torch.zeros((3, 2)),
            prompts,
            [None, None, None],
            [
                {"song_position": torch.tensor([[float(index), float(index + 1)]])}
                for index in range(3)
            ],
            batch_size=2,
        )
    )
    assert processor.batch_sizes == [2, 1]
    assert [index for index, _ in outputs] == [0, 1, 2]
    assert [logits.squeeze(-1).tolist() for _, logits in outputs] == [
        [11.0, 12.0],
        [21.0, 22.0, 23.0],
        [31.0],
    ]


def test_generation_policy_replay_applies_monotonic_mask_and_prefix_temperature() -> None:
    torch = pytest.importorskip("torch")
    vendor = ROOT / "vendor" / "Mapperatorinator"
    sys.path.insert(0, str(vendor))
    try:
        from osuT5.osuT5.event import EventType

        class Tokenizer:
            vocab_size_out = 12
            sos_id = 0
            context_sos = {}
            event_start = {
                EventType.TIME_SHIFT: 2,
                EventType.BEAT: 6,
                EventType.MEASURE: 7,
                EventType.TIMING_POINT: 8,
            }
            event_end = {EventType.TIME_SHIFT: 6}

        args = SimpleNamespace(
            train=SimpleNamespace(data=SimpleNamespace(types_first=True)),
            timeshift_bias=0.0,
            temperature=0.9,
            timing_temperature=0.1,
            mania_column_temperature=0.8,
            taiko_hit_temperature=0.8,
        )
        raw = torch.arange(24, dtype=torch.float32).reshape(2, 12)
        prompt = torch.tensor([0, 4, 6, 9, 10], dtype=torch.long)
        replayed = WhiteboxEngine._replay_generation_policy_logits(
            torch,
            SimpleNamespace(lookback_time=0.0),
            Tokenizer(),
            raw,
            prompt,
            3,
            args,
            lookback_active=False,
        )
        assert torch.isneginf(replayed[0, 2:4]).all()
        assert replayed[0, 4:].tolist() == pytest.approx(
            (raw[0, 4:] / 0.1).tolist()
        )
        assert replayed[1, 4:].tolist() == pytest.approx(
            (raw[1, 4:] / 0.9).tolist()
        )
    finally:
        sys.path.remove(str(vendor))


def test_runtime_source_identity_binds_policy_code_and_configs() -> None:
    vendor = ROOT / "vendor" / "Mapperatorinator"
    whitebox_module._RUNTIME_SOURCE_IDENTITY_CACHE.clear()
    identity = whitebox_module._runtime_source_identity(vendor, "v31")
    assert identity["schema_version"] == "osu-ai-detector.whitebox-runtime-source/v1"
    assert identity["git_commit"] == "f345d7dbd5e9fc94741c81e3f08dc2fd0d048a70"
    assert identity["files"]["configs/inference/v31.yaml"]["sha256"]
    assert identity["files"]["osuT5/osuT5/inference/logit_processors.py"][
        "sha256"
    ] == "5d462c32cd3070a94076280facefa9391f7f6c634f573a4316deddaf8d89ce88"
    assert len(identity["identity_sha256"]) == 64


def test_tensor_records_marks_exact_full_vocabulary_sampling_support_violation() -> None:
    torch = pytest.importorskip("torch")
    vendor = ROOT / "vendor" / "Mapperatorinator"
    sys.path.insert(0, str(vendor))
    try:
        from osuT5.osuT5.event import EventType

        class Tokenizer:
            event_start = {EventType.TIME_SHIFT: 0}
            event_end = {EventType.TIME_SHIFT: 4}

            @staticmethod
            def decode(token):
                return SimpleNamespace(type=EventType.TIME_SHIFT, value=int(token))

        engine = WhiteboxEngine(
            WhiteboxOptions(checkpoints=(WhiteboxCheckpoint("v31"),))
        )
        raw = torch.tensor([[4.0, 3.0, 2.0, 1.0]])
        records = engine._tensor_records(
            torch,
            raw,
            torch.tensor([3]),
            Tokenizer(),
            generation_policy_logits=raw / 0.9,
            generation_top_p=0.8,
            generation_top_k=0,
            window_index=0,
            context="map",
            context_order=0,
            prompt_offset=1,
            event_times=[1000.0],
        )
        policy = records[0]["generation_policy"]
        assert policy["in_sampling_support"] is False
        assert policy["sample_probability"] == 0.0
        assert policy["sample_nll"] is None
        assert policy["support_size"] < 4
        assert policy["raw_scoring_log_probability_variance"] >= 0
    finally:
        sys.path.remove(str(vendor))


def test_engine_is_import_safe_and_returns_json_for_missing_inputs(tmp_path):
    options = WhiteboxOptions(
        checkpoints=(WhiteboxCheckpoint("v31"),),
        vendor_root=tmp_path / "missing-vendor",
    )
    engine = WhiteboxEngine(options)
    result = engine.score(tmp_path / "missing.osu", tmp_path / "missing.mp3")
    assert result["status"] == "error"
    assert result["checkpoints"] == []
    json.dumps(result, allow_nan=False)


def test_checkpoint_identity_binds_v32_model_weights_and_tokenizer(tmp_path):
    snapshot = tmp_path / "v32-snapshot"
    snapshot.mkdir()
    (snapshot / "config.json").write_text('{"model":"v32"}', encoding="utf-8")
    (snapshot / "generation_config.json").write_text(
        '{"generation":"v32"}', encoding="utf-8"
    )
    (snapshot / "tokenizer.json").write_text('{"tokenizer":"v32"}', encoding="utf-8")
    (snapshot / "model.safetensors").write_bytes(b"v32-model-weights")
    checkpoint = WhiteboxCheckpoint(
        "v32",
        model_path=str(snapshot),
        logical_repo_id="fixture/v32",
        immutable_revision="1" * 40,
    )
    args = SimpleNamespace(model_path=str(snapshot))
    model = SimpleNamespace(config=SimpleNamespace(_commit_hash="1" * 40))

    whitebox_module._CHECKPOINT_IDENTITY_CACHE.clear()
    first = whitebox_module._checkpoint_identity(checkpoint, args, model)
    assert first["status"] == "ok"
    assert first["checkpoint"] == "v32"
    assert first["source_kind"] == "local_snapshot"
    assert first["repo_id"] == "fixture/v32"
    assert first["resolved_revision"] == "1" * 40
    assert first["resolved_model_weights_sha256"]
    assert first["resolved_tokenizer_sha256"]
    assert first["active_runtime_file_count"] == 4
    assert first["active_runtime_mode"] == 0
    assert first["active_runtime_payload_sha256"]
    assert len(first["identity_sha256"]) == 64

    (snapshot / "README.md").write_text("transport documentation", encoding="utf-8")
    metadata = snapshot / ".cache" / "huggingface" / "download"
    metadata.mkdir(parents=True)
    (metadata / "model.safetensors.metadata").write_text(
        "download metadata", encoding="utf-8"
    )
    other_mode = snapshot / "gamemode=1"
    other_mode.mkdir()
    (other_mode / "model.safetensors").write_bytes(b"unused-other-mode")
    whitebox_module._CHECKPOINT_IDENTITY_CACHE.clear()
    with_unread_files = whitebox_module._checkpoint_identity(
        checkpoint, args, model
    )
    assert with_unread_files["identity_sha256"] == first["identity_sha256"]
    assert (
        with_unread_files["active_runtime_payload_sha256"]
        == first["active_runtime_payload_sha256"]
    )

    (snapshot / "tokenizer.json").write_text('{"tokenizer":"changed"}', encoding="utf-8")
    whitebox_module._CHECKPOINT_IDENTITY_CACHE.clear()
    changed = whitebox_module._checkpoint_identity(checkpoint, args, model)
    assert changed["identity_sha256"] != first["identity_sha256"]
    assert changed["resolved_tokenizer_sha256"] != first["resolved_tokenizer_sha256"]
    assert (
        changed["active_runtime_payload_sha256"]
        != first["active_runtime_payload_sha256"]
    )


def test_checkpoint_identity_survives_hf_cache_to_pinned_local_transport(tmp_path, monkeypatch):
    snapshot = tmp_path / ("2" * 40)
    snapshot.mkdir()
    (snapshot / "tokenizer.json").write_text('{"tokenizer":"same"}', encoding="utf-8")
    (snapshot / "model.safetensors").write_bytes(b"same-model-weights")
    model = SimpleNamespace(config=SimpleNamespace(_commit_hash="2" * 40))

    class FakeHub:
        @staticmethod
        def snapshot_download(**_kwargs):
            return str(snapshot)

    monkeypatch.setitem(sys.modules, "huggingface_hub", FakeHub)
    whitebox_module._CHECKPOINT_IDENTITY_CACHE.clear()
    remote = whitebox_module._checkpoint_identity(
        WhiteboxCheckpoint("v32", logical_repo_id="fixture/v32"),
        SimpleNamespace(model_path="fixture/v32"),
        model,
    )
    local = whitebox_module._checkpoint_identity(
        WhiteboxCheckpoint(
            "v32",
            model_path=str(snapshot),
            logical_repo_id="fixture/v32",
            immutable_revision="2" * 40,
        ),
        SimpleNamespace(model_path=str(snapshot)),
        model,
    )

    assert remote["source_kind"] == "huggingface_cache_snapshot"
    assert local["source_kind"] == "local_snapshot"
    assert remote["identity_sha256"] == local["identity_sha256"]


def test_checkpoint_identity_hashes_only_the_loaded_gamemode_payload(tmp_path):
    snapshot = tmp_path / "multimode"
    snapshot.mkdir()
    for name in (
        "config.json",
        "generation_config.json",
        "model.safetensors",
        "tokenizer.json",
    ):
        (snapshot / name).write_bytes(f"unused-root:{name}".encode())
    active = snapshot / "gamemode=0"
    active.mkdir()
    for name in (
        "config.json",
        "generation_config.json",
        "model.safetensors",
        "tokenizer.json",
    ):
        (active / name).write_bytes(f"standard:{name}".encode())
    other = snapshot / "gamemode=1"
    other.mkdir()
    (other / "model.safetensors").write_bytes(b"unused-other-mode")

    checkpoint = WhiteboxCheckpoint(
        "v32-mini",
        model_path=str(snapshot),
        logical_repo_id="fixture/v32-mini",
        immutable_revision="3" * 40,
    )
    identity = whitebox_module._checkpoint_identity(
        checkpoint,
        SimpleNamespace(model_path=str(snapshot)),
        SimpleNamespace(config=SimpleNamespace(_commit_hash="3" * 40)),
        mode=0,
    )

    assert identity["active_runtime_subfolder"] == "gamemode=0"
    assert identity["snapshot_file_count"] == 4
    assert identity["active_runtime_file_count"] == 4
    assert set(identity["active_runtime_files"]) == {
        "config.json",
        "generation_config.json",
        "model.safetensors",
        "tokenizer.json",
    }
    assert identity["active_runtime_files"]["model.safetensors"]["sha256"] == (
        hashlib.sha256(b"standard:model.safetensors").hexdigest()
    )


def test_options_validate_disjoint_interval_syntax():
    options = WhiteboxOptions(
        checkpoints=(WhiteboxCheckpoint("v31"),),
        intervals_ms=((0, 10_000), (40_000, 50_000)),
    )
    assert options.intervals_ms[1] == (40_000, 50_000)
    with pytest.raises(ValueError):
        WhiteboxOptions(
            checkpoints=(WhiteboxCheckpoint("v31"),),
            intervals_ms=((10_000, 10_000),),
        )
    with pytest.raises(ValueError):
        WhiteboxOptions(
            checkpoints=(WhiteboxCheckpoint("v31"),),
            windows_per_interval=1,
        )


def test_interval_window_sampling_selects_centres_and_deduplicates_overlap():
    times = [0, 1_000, 2_000, 3_000, 4_000, 5_000, 6_000]
    # Four-second contexts overlap both proposals.  The closest context start
    # to each target centre is selected, and the shared choice is not repeated.
    selected = select_interval_window_indices(
        times,
        4_000,
        ((2_000, 6_000), (4_000, 8_000)),
        1,
    )
    assert selected == (2, 4)


def test_interval_window_sampling_requires_actual_overlap():
    selected = select_interval_window_indices([0, 10_000], 2_000, ((4_000, 6_000),), 1)
    assert selected == ()
