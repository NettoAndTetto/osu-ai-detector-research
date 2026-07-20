from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_production_freeze_covers_transitive_local_integrity_modules() -> None:
    script = (ROOT / "scripts" / "create_remote_production_freeze.sh").read_text(
        encoding="utf-8"
    )
    required = {
        "registered_attrition_registry": "src/osu_ai_detector/registered_attrition.py",
        "generation_provenance_engine": "src/osu_ai_detector/generation_provenance.py",
        "human_stress_integrity_engine": "src/osu_ai_detector/human_stress_integrity.py",
    }
    for role, path in required.items():
        assert f'[{role}]="{path}"' in script
    assert "--whitebox-checkpoint-workers 5" in script
    assert "--whitebox-sample-shards-per-checkpoint 8" in script
    assert '[final_evaluator]="scripts/evaluate_frozen_system.py"' in script
    assert '[final_package_manifest_builder]="scripts/build_final_evaluation_package_manifest.py"' in script


def test_remote_final_worker_keeps_build_authorize_evaluate_order() -> None:
    script = (ROOT / "scripts" / "remote_final_evaluation_worker.sh").read_text(
        encoding="utf-8"
    )
    assert 'ACK="I AUTHORIZE ONE-SHOT FINAL HUMAN EVALUATION"' in script
    build = script.index("scripts/build_final_test_audio_corpus.py")
    authorize = script.index("scripts/evaluate_frozen_system.py authorize")
    evaluate = script.index("scripts/evaluate_frozen_system.py run")
    assert build < authorize < evaluate


def test_remote_final_worker_packages_only_current_delivery_artifacts() -> None:
    script = (ROOT / "scripts" / "remote_final_evaluation_worker.sh").read_text(
        encoding="utf-8"
    )
    package = script.split("phase=package", 1)[1]
    assert "build_final_evaluation_package_manifest.py" in package
    assert 'claim="artifacts/.evaluation_claims/${payload_sha}.final-evaluation.claim.json"' in package
    assert "artifacts/final_evaluation/evaluation_summary.json" in package
    assert "artifacts/final_evaluation/completion.seal.json" in package
    assert "final-evaluation/final-evaluation-results.manifest.json" in package
    assert "    artifacts/final_evaluation " not in package
    assert "    artifacts/.evaluation_claims " not in package
    assert ".checkpoints" not in package


def test_final_recovery_quarantines_mutable_outputs_and_uses_explicit_source_roles() -> None:
    script = (ROOT / "scripts" / "recover_final_after_whitebox_protocol_fix.sh").read_text(
        encoding="utf-8"
    )
    assert "OSU_FINAL_RECOVERY_ALLOWED_SOURCE_ROLES" in script
    assert '[[ "$(basename "$candidate")" == .checkpoints ]] && continue' in script
    assert 'mv "$candidate" "$quarantine/output/"' in script
    assert '"$FINAL_MANIFEST.seal.json"' in script
    assert 'source_roles+=(--allow-source-role "$role")' in script


def test_cheap_fusion_resume_does_not_retrain_base_estimators() -> None:
    script = (ROOT / "scripts" / "resume_remote_cheap_fusion.sh").read_text(
        encoding="utf-8"
    )
    assert "train_fusion_detector.py" in script
    assert "calibrate_fusion_detector.py" in script
    assert "train_content_detector.py" not in script
    assert "train_forensic_detector.py" not in script
    assert "content_training_report.json" in script
    assert "forensic_calibration_report.json" in script


def test_whitebox_worker_parallelizes_deterministic_sample_shards_safely() -> None:
    script = (ROOT / "scripts" / "remote_whitebox_worker.sh").read_text(
        encoding="utf-8"
    )
    assert 'OSU_WHITEBOX_PARALLEL_CHECKPOINTS:-8' in script
    assert '[[ ! "$MAX_PARALLEL_CHECKPOINTS" =~ ^[1-8]$ ]]' in script
    assert "export OMP_NUM_THREADS=1" in script
    assert "export MKL_NUM_THREADS=1" in script
    assert "export OPENBLAS_NUM_THREADS=1" in script
    assert "export MALLOC_ARENA_MAX=2" in script
    assert "OSU_WHITEBOX_MIN_AVAILABLE_KIB:-16777216" in script
    assert "OSU_WHITEBOX_MAX_GROUP_RSS_KIB:-29360128" in script
    assert "OSU_WHITEBOX_PER_WORKER_BUDGET_KIB:-3145728" in script
    assert "initial_parallel_limit" in script
    assert "resource-pressure" in script
    assert "resource-recovery:limit=" in script
    assert "process_tree_snapshot" in script
    assert "signal_process_tree" in script
    assert "if (selected[item] && item in rss)" in script
    assert "nproc --all" in script
    assert "tr -d '[:space:]'" in script
    assert "MAX_ATTEMPTS" in script
    assert "scheduler_status.tsv" in script
    assert "nice -n 5" in script
    assert 'v31) shard_count=6' in script
    assert 'calibration:*) shard_count=4' in script
    assert 'shard_count=4' in script
    assert '"$WORKSPACE/scripts/merge_whitebox_shards.py"' in script
    assert '--resume-from-output "$baseline"' in script
    assert "canonical_complete" in script
    assert "preflight_whitebox_pipeline.py" in script
    assert "run_logged_with_retries" in script
    assert "OSU_WHITEBOX_MAX_STALL_SECONDS:-2700" in script
    assert 'for checkpoint in "${checkpoints[@]}"' in script
    assert "write_status complete" in script
    assert "finished_run_id.txt" in script
    assert "worker_heartbeat_epoch.txt" in script
    assert "stage_history.tsv" in script
    assert "phase_started_epoch.txt" in script
    assert script.index('mv "$STATE/finished_utc.txt.tmp.$$"') < script.index(
        "write_status complete"
    )
    assert 'wait "$pid"' in script
    assert 'run_extraction_split development' in script
    assert 'run_extraction_split calibration' in script
    assert '--max-memory-gib 28' in script
    assert 'phase="calibration:freeze-inputs"' in script
    assert 'chmod 0444 "$canonical" "$canonical.meta.json"' in script


def test_whitebox_calibrator_compacts_rows_before_corpus_aggregation() -> None:
    script = (ROOT / "scripts" / "calibrate_whitebox_detector.py").read_text(
        encoding="utf-8"
    )
    assert "zlib.compress(" in script
    assert "zlib.decompress(payload)" in script
    assert "by_sample.pop(sample_id)" in script
    assert 'resource.setrlimit(resource.RLIMIT_AS, (limit, limit))' in script


def test_remote_start_has_fresh_status_handshake_and_duplicate_guards() -> None:
    script = (ROOT / "scripts" / "start_remote_whitebox_safe.sh").read_text(
        encoding="utf-8"
    )
    assert "launcher.lock" in script
    assert 'write_atomic "$EXTRACTIONS/worker_status.txt" starting' in script
    assert 'write_atomic "$MODEL_STATE/package_status.txt" starting' in script
    assert 'kill -0 "$worker_pid"' in script
    assert "OSU_WHITEBOX_RUN_ID" in script
    assert 'write_atomic "$EXTRACTIONS/worker_pid.txt"' in script
    assert "packager failed startup handshake" in script
    assert 'worker_status" == starting' in script
    assert "package_remote_model_results.sh" in script
    assert 'OSU_WHITEBOX_SKIP_TO_CALIBRATION="${OSU_WHITEBOX_SKIP_TO_CALIBRATION:-0}"' in script
    assert script.count('8>&- &') == 2


def test_whitebox_worker_can_resume_after_atomically_promoted_head() -> None:
    script = (ROOT / "scripts" / "remote_whitebox_worker.sh").read_text(
        encoding="utf-8"
    )
    assert 'SKIP_TO_CALIBRATION="${OSU_WHITEBOX_SKIP_TO_CALIBRATION:-0}"' in script
    assert 'if [[ "$SKIP_TO_CALIBRATION" == 1 ]]' in script
    assert 'phase="promoted-whitebox-head"' in script
    assert '[[ -s "$WORKSPACE/src/osu_ai_detector/models/whitebox_logistic_v1.json" ]]' in script
    assert '[[ -s "$WORKSPACE/artifacts/whitebox_training_report.json" ]]' in script
    assert script.index('phase="promoted-whitebox-head"') < script.index(
        'phase="calibration:sharded"'
    )


def test_model_packager_is_locked_and_publishes_atomically_verified_archive() -> None:
    script = (ROOT / "scripts" / "package_remote_model_results.sh").read_text(
        encoding="utf-8"
    )
    assert "package.lock" in script
    assert "write_model_package_manifest.py" in script
    assert 'tar -tzf "$temporary_archive"' in script
    assert 'mv "$temporary_archive" "$ARCHIVE"' in script
    assert '&& -f "$WHITEBOX_FINISHED"' in script
    assert 'finished_run_id" == "$RUN_ID"' in script
    assert "worker-disappeared" in script
    assert "OSU_WHITEBOX_PACKAGE_POLL_SECONDS" in script
    assert "package_stage_history.tsv" in script
    assert "write_status complete" in script


def test_preflight_executes_real_isolated_merge_entrypoint() -> None:
    script = (ROOT / "scripts" / "preflight_whitebox_pipeline.py").read_text(
        encoding="utf-8"
    )
    assert '"-I"' in script
    assert '"merge_whitebox_shards.py"' in script
    assert "real_isolated_merge_executed" in script
    assert "TemporaryDirectory" in script
    assert '"verified_whitebox_launch.sh"' in script


def test_verified_launcher_gates_both_production_entrypoints() -> None:
    script = (ROOT / "scripts" / "verified_whitebox_launch.sh").read_text(
        encoding="utf-8"
    )
    assert "bash -n" in script
    assert "preflight_whitebox_pipeline.py" in script
    assert 'exec "$WORKSPACE/scripts/start_remote_whitebox_safe.sh"' in script
    assert 'exec "$WORKSPACE/scripts/resume_whitebox_after_shard_merge.sh"' in script
