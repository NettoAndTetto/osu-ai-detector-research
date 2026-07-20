from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "run_offline_generation_queue.ps1"
POWERSHELL = shutil.which("powershell") or shutil.which("pwsh")


def _run(*arguments: str) -> subprocess.CompletedProcess[str]:
    if POWERSHELL is None:
        pytest.skip("PowerShell is required to exercise the offline GPU handoff runner")
    shell_name = Path(POWERSHELL).name.casefold()
    command = [POWERSHELL, "-NoProfile"]
    if shell_name == "powershell.exe" or shell_name == "powershell":
        command.extend(["-ExecutionPolicy", "Bypass"])
    command.extend(["-File", str(RUNNER), *arguments])
    return subprocess.run(
        command,
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )


def _plan(stage: str) -> dict[str, object]:
    result = _run("-Stage", stage, "-Plan")
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_runner_lists_only_one_stage_at_a_time() -> None:
    result = _run("-ListStages")
    assert result.returncode == 0, result.stderr
    for stage in ("audit", "v32-pre-halfstep", "v32-current", "v32-mini-current"):
        assert stage in result.stdout
    assert "all-base" not in result.stdout
    assert "LoRA" not in result.stdout


@pytest.mark.parametrize(
    ("stage", "config", "source_revision", "generator_commit", "model_revision", "output", "manifest"),
    [
        (
            "v32-pre-halfstep",
            "v32",
            "pre-halfstep",
            "34825ca60f2eba48b7a22ab7ce443c75abe3c22f",
            "74f22583400d259bf424819e11027c17933efe54",
            r"data\paired_v3\generated\v32-pre-halfstep",
            r"data\manifests\paired_v3_v32-pre-halfstep_generation.json",
        ),
        (
            "v32-current",
            "v32",
            "current",
            "f345d7dbd5e9fc94741c81e3f08dc2fd0d048a70",
            "74f22583400d259bf424819e11027c17933efe54",
            r"data\paired_v3\generated\v32-current",
            r"data\manifests\paired_v3_v32-current_generation.json",
        ),
        (
            "v32-mini-current",
            "v32-mini",
            "current",
            "f345d7dbd5e9fc94741c81e3f08dc2fd0d048a70",
            "7807f0dc70cab671be012e1f5ddf945b0b8b7278",
            r"data\paired_v3\generated\v32-mini-current",
            r"data\manifests\paired_v3_v32-mini-current_generation.json",
        ),
    ],
)
def test_generation_stage_contract_is_fully_pinned(
    stage: str,
    config: str,
    source_revision: str,
    generator_commit: str,
    model_revision: str,
    output: str,
    manifest: str,
) -> None:
    plan = _plan(stage)
    assert plan["stage"] == stage
    assert plan["one_stage_only"] is True
    assert plan["config"] == config
    assert plan["source_revision"] == source_revision
    assert plan["generator_commit"] == generator_commit
    assert plan["model_revision"] == model_revision
    assert plan["seeds"] == [101, 202, 303]
    assert plan["difficulties"] == [2.8, 4.2, 5.6]
    assert plan["expected_source_sets"] == 40
    assert plan["expected_records"] == 120
    assert str(plan["output_directory"]).endswith(output)
    assert str(plan["manifest"]).endswith(manifest)

    arguments = list(plan["arguments"])
    assert arguments[0] == "-I"
    assert arguments[arguments.index("--config") + 1] == config
    assert arguments[arguments.index("--source-revision") + 1] == source_revision
    assert arguments[arguments.index("--seeds") + 1] == "101,202,303"
    assert arguments[arguments.index("--difficulties") + 1] == "2.8,4.2,5.6"
    assert arguments[arguments.index("--duration-ms") + 1] == "45000"
    assert arguments[arguments.index("--precision") + 1] == "bf16"
    assert arguments[arguments.index("--expected-model-revision") + 1] == model_revision
    assert "--lora-path" not in arguments
    assert "--preregistration-manifest" not in arguments


def test_audit_plan_is_gpu_free_and_covers_both_locked_manifests() -> None:
    plan = _plan("audit")
    assert plan["gpu_work"] is False
    assert plan["expected_records"] == 240
    assert len(plan["locked_manifests"]) == 2
    assert any("v30-2025-08-27" in path for path in plan["locked_manifests"])
    assert any("v31-2025-10-31" in path for path in plan["locked_manifests"])


def test_invalid_multi_stage_selector_is_rejected() -> None:
    result = _run("-Stage", "all", "-Plan")
    assert result.returncode != 0


def test_runner_has_fail_closed_preflight_and_byte_audit_guards() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    for required in (
        "Assert-NoConcurrentGeneration",
        "Assert-GpuIdle",
        "Assert-CondaAndCuda",
        "Assert-GeneratorSource",
        "Assert-ModelSnapshot",
        "Get-FileHash",
        "output SHA-256 mismatch",
        "This runner stops here by design",
        "PreflightOnly",
    ):
        assert required in source
    assert "Start-Job" not in source
    assert "ForEach-Object -Parallel" not in source

