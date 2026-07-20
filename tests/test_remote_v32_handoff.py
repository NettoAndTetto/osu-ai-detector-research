from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "scripts" / "remote_v32_worker.sh"
WRAPPER = ROOT / "scripts" / "remote_v32.ps1"
INPUT = ROOT / "artifacts" / "colab" / "v32-pre-halfstep-input.zip"
NOTEBOOK = ROOT / "notebooks" / "v32_pre_halfstep_colab.ipynb"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _shell_constant(name: str) -> str:
    text = WORKER.read_text(encoding="utf-8")
    match = re.search(rf'^{re.escape(name)}="([0-9a-f]+)"$', text, re.MULTILINE)
    assert match is not None
    return match.group(1)


def test_remote_controller_is_pinned_to_the_actual_audited_payloads() -> None:
    assert _shell_constant("EXPECTED_INPUT_SHA") == _sha256(INPUT)
    assert _shell_constant("EXPECTED_NOTEBOOK_SHA") == _sha256(NOTEBOOK)
    sidecar = INPUT.with_suffix(INPUT.suffix + ".sha256").read_text(encoding="utf-8").split()[0]
    assert sidecar == _sha256(INPUT)


def test_remote_controller_keeps_the_canonical_bf16_gates_and_is_non_destructive() -> None:
    shell = WORKER.read_text(encoding="utf-8")
    for evidence in (
        'torch.__version__ != "2.9.1+cu128"',
        'torch.version.cuda != "12.8"',
        'including_emulation=False',
        'capability != (8, 9)',
        '"4090" not in name',
        'tuple(map(int, match.groups())) < (570, 26)',
        'importlib.util.find_spec("flash_attn")',
        'OSU_AI_GPU_INDEX',
        'remote_environment_lock.json',
        'MIGRATABLE_EMPTY_INPUT_SHA',
        'osu-ai-detector.remote-environment-lock/v3',
        '973afd24965f72e36ca33b3055d56a652f456b4d',
        'e6a2b489da1b5aed65a8eb8d1e7466fa867ad5643a8bc138ba708bd56b2875c4',
        'e37978b90ca9030d5170a5c07aadb050351a65bb',
        'a153c53883a6799b6f056b4a8d1a515c9926d03994682ba88a7616618d7da0c1',
        'HF_HUB_OFFLINE=1',
        'TRANSFORMERS_OFFLINE=1',
        'migration-history',
        'find "$OUTPUT_ROOT" -type f',
        'verify_colab_generation_bundle.py',
        'patch_notebook',
        "'remote_environment_lock'",
        '"$PYTHON" -m pip check',
        '"ipython==8.30.0"',
        'flock -n',
    ):
        assert evidence in shell
    assert "rm -rf" not in shell
    assert "precision fp16" not in shell.casefold()
    assert "precision amp" not in shell.casefold()


def test_local_wrapper_exposes_only_the_registered_remote_workflow() -> None:
    wrapper = WRAPPER.read_text(encoding="utf-8")
    assert "'Prepare', 'Preflight', 'Start', 'Status', 'Logs', 'ExportAttrition', 'Fetch'" in wrapper
    assert "ExpectedInputSha = '1c09175686fd5900bef9dbcc817f9f5200249a279ff177e466965e4969281ee5'" in wrapper
    assert "--registered-attrition" in wrapper
    assert "Do not manually extract the result archive" in wrapper


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash is unavailable on this host")
def test_remote_worker_has_valid_bash_syntax() -> None:
    completed = subprocess.run(
        ["bash", "-n", "scripts/remote_v32_worker.sh"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
