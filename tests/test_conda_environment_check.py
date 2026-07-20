from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check_conda_environment.py"


def _load_checker():
    spec = importlib.util.spec_from_file_location("conda_environment_check_for_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_committed_lock_files_are_exact_and_slider_is_commit_pinned() -> None:
    checker = _load_checker()
    versions, commits, errors = checker._parse_locks(
        (ROOT / "requirements-conda-web.txt", ROOT / "requirements-generation.txt")
    )

    assert errors == []
    assert versions["torch"] == "2.9.1+cu128"
    assert versions["fastapi"] == "0.139.0"
    assert commits == {"slider": "ea28c484a0a542d6e094e25aa02e1529ff2c8313"}


def test_lock_parser_rejects_ranges_and_uncommitted_vcs(tmp_path: Path) -> None:
    checker = _load_checker()
    lock = tmp_path / "bad.txt"
    lock.write_text(
        "fastapi>=0.115\nslider @ git+https://example.invalid/slider.git@main\n",
        encoding="utf-8",
    )

    versions, commits, errors = checker._parse_locks((lock,))

    assert versions == {}
    assert commits == {}
    assert len(errors) == 2
    assert all("non-reproducible requirement" in error for error in errors)


def test_path_containment_does_not_accept_sibling_prefixes(tmp_path: Path) -> None:
    checker = _load_checker()
    prefix = tmp_path / ".conda"
    inside = prefix / "Lib" / "site-packages"
    sibling = tmp_path / ".conda-evil" / "Lib" / "site-packages"

    assert checker._is_within(inside.resolve(), prefix.resolve())
    assert not checker._is_within(sibling.resolve(), prefix.resolve())
