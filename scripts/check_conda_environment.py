"""Fail-closed audit for the project's local Conda prefixes.

This file intentionally uses only the Python standard library.  It must be able
to diagnose an environment before importing torch, FastAPI, or project code.
Run it with the target prefix's Python and ``-I`` (isolated mode).
"""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import importlib.util
import json
import os
import re
import shutil
import site
import subprocess
import sys
import sysconfig
import tomllib
from collections import defaultdict
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
WEB_LOCK = ROOT / "requirements-conda-web.txt"
GENERATION_LOCK = ROOT / "requirements-generation.txt"

PROFILE_LOCKS = {
    "map-only": (WEB_LOCK,),
    "generation": (WEB_LOCK, GENERATION_LOCK),
}

PROFILE_CONDA_PINS = {
    "map-only": {
        "python": "3.12.13",
        "pip": "26.1.2",
        "setuptools": "82.0.1",
        "wheel": "0.47.0",
    },
    "generation": {
        "python": "3.12.13",
        "pip": "26.1.2",
        "setuptools": "82.0.1",
        "wheel": "0.47.0",
        "ffmpeg": "6.1.1",
        "git": "2.51.0",
    },
}

PROFILE_MODULES = {
    "map-only": {
        "fastapi": "fastapi",
        "httpx": "httpx",
        "osu-ai-detector": "osu_ai_detector",
        "pytest": "pytest",
        "python-multipart": "multipart",
        "uvicorn": "uvicorn",
    },
    "generation": {
        "accelerate": "accelerate",
        "datasets": "datasets",
        "fastapi": "fastapi",
        "huggingface-hub": "huggingface_hub",
        "hydra-core": "hydra",
        "nnAudio": "nnAudio",
        "numpy": "numpy",
        "osu-ai-detector": "osu_ai_detector",
        "pandas": "pandas",
        "peft": "peft",
        "pyarrow": "pyarrow",
        "PyYAML": "yaml",
        "rosu-pp-py": "rosu_pp_py",
        "scikit-learn": "sklearn",
        "scipy": "scipy",
        "slider": "slider",
        "torch": "torch",
        "torchaudio": "torchaudio",
        "transformers": "transformers",
        "uvicorn": "uvicorn",
        "wandb": "wandb",
    },
}

_CANONICAL_RE = re.compile(r"[-_.]+")
_EXACT_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^]]+\])?==(?P<version>[^\s;]+)$"
)
_DIRECT_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s+@\s+git\+[^\s]+@(?P<commit>[0-9a-fA-F]{40})$"
)


def _canonical(name: str) -> str:
    return _CANONICAL_RE.sub("-", name).lower()


def _resolved(path: str | os.PathLike[str]) -> Path:
    return Path(path).expanduser().resolve(strict=False)


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _iter_requirement_lines(path: Path, seen: set[Path] | None = None) -> Iterable[tuple[Path, int, str]]:
    seen = seen or set()
    path = path.resolve()
    if path in seen:
        raise ValueError(f"recursive requirements include: {path}")
    seen.add(path)
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.split(" #", 1)[0].strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("--"):
            if line == "--extra-index-url https://download.pytorch.org/whl/cu128":
                continue
            yield path, number, line
            continue
        if line.startswith(("-r ", "--requirement ")):
            nested = line.split(maxsplit=1)[1]
            yield from _iter_requirement_lines(path.parent / nested, seen)
            continue
        yield path, number, line


def _parse_locks(paths: Iterable[Path]) -> tuple[dict[str, str], dict[str, str], list[str]]:
    versions: dict[str, str] = {}
    commits: dict[str, str] = {}
    errors: list[str] = []
    for lock in paths:
        if not lock.is_file():
            errors.append(f"lock file is missing: {lock}")
            continue
        try:
            lines = list(_iter_requirement_lines(lock))
        except (OSError, ValueError) as exc:
            errors.append(f"cannot read lock file {lock}: {exc}")
            continue
        for source, number, line in lines:
            exact = _EXACT_RE.fullmatch(line)
            direct = _DIRECT_RE.fullmatch(line)
            if exact:
                name = _canonical(exact.group("name"))
                version = exact.group("version")
                if name in versions and versions[name] != version:
                    errors.append(
                        f"conflicting pins for {name}: {versions[name]} and {version} "
                        f"({source.name}:{number})"
                    )
                versions[name] = version
            elif direct:
                name = _canonical(direct.group("name"))
                commits[name] = direct.group("commit").lower()
            else:
                errors.append(
                    f"non-reproducible requirement (exact == or 40-character VCS commit required): "
                    f"{source.name}:{number}: {line}"
                )
    return versions, commits, errors


def _distribution_root(dist: metadata.Distribution) -> Path:
    return _resolved(dist.locate_file(""))


def _module_locations(module_name: str) -> list[Path]:
    spec = importlib.util.find_spec(module_name)
    if spec is None:
        return []
    locations: list[Path] = []
    if spec.origin and spec.origin not in {"built-in", "frozen"}:
        locations.append(_resolved(spec.origin))
    if spec.submodule_search_locations:
        locations.extend(_resolved(item) for item in spec.submodule_search_locations)
    return list(dict.fromkeys(locations))


def _direct_url(dist: metadata.Distribution) -> dict[str, object] | None:
    raw = dist.read_text("direct_url.json")
    if not raw:
        return None
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _project_version() -> str:
    with (ROOT / "pyproject.toml").open("rb") as handle:
        value = tomllib.load(handle)["project"]["version"]
    return str(value)


def _allowed_location(path: Path, prefix: Path, project_src: Path) -> bool:
    return _is_within(path, prefix) or _is_within(path, project_src)


def audit(profile: str, expected_prefix: Path | None, run_pip_check: bool) -> dict[str, object]:
    errors: list[str] = []
    warnings: list[str] = []
    prefix = _resolved(sys.prefix)
    project_src = (ROOT / "src").resolve()
    expected = expected_prefix.resolve() if expected_prefix else None

    if expected is not None and prefix != expected:
        errors.append(f"wrong interpreter prefix: expected {expected}, got {prefix}")
    if not (prefix / "conda-meta").is_dir():
        errors.append(f"sys.prefix is not a Conda prefix (missing conda-meta): {prefix}")
    expected_python = PROFILE_CONDA_PINS[profile]["python"]
    if sys.version.split()[0] != expected_python:
        errors.append(f"Python {expected_python} is required, got {sys.version.split()[0]}")

    conda_records: dict[str, dict[str, object]] = {}
    unexpected_conda_channels: list[str] = []
    for record_path in sorted((prefix / "conda-meta").glob("*.json")):
        try:
            record = json.loads(record_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"cannot read Conda record {record_path.name}: {exc}")
            continue
        name = record.get("name")
        if isinstance(name, str):
            conda_records[_canonical(name)] = record
        url = str(record.get("url") or record.get("channel") or "")
        if url and "repo.anaconda.com/pkgs/" not in url and record.get("schannel") != "defaults":
            unexpected_conda_channels.append(f"{name}: {url}")
    if unexpected_conda_channels:
        errors.append("Conda packages came from undeclared channels: " + "; ".join(unexpected_conda_channels))
    for name, expected_version in PROFILE_CONDA_PINS[profile].items():
        record = conda_records.get(name)
        if record is None:
            errors.append(f"required Conda package is missing: {name}=={expected_version}")
            continue
        actual_version = str(record.get("version"))
        if actual_version != expected_version:
            errors.append(
                f"wrong Conda package version for {name}: expected {expected_version}, got {actual_version}"
            )

    if not sys.flags.isolated or not sys.flags.no_user_site or not sys.flags.safe_path:
        errors.append("Python is not isolated; invoke this checker and the application with python -I")
    if site.ENABLE_USER_SITE is not False:
        errors.append(f"user site is enabled: {site.getusersitepackages()}")
    if os.environ.get("PYTHONNOUSERSITE") != "1":
        errors.append("PYTHONNOUSERSITE must be exactly 1")
    if os.environ.get("PYTHONPATH"):
        warnings.append("PYTHONPATH is set but ignored by -I; launchers should clear it")
    if os.environ.get("PYTHONHOME"):
        warnings.append("PYTHONHOME is set but ignored by -I; launchers should clear it")

    external_sys_path: list[str] = []
    for entry in sys.path:
        if not entry:
            external_sys_path.append("<empty current-working-directory entry>")
            continue
        path = _resolved(entry)
        if not _allowed_location(path, prefix, project_src):
            external_sys_path.append(str(path))
    if external_sys_path:
        errors.append("sys.path escapes the prefix/project source: " + ", ".join(external_sys_path))

    purelib = _resolved(sysconfig.get_path("purelib"))
    pth_rows: list[dict[str, object]] = []
    for pth in sorted(purelib.glob("*.pth")):
        row: dict[str, object] = {"path": str(pth), "external_targets": [], "import_lines": []}
        try:
            lines = pth.read_text(encoding="utf-8-sig").splitlines()
        except (OSError, UnicodeError) as exc:
            errors.append(f"cannot inspect {pth}: {exc}")
            continue
        for raw in lines:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("import "):
                row["import_lines"].append(line)
                continue
            target = _resolved(line if Path(line).is_absolute() else pth.parent / line)
            if not _allowed_location(target, prefix, project_src):
                row["external_targets"].append(str(target))
        if row["external_targets"]:
            errors.append(
                f"{pth.name} injects paths outside the prefix/project source: "
                + ", ".join(row["external_targets"])
            )
        pth_rows.append(row)

    distributions: dict[str, list[metadata.Distribution]] = defaultdict(list)
    external_distributions: list[str] = []
    for dist in metadata.distributions():
        name = dist.metadata.get("Name")
        if not name:
            continue
        canonical = _canonical(name)
        distributions[canonical].append(dist)
        origin = _distribution_root(dist)
        is_editable_project_metadata = canonical == "osu-ai-detector" and _is_within(origin, project_src)
        if not _is_within(origin, prefix) and not is_editable_project_metadata:
            external_distributions.append(f"{name}=={dist.version} from {origin}")
    if external_distributions:
        preview = "; ".join(external_distributions[:12])
        suffix = f"; and {len(external_distributions) - 12} more" if len(external_distributions) > 12 else ""
        errors.append(f"distributions leak from outside the prefix: {preview}{suffix}")

    duplicate_distributions = {}
    for name, values in distributions.items():
        roots = {_distribution_root(dist) for dist in values}
        if len(roots) <= 1:
            continue
        if name == "osu-ai-detector" and all(
            _is_within(root, prefix) or _is_within(root, project_src) for root in roots
        ):
            continue
        duplicate_distributions[name] = [str(root) for root in sorted(roots)]
    if duplicate_distributions:
        errors.append(
            "duplicate distributions occur in multiple roots: "
            + "; ".join(f"{name}: {paths}" for name, paths in list(duplicate_distributions.items())[:8])
        )

    versions, commits, lock_errors = _parse_locks(PROFILE_LOCKS[profile])
    errors.extend(lock_errors)
    versions["osu-ai-detector"] = _project_version()

    checked_versions: dict[str, dict[str, str]] = {}
    for name, expected_version in sorted(versions.items()):
        values = distributions.get(name, [])
        if not values:
            errors.append(f"required distribution is missing: {name}=={expected_version}")
            continue
        dist = values[0]
        checked_versions[name] = {
            "expected": expected_version,
            "actual": dist.version,
            "origin": str(_distribution_root(dist)),
        }
        if dist.version != expected_version:
            errors.append(f"wrong version for {name}: expected {expected_version}, got {dist.version}")

    for name, expected_commit in sorted(commits.items()):
        values = distributions.get(name, [])
        if not values:
            errors.append(f"required VCS distribution is missing: {name}@{expected_commit}")
            continue
        direct = _direct_url(values[0])
        vcs = direct.get("vcs_info") if direct else None
        actual_commit = vcs.get("commit_id") if isinstance(vcs, dict) else None
        if not isinstance(actual_commit, str) or actual_commit.lower() != expected_commit:
            errors.append(
                f"wrong or unverifiable VCS commit for {name}: expected {expected_commit}, "
                f"got {actual_commit!r}"
            )

    project_values = distributions.get("osu-ai-detector", [])
    if project_values:
        direct = _direct_url(project_values[0])
        url = direct.get("url") if direct else None
        editable = (direct.get("dir_info") or {}).get("editable") if direct else None
        expected_url = ROOT.as_uri()
        if url != expected_url or editable is not True:
            errors.append(
                "osu-ai-detector must be an editable install of this checkout: "
                f"expected {expected_url}, got {url!r} (editable={editable!r})"
            )

    module_results: dict[str, list[str]] = {}
    for dist_name, module_name in PROFILE_MODULES[profile].items():
        locations = _module_locations(module_name)
        module_results[module_name] = [str(item) for item in locations]
        if not locations:
            errors.append(f"required import cannot be resolved: {module_name} ({dist_name})")
            continue
        escaped = [item for item in locations if not _allowed_location(item, prefix, project_src)]
        if escaped:
            errors.append(
                f"import {module_name} resolves outside the prefix/project source: "
                + ", ".join(str(item) for item in escaped)
            )

    ffmpeg: str | None = None
    if profile == "generation":
        located = shutil.which("ffmpeg")
        if located is None:
            errors.append("ffmpeg is missing from PATH")
        else:
            ffmpeg_path = _resolved(located)
            ffmpeg = str(ffmpeg_path)
            if not _is_within(ffmpeg_path, prefix):
                errors.append(f"ffmpeg resolves outside the Conda prefix: {ffmpeg_path}")

    pip_check: dict[str, object] | None = None
    if run_pip_check and not errors:
        completed = subprocess.run(
            [sys.executable, "-I", "-m", "pip", "check"],
            check=False,
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONNOUSERSITE": "1", "PYTHONPATH": "", "PYTHONHOME": ""},
        )
        pip_check = {
            "returncode": completed.returncode,
            "stdout": completed.stdout.strip(),
            "stderr": completed.stderr.strip(),
        }
        if completed.returncode != 0:
            errors.append("pip check failed: " + (completed.stdout.strip() or completed.stderr.strip()))

    return {
        "schema": 1,
        "ok": not errors,
        "profile": profile,
        "python": sys.version.split()[0],
        "executable": str(_resolved(sys.executable)),
        "prefix": str(prefix),
        "expected_prefix": str(expected) if expected else None,
        "isolated": bool(sys.flags.isolated),
        "safe_path": bool(sys.flags.safe_path),
        "no_user_site": bool(sys.flags.no_user_site),
        "sys_path": list(sys.path),
        "pth_files": pth_rows,
        "external_distribution_count": len(external_distributions),
        "duplicate_distributions": duplicate_distributions,
        "checked_versions": checked_versions,
        "checked_conda_versions": {
            name: str(conda_records.get(name, {}).get("version"))
            for name in PROFILE_CONDA_PINS[profile]
        },
        "module_locations": module_results,
        "ffmpeg": ffmpeg,
        "pip_check": pip_check,
        "warnings": warnings,
        "errors": errors,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify that a local Conda prefix is isolated, self-contained, and version-locked."
    )
    parser.add_argument("--profile", choices=sorted(PROFILE_LOCKS), required=True)
    parser.add_argument("--expected-prefix", type=Path)
    parser.add_argument("--skip-pip-check", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    return parser


def main() -> int:
    args = _parser().parse_args()
    report = audit(args.profile, args.expected_prefix, not args.skip_pip_check)
    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif report["ok"]:
        print(
            f"Conda environment OK: {report['profile']} | Python {report['python']} | "
            f"{report['prefix']}"
        )
        if report["warnings"]:
            for warning in report["warnings"]:
                print(f"WARNING: {warning}")
    else:
        print(f"Conda environment REJECTED: {report['profile']} | {report['prefix']}", file=sys.stderr)
        for error in report["errors"]:
            print(f"ERROR: {error}", file=sys.stderr)
        print(
            "Rebuild into an empty prefix with scripts/create_conda_environment.ps1; "
            "do not add external site-packages via .pth or PYTHONPATH.",
            file=sys.stderr,
        )
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
