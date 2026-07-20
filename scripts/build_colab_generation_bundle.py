"""Build the audited portable input bundle for V32 Colab generation."""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

# ``python -I`` intentionally removes the script directory from ``sys.path``.
# Re-add only this audited sibling directory so the portable CLI can import its
# shared contract without enabling user-site or arbitrary working-directory code.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from colab_generation_contract import (
    BUNDLE_MANIFEST_FILENAME,
    BUNDLE_SCHEMA,
    CONTRACT_FILENAME,
    CONTRACT_SCHEMA,
    EXPECTED_SET_IDS,
    GENERATION,
    SEED_DIFFICULTIES,
    ContractError,
    json_bytes,
    sha256_bytes,
    sha256_file,
    verify_generator_checkout,
    write_sidecar,
)


V31_MANIFEST = "data/manifests/paired_v3_v31-2025-10-31_generation.json"
V31_MANIFEST_SHA256 = "9a177e0a0ba8cef6d59a77c9394b895e1d749fcd1939f0788643e1f1f145db0d"
SCRIPT_FILES = (
    "scripts/generate_paired_corpus.py",
    "scripts/colab_generation_contract.py",
    "scripts/verify_colab_generation_bundle.py",
    "scripts/export_colab_generation.py",
)


def _load_json(path: Path) -> dict:
    import json
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ContractError(f"Cannot read {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ContractError(f"Expected an object in {path}")
    return value


def _inside(path: Path, root: Path, label: str) -> Path:
    path, root = path.resolve(), root.resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ContractError(f"{label} is outside {root}: {path}") from exc
    return path


def _verified_sources(project: Path) -> tuple[list[dict], list[tuple[str, Path]], list[dict]]:
    manifest_path = project / V31_MANIFEST
    if sha256_file(manifest_path) != V31_MANIFEST_SHA256:
        raise ContractError("The V31 provenance manifest differs from the audited 120-record manifest")
    manifest = _load_json(manifest_path)
    expected_top = {
        "schema_version": 2, "generator_commit": "f80b23481c8dc20b44fff9e487f1e933e26b06e9",
        "source_revision": "2025-10-31", "config": "v31", "corpus_variant": "v31-2025-10-31",
        "model_path": "OliBomby/Mapperatorinator-v31",
        "model_revision": "12772791b862b97a11153aa766b2481afa5dda11", "split": "train",
        "duration_ms": 45000, "precision": "bf16",
    }
    for field, expected in expected_top.items():
        if manifest.get(field) != expected:
            raise ContractError(f"V31 manifest {field} differs from the audited contract")
    records = manifest.get("records")
    if not isinstance(records, list) or len(records) != 120:
        raise ContractError("The audited V31 manifest must contain exactly 120 records")
    expected_keys = {(set_id, seed) for set_id in EXPECTED_SET_IDS for seed, _ in SEED_DIFFICULTIES}
    source_root = (project / GENERATION["source_root"]).resolve()
    by_set: dict[int, dict] = {}
    seen: set[tuple[int, int]] = set()
    digest_cache: dict[Path, str] = {}
    for record in records:
        if record.get("status") not in {"generated", "cached"}:
            raise ContractError("The V31 provenance manifest contains a failed record")
        key = (int(record["set_id"]), int(record["seed"]))
        if key not in expected_keys or key in seen:
            raise ContractError(f"Unexpected or duplicate V31 record {key}")
        seen.add(key)
        reference = _inside(Path(record["reference"]), source_root, "V31 reference")
        audio = _inside(Path(record["audio"]), source_root, "V31 audio")
        output = _inside(Path(record["output"]), project, "V31 output")
        for path, field in ((reference, "reference_sha256"), (audio, "audio_sha256"), (output, "output_sha256")):
            if not path.is_file():
                raise ContractError(f"Audited V31 file is missing: {path}")
            if path not in digest_cache:
                digest_cache[path] = sha256_file(path)
            if digest_cache[path] != record.get(field):
                raise ContractError(f"Audited V31 hash mismatch: {path}")
        source_item = {
            "set_id": key[0],
            "reference": reference.relative_to(project).as_posix(),
            "reference_sha256": record["reference_sha256"],
            "audio": audio.relative_to(project).as_posix(),
            "audio_sha256": record["audio_sha256"],
            "range_ms": record["range_ms"],
        }
        previous = by_set.setdefault(key[0], source_item)
        if previous != source_item:
            raise ContractError(f"V31 records disagree about source identity for set {key[0]}")
    if seen != expected_keys:
        raise ContractError("The V31 provenance manifest is incomplete")

    payload: dict[str, Path] = {}
    for set_id in EXPECTED_SET_IDS:
        set_dir = source_root / str(set_id)
        charts = sorted(set_dir.glob("*.osu"), key=lambda p: p.name)
        if not charts:
            raise ContractError(f"No .osu candidates for source set {set_id}")
        for path in charts:
            payload[path.relative_to(project).as_posix()] = path
        audio = project / by_set[set_id]["audio"]
        payload[audio.relative_to(project).as_posix()] = audio
    if sum(path.suffix.casefold() == ".osu" for path in payload.values()) != 130:
        raise ContractError("Expected exactly 130 .osu candidates in the audited source corpus")
    inventory = []
    for rel, path in sorted(payload.items()):
        if path not in digest_cache:
            digest_cache[path] = sha256_file(path)
        inventory.append({"path": rel, "size": path.stat().st_size, "sha256": digest_cache[path]})
    return [by_set[set_id] for set_id in EXPECTED_SET_IDS], sorted(payload.items()), inventory


def build_bundle(project: Path, output: Path) -> tuple[Path, Path]:
    project, output = project.resolve(), output.resolve()
    verify_generator_checkout(project, required=True)
    source_sets, source_payload, source_inventory = _verified_sources(project)
    payload: dict[str, tuple[Path | None, bytes | None, str]] = {}
    for rel, path in source_payload:
        payload[rel] = (path, None, "source")
    for rel in ("requirements-generation.txt", *SCRIPT_FILES):
        path = project / rel
        if not path.is_file():
            raise ContractError(f"Required Colab payload file is missing: {rel}")
        payload[rel] = (path, None, "runtime")
    src = project / "src"
    for path in sorted(src.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
            if path.is_symlink():
                raise ContractError(f"Symlinks are forbidden in the Colab payload: {path}")
            payload[path.relative_to(project).as_posix()] = (path, None, "runtime")

    contract = {
        "schema_version": CONTRACT_SCHEMA,
        "generation": GENERATION,
        "source": {
            "provenance_manifest": V31_MANIFEST,
            "provenance_manifest_sha256": V31_MANIFEST_SHA256,
            "set_ids": list(EXPECTED_SET_IDS),
            "sets": source_sets,
            "inventory": source_inventory,
        },
    }
    contract_data = json_bytes(contract)
    payload[CONTRACT_FILENAME] = (None, contract_data, "contract")
    file_entries = []
    for rel, (path, data, role) in sorted(payload.items()):
        if data is None:
            assert path is not None
            size, digest = path.stat().st_size, sha256_file(path)
        else:
            size, digest = len(data), sha256_bytes(data)
        file_entries.append({"path": rel, "size": size, "sha256": digest, "role": role})
    bundle_manifest = {
        "schema_version": BUNDLE_SCHEMA,
        "contract_sha256": sha256_bytes(contract_data),
        "files": file_entries,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    with zipfile.ZipFile(temporary, "w", allowZip64=True) as archive:
        for rel, (path, data, _) in sorted(payload.items()):
            if data is None:
                assert path is not None
                compression = zipfile.ZIP_STORED if path.suffix.casefold() in {".mp3", ".wav", ".ogg"} else zipfile.ZIP_DEFLATED
                archive.write(path, rel, compress_type=compression)
            else:
                archive.writestr(rel, data, compress_type=zipfile.ZIP_DEFLATED)
        archive.writestr(BUNDLE_MANIFEST_FILENAME, json_bytes(bundle_manifest), compress_type=zipfile.ZIP_DEFLATED)
    temporary.replace(output)
    return output, write_sidecar(output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=Path("artifacts/colab/osu_ai_v32_pre_halfstep_input.zip"))
    args = parser.parse_args()
    try:
        archive, sidecar = build_bundle(args.project_root, args.output)
    except ContractError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"Bundle: {archive}")
    print(f"SHA-256: {sidecar}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
