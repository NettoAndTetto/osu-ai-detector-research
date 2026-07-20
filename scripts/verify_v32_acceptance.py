"""On-site acceptance verification for the V32 119+1 registered-attrition corpus.

Re-hashes every locked evidence file, runs the full corpus-integrity path, and
emits a JSON acceptance receipt bound to the live package, git/workspace state,
file inventory, and test status marker.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import import_colab_generation  # noqa: E402,F401  (environment import sanity)
from osu_ai_detector.corpus_integrity import verify_generation_manifests  # noqa: E402
from osu_ai_detector.registered_attrition import V32_PRE_HALFSTEP_ATTRITION as reg  # noqa: E402

MANIFEST = ROOT / "data/manifests/paired_v3_v32-pre-halfstep_generation.json"
OUTPUT = ROOT / "data/paired_v3/generated/v32-pre-halfstep"
PROVENANCE = ROOT / "artifacts/colab/imported/v32-pre-halfstep"
RECEIPT_OUT = ROOT / "artifacts/colab/imported/v32-pre-halfstep/acceptance_receipt.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _git(field: str) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), field], text=True,
            capture_output=True, timeout=10, check=False,
        )
        return out.stdout.strip() or "non-git-workspace"
    except (OSError, subprocess.SubprocessError):
        return "non-git-workspace"


def main() -> int:
    created = datetime.now(timezone.utc)
    policy = reg["policy"]
    evidence = policy["evidence"]
    provenance = reg["provenance"]

    evidence_check: dict[str, dict[str, str]] = {}
    for label, rel in (
        ("environment_receipt_sha256", provenance["environment"]),
        ("source_generation_manifest_sha256", provenance["source_generation_manifest"]),
        ("generation_log_sha256", provenance["generation_log"]),
        ("nbconvert_log_sha256", provenance["nbconvert_log"]),
    ):
        path = ROOT / rel
        observed = _sha256(path)
        expected = evidence[label]
        evidence_check[label] = {
            "path": rel, "match": observed == expected,
            "observed": observed, "expected": expected,
        }
    all_evidence_match = all(item["match"] for item in evidence_check.values())

    rows = verify_generation_manifests([MANIFEST], project_root=ROOT)
    generated_keys = sorted((int(r["set_id"]), int(r["seed"])) for r in rows)
    failure_key = (2523916, 101)
    corpus_ok = (
        len(rows) == policy["successful_record_count"]
        and failure_key not in set(generated_keys)
    )

    beatmap_count = sum(
        1 for _ in OUTPUT.rglob("beatmap.osu")
    )
    sample_count = sum(1 for _ in OUTPUT.rglob("sample.json"))

    live_manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    live_cloud = live_manifest.get("cloud_transfer", {})
    live_policy = live_cloud.get("registered_attrition", {})

    result = {
        "schema": "osu-ai-detector.v32-acceptance-receipt/v1",
        "created_utc": created.replace(microsecond=0).isoformat(),
        "workspace_root": str(ROOT),
        "platform": platform.platform(),
        "git": {"branch": _git("branch --show-current"), "head": _git("rev-parse HEAD")},
        "stage": reg["manifest"]["corpus_variant"],
        "policy_id": policy["policy_id"],
        "planned_record_count": policy["planned_record_count"],
        "successful_record_count": policy["successful_record_count"],
        "error_record_count": policy["error_record_count"],
        "evidence": evidence_check,
        "all_locked_evidence_match": all_evidence_match,
        "core_corpus_integrity": {
            "verified_rows": len(rows),
            "failure_key_absent": failure_key not in set(generated_keys),
            "passed": corpus_ok,
        },
        "live_import": {
            "manifest": str(MANIFEST.relative_to(ROOT)),
            "output_beatmap_count": beatmap_count,
            "output_sample_count": sample_count,
            "result_schema": live_cloud.get("result_schema"),
            "archive_sha256": live_cloud.get("archive_sha256"),
            "policy_id": live_policy.get("policy_id"),
            "successful_record_count": live_policy.get("successful_record_count"),
            "error_record_count": live_policy.get("error_record_count"),
        },
    }
    result["overall_passed"] = bool(
        all_evidence_match and corpus_ok
        and beatmap_count == policy["successful_record_count"]
        and sample_count == policy["successful_record_count"]
        and live_policy.get("policy_id") == policy["policy_id"]
    )

    RECEIPT_OUT.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT_OUT.write_text(
        json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0 if result["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
