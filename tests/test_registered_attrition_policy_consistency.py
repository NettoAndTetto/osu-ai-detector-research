from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from osu_ai_detector.registered_attrition import V32_PRE_HALFSTEP_ATTRITION  # noqa: E402
import colab_generation_contract as contract  # noqa: E402


def test_script_and_src_share_one_registered_attrition_policy() -> None:
    src_policy = V32_PRE_HALFSTEP_ATTRITION["policy"]
    script_policy = contract.REGISTERED_ATTRITION
    assert src_policy["policy_id"] == script_policy["policy_id"] == (
        "v32-pre-halfstep-empty-timing-2523916-seed101/v2"
    )
    assert src_policy["evidence"] == script_policy["evidence"]
    assert src_policy["failures"] == script_policy["failures"]
    assert (
        src_policy["planned_record_count"]
        == src_policy["successful_record_count"]
        + src_policy["error_record_count"]
        == script_policy["planned_record_count"]
        == script_policy["successful_record_count"]
        + script_policy["error_record_count"]
    )


def test_registered_set_ids_and_seed_difficulties_are_one_source_of_truth() -> None:
    registration = V32_PRE_HALFSTEP_ATTRITION
    assert tuple(registration["set_ids"]) == contract.EXPECTED_SET_IDS
    assert tuple(registration["seed_difficulties"]) == contract.SEED_DIFFICULTIES
    assert registration["set_ids"]
    assert len(registration["set_ids"]) * len(registration["seed_difficulties"]) == (
        registration["policy"]["planned_record_count"]
    )


def test_fixed_evidence_hashes_match_the_handoff_locked_values() -> None:
    evidence = V32_PRE_HALFSTEP_ATTRITION["policy"]["evidence"]
    locked = {
        "input_bundle_sha256": "1c09175686fd5900bef9dbcc817f9f5200249a279ff177e466965e4969281ee5",
        "source_generation_manifest_sha256": "9bec665f0085541fe071c197ea39349880337281b30441c5697113b200432e50",
        "environment_receipt_sha256": "06d2a569e8e6e4f2657490ba651b21ebeffc12ccbe2b3fc2cf4ff1af72014fd3",
        "generation_log_sha256": "29024d9166c95c62ad6a37cf496805b834c8275c7d233ee45e9c3352eec62c15",
        "nbconvert_log_sha256": "245adeaa6c754574ab87453ec2386ac15e0ce6df168efe158cfe0033370f7367",
    }
    assert evidence == locked
    assert contract.REGISTERED_ATTRITION["evidence"] == locked


def test_result_and_contract_schemas_pin_the_v2_attrition_cohort() -> None:
    assert V32_PRE_HALFSTEP_ATTRITION["result_schema"] == contract.ATTRITION_RESULT_SCHEMA
    assert contract.ATTRITION_RESULT_SCHEMA == "osu-ai-detector.colab-generation-result/v2"
    assert contract.RESULT_SCHEMA == "osu-ai-detector.colab-generation-result/v1"


@pytest.mark.parametrize(
    "field",
    ["policy_id", "completion_status", "planned_record_count",
     "successful_record_count", "error_record_count"],
)
def test_drifting_one_policy_constant_breaks_the_link(field: str) -> None:
    if field in contract.REGISTERED_ATTRITION:
        original = contract.REGISTERED_ATTRITION[field]
        wrong = original + "x" if isinstance(original, str) else original + 1
        assert wrong != original
        contract.REGISTERED_ATTRITION[field] = wrong
        try:
            assert (
                V32_PRE_HALFSTEP_ATTRITION["policy"][field]
                != contract.REGISTERED_ATTRITION[field]
            )
        finally:
            contract.REGISTERED_ATTRITION[field] = original
    else:
        original = contract.REGISTERED_ATTRITION["evidence"]["input_bundle_sha256"]
        wrong = original[:63] + ("a" if original[-1] != "a" else "b")
        contract.REGISTERED_ATTRITION["evidence"]["input_bundle_sha256"] = wrong
        try:
            assert (
                V32_PRE_HALFSTEP_ATTRITION["policy"]["evidence"]["input_bundle_sha256"]
                != contract.REGISTERED_ATTRITION["evidence"]["input_bundle_sha256"]
            )
        finally:
            contract.REGISTERED_ATTRITION["evidence"]["input_bundle_sha256"] = original
