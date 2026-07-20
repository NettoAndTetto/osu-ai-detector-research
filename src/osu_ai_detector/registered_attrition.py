"""Closed registrations for incomplete generated-corpus runs.

This module intentionally contains data, not a general exception mechanism.
An errored generation row may enter the corpus verifier only when every field
below and every independently preserved evidence digest still matches.
"""

from __future__ import annotations


V32_PRE_HALFSTEP_ATTRITION = {
    "result_schema": "osu-ai-detector.colab-generation-result/v2",
    "manifest": {
        "schema_version": 2,
        "generator_repository": "https://github.com/OliBomby/Mapperatorinator",
        "generator_commit": "34825ca60f2eba48b7a22ab7ce443c75abe3c22f",
        "source_revision": "pre-halfstep",
        "config": "v32",
        "corpus_variant": "v32-pre-halfstep",
        "model_path": "OliBomby/Mapperatorinator-v32",
        "model_revision": "74f22583400d259bf424819e11027c17933efe54",
        "split": "train",
        "duration_ms": 45_000,
        "precision": "bf16",
        "lora_adapter_name": None,
        "lora_path": None,
        "lora_revision": None,
        "lora_weight_sha256": None,
        "preregistration_manifest": None,
        "preregistration_manifest_sha256": None,
    },
    "set_ids": (
        8517, 16916, 19127, 19225, 59083, 82599, 109084, 192283, 192995,
        211704, 253501, 324303, 340399, 352961, 821400, 952725, 975175,
        1087208, 1297624, 1513612, 1533921, 1773829, 1781993, 1789344,
        1889079, 1918584, 1939421, 1949275, 1958526, 2088553, 2176903,
        2199286, 2232728, 2295361, 2380168, 2475323, 2509519, 2523916,
        2527081, 2540742,
    ),
    "seed_difficulties": ((101, 2.8), (202, 4.2), (303, 5.6)),
    "policy": {
        "policy_id": "v32-pre-halfstep-empty-timing-2523916-seed101/v2",
        "completion_status": "complete_with_registered_attrition",
        "planned_record_count": 120,
        "successful_record_count": 119,
        "error_record_count": 1,
        "evidence": {
            "input_bundle_sha256": "1c09175686fd5900bef9dbcc817f9f5200249a279ff177e466965e4969281ee5",
            "source_generation_manifest_sha256": "9bec665f0085541fe071c197ea39349880337281b30441c5697113b200432e50",
            "environment_receipt_sha256": "06d2a569e8e6e4f2657490ba651b21ebeffc12ccbe2b3fc2cf4ff1af72014fd3",
            "generation_log_sha256": "29024d9166c95c62ad6a37cf496805b834c8275c7d233ee45e9c3352eec62c15",
            "nbconvert_log_sha256": "245adeaa6c754574ab87453ec2386ac15e0ce6df168efe158cfe0033370f7367",
        },
        "failures": [
            {
                "set_id": 2523916,
                "seed": 101,
                "difficulty": 2.8,
                "hitsounded": False,
                "reason_code": "empty_generated_timing",
                "error": "AssertionError: No timing points found in beatmap.",
            }
        ],
    },
    # These are the fixed destinations written by import_colab_generation.py.
    # Core verification never searches for an alternative receipt/evidence set.
    "provenance": {
        "receipt": "artifacts/colab/imported/v32-pre-halfstep/colab_result_receipt.json",
        "environment": "artifacts/colab/imported/v32-pre-halfstep/colab_environment_receipt.json",
        "source_generation_manifest": (
            "artifacts/colab/imported/v32-pre-halfstep/attrition/"
            "source-generation-manifest.json"
        ),
        "generation_log": (
            "artifacts/colab/imported/v32-pre-halfstep/attrition/generation.log"
        ),
        "nbconvert_log": (
            "artifacts/colab/imported/v32-pre-halfstep/attrition/nbconvert.log"
        ),
        "exporter": (
            "artifacts/colab/imported/v32-pre-halfstep/attrition/"
            "export_colab_generation.py"
        ),
        "contract_exporter": (
            "artifacts/colab/imported/v32-pre-halfstep/attrition/"
            "colab_generation_contract.py"
        ),
    },
    "receipt_payload": {
        "manifest": "data/manifests/paired_v3_v32-pre-halfstep_generation.json",
        "contract": "colab_generation_contract.json",
        "bundle_manifest": "colab_bundle_manifest.json",
        "environment": "colab_environment_receipt.json",
        "source_generation_manifest": (
            "provenance/v32-pre-halfstep-source-generation-manifest.json"
        ),
        "generation_log": "provenance/v32-pre-halfstep-generation.log",
        "nbconvert_log": "provenance/v32-pre-halfstep-nbconvert.log",
        "exporter": "provenance/attrition-export/export_colab_generation.py",
        "contract_exporter": (
            "provenance/attrition-export/colab_generation_contract.py"
        ),
        "output_root": "data/paired_v3/generated/v32-pre-halfstep",
    },
}


# This older local run completed without a Python exception, but one output is
# semantically empty.  It is kept as immutable evidence and excluded from all
# corpus consumers.  Unlike the cloud V32 registration above, this policy is
# authenticated by the original manifest, generation log, output/sample bytes,
# and a fixed local audit receipt.
V31_ZERO_OBJECT_ATTRITION = {
    "policy_id": "v31-2025-10-31-zero-objects-324303-seed303/v1",
    "manifest_path": "data/manifests/paired_v3_v31-2025-10-31_generation.json",
    "manifest_sha256": "9a177e0a0ba8cef6d59a77c9394b895e1d749fcd1939f0788643e1f1f145db0d",
    "receipt_path": (
        "artifacts/attrition/"
        "v31-2025-10-31-zero-objects-324303-seed303.json"
    ),
    "receipt_sha256": "afff5a818351e988a749eb7d02f622a17603b9e546949a8dec959f116c841b8e",
    "generation_log_path": "artifacts/manual_v31_2025-10-31_20260714-120024.log",
    "generation_log_sha256": "080834ee14a232e40109693501a67e686b2e9c0ef6b049f90497967db53b6e4d",
    "planned_record_count": 120,
    "usable_record_count": 119,
    "failure": {
        "set_id": 324303,
        "seed": 303,
        "difficulty": 5.6,
        "hitsounded": False,
        "status": "generated",
        "objects": 0,
        "elapsed_seconds": 576.424,
        "reason_code": "zero_generated_hitobjects",
        "output_path": (
            "data/paired_v3/generated/v31-2025-10-31/324303/seed303/beatmap.osu"
        ),
        "output_sha256": "ece9ff0f06705869d45ec8f40f44b0f2c8a72a35b9ee6764e7e72e49d91e49a9",
        "sample_path": (
            "data/paired_v3/generated/v31-2025-10-31/324303/seed303/sample.json"
        ),
        "sample_sha256": "583492fe05930a94e0a33db80618d042dcc4cce82fb915a8c725386b24ba0526",
        "reference_path": (
            "data/paired_v3/source/324303/"
            "Zedd - Clarity (feat. Foxes) (kamome sano remix) (Broccoly) "
            "[The Song Is About a Tragic Love].osu"
        ),
        "reference_sha256": "491fd786e8b67ff1a94adf0d7a1bb9b6fa27b1b0935c6245c33d20a15b23d838",
        "audio_path": "data/paired_v3/source/324303/more fight.mp3",
        "audio_sha256": "9dbc59bd0c2faac0972dd8327e09ee39d3b2a0641ff324180ca4ab23ba4fe2d1",
        "parsed_output_objects": 0,
        "parsed_output_timing_points": 2,
        "parsed_reference_objects": 1282,
        "parsed_reference_timing_points": 155,
    },
}


# Byte-registered imports from the current Mapperatorinator source tree.  The
# full V32 run preserves one exact generator error; V32-mini completed 120/120,
# and the four preregistered official-LoRA external cohorts completed 20/20.
# Every registration authenticates the rewritten manifest, original remote
# manifest, generation log, validation receipt, and transfer archive. This is
# deliberately a closed list: any other remote_transfer claim fails closed.
CURRENT_REMOTE_ATTRITIONS: tuple[dict[str, object], ...] = (
    {
        "policy_id": "v32-current-2026-05-18-empty-timing-2523916-seed101/v1",
        "manifest_path": (
            "data/manifests/paired_v3_v32-current-2026-05-18_generation.json"
        ),
        "manifest_sha256": (
            "5a4804eacfe994b3ba520470f608c4d5dfa69b7f3f39f1833d818d934be857bb"
        ),
        "archive_sha256": (
            "42e0452b4c5a4cb39127bf749e602eaafc700af3bd3bda63f2b94fe5c740f0aa"
        ),
        "original_manifest_sha256": (
            "29682716dcc9385bc7a16d43dc2456cefe3b461cf34b70d216966825e28d704b"
        ),
        "generation_log_sha256": (
            "6ec1852a09e47fc1506d4ca4006ef56091b8d2dbdd6c4646c43b80e79266315b"
        ),
        "validation_receipt_sha256": (
            "dabad80306b72851ba6384ce9dcbdaaec45049037f4e9711ad01db5b5788d63e"
        ),
        "evidence_root": (
            "artifacts/current-generation/imported/v32-current-2026-05-18"
        ),
        "config": "v32",
        "model_path": "OliBomby/Mapperatorinator-v32",
        "model_revision": "74f22583400d259bf424819e11027c17933efe54",
        "validation_status": "verified_complete_with_registered_attrition",
        "planned_record_count": 120,
        "usable_record_count": 119,
        "error_record_count": 1,
        "failure": {
            "set_id": 2523916,
            "seed": 101,
            "error": "AssertionError: No timing points found in beatmap.",
        },
    },
    {
        "policy_id": None,
        "manifest_path": (
            "data/manifests/paired_v3_v32-mini-current-2026-05-18_generation.json"
        ),
        "manifest_sha256": (
            "1884a1488222b634c1544adfcea17216cdea0734e5e6efac8632c828157c84d2"
        ),
        "archive_sha256": (
            "42e0452b4c5a4cb39127bf749e602eaafc700af3bd3bda63f2b94fe5c740f0aa"
        ),
        "original_manifest_sha256": (
            "e6c531f9edc1e44ef831c0e18f83e78bde868517e481e296b569214508ef376f"
        ),
        "generation_log_sha256": (
            "8a898b9879cfc29e8be68c3aa9a35f04b062d4b25ca898f4474fae2b5ca69f3c"
        ),
        "validation_receipt_sha256": (
            "346bacb0d6db2cb5b6fe9f9c8b47013474ac806b8bbbd6b3d621b8a16d8bd70f"
        ),
        "evidence_root": (
            "artifacts/current-generation/imported/v32-mini-current-2026-05-18"
        ),
        "config": "v32-mini",
        "model_path": "OliBomby/Mapperatorinator-v32-mini",
        "model_revision": "7807f0dc70cab671be012e1f5ddf945b0b8b7278",
        "validation_status": "verified_complete",
        "planned_record_count": 120,
        "usable_record_count": 120,
        "error_record_count": 0,
        "failure": None,
    },
    {
        "policy_id": None,
        "manifest_path": (
            "data/manifests/paired_v3_v30-current_lora-2025_external_generation.json"
        ),
        "manifest_sha256": (
            "36a45081b7a3e94ab092764047f877237c96b7f64d4fb927f8d8d0c607e79bda"
        ),
        "archive_sha256": (
            "0bb23c100c8df5d9de0b73630332096be58563e909ad954382654a187fda443d"
        ),
        "original_manifest_sha256": (
            "c503ea1d57051b3109d67911a5d8a2ac9379d67bcdeb48edc2eeb6e7afe394ec"
        ),
        "generation_log_sha256": (
            "9f9434f24749be30baa170d1316ed47adbdeeedb1e363e7efeecceab043b7772"
        ),
        "validation_receipt_sha256": (
            "cb119bf70d3deee6cf007d2478c4cc6751f8c53177041e8854ea57f71f99d499"
        ),
        "evidence_root": (
            "artifacts/lora-robustness/imported/"
            "paired_v3_v30-current_lora-2025_external_generation"
        ),
        "config": "v30",
        "model_path": "OliBomby/Mapperatorinator-v30",
        "model_revision": "a4c6e6e69c055711c2293d63161c0e52980e56a1",
        "validation_status": "verified_complete",
        "validation_kind": "aggregate_lora",
        "validation_role": "lora_robustness_child_1",
        "planned_record_count": 20,
        "usable_record_count": 20,
        "error_record_count": 0,
        "failure": None,
    },
    {
        "policy_id": None,
        "manifest_path": (
            "data/manifests/paired_v3_v30-current_lora-kroytz_external_generation.json"
        ),
        "manifest_sha256": (
            "d51aaf36ea52af674cd3f301ecc252cb959f86151a82d52d1897a2a70fc5bc74"
        ),
        "archive_sha256": (
            "0bb23c100c8df5d9de0b73630332096be58563e909ad954382654a187fda443d"
        ),
        "original_manifest_sha256": (
            "bb7c7db9d1d7f7ef4d21c6bc66fb3d5f7a32671381b45a029f70d8dd2d501fc7"
        ),
        "generation_log_sha256": (
            "9b2783664d3bf34ddabb3690bb23745e4dc2e1243603155cbcb82544dab52e83"
        ),
        "validation_receipt_sha256": (
            "cb119bf70d3deee6cf007d2478c4cc6751f8c53177041e8854ea57f71f99d499"
        ),
        "evidence_root": (
            "artifacts/lora-robustness/imported/"
            "paired_v3_v30-current_lora-kroytz_external_generation"
        ),
        "config": "v30",
        "model_path": "OliBomby/Mapperatorinator-v30",
        "model_revision": "a4c6e6e69c055711c2293d63161c0e52980e56a1",
        "validation_status": "verified_complete",
        "validation_kind": "aggregate_lora",
        "validation_role": "lora_robustness_child_2",
        "planned_record_count": 20,
        "usable_record_count": 20,
        "error_record_count": 0,
        "failure": None,
    },
    {
        "policy_id": None,
        "manifest_path": (
            "data/manifests/paired_v3_v32-current_lora-kroytz_external_generation.json"
        ),
        "manifest_sha256": (
            "ec36b6c159cdb79ace56e6de41b48e5f72f4fef207d07db1747f3fd070f7dae9"
        ),
        "archive_sha256": (
            "0bb23c100c8df5d9de0b73630332096be58563e909ad954382654a187fda443d"
        ),
        "original_manifest_sha256": (
            "01fb051d3725712a563ed5eb5656b42aff722c5c3fb72ea8abd906a28dbeddd9"
        ),
        "generation_log_sha256": (
            "c4b86fe5d29bb1c09eca8aaf2dd3cf06ef79a387307d58e1273e239a7d90ec63"
        ),
        "validation_receipt_sha256": (
            "cb119bf70d3deee6cf007d2478c4cc6751f8c53177041e8854ea57f71f99d499"
        ),
        "evidence_root": (
            "artifacts/lora-robustness/imported/"
            "paired_v3_v32-current_lora-kroytz_external_generation"
        ),
        "config": "v32",
        "model_path": "OliBomby/Mapperatorinator-v32",
        "model_revision": "74f22583400d259bf424819e11027c17933efe54",
        "validation_status": "verified_complete",
        "validation_kind": "aggregate_lora",
        "validation_role": "lora_robustness_child_3",
        "planned_record_count": 20,
        "usable_record_count": 20,
        "error_record_count": 0,
        "failure": None,
    },
    {
        "policy_id": None,
        "manifest_path": (
            "data/manifests/paired_v3_v32-current_lora-voxell_external_generation.json"
        ),
        "manifest_sha256": (
            "2867d9e73befd74e716578ca0f8b96b8108da7c2ba99df194646a23bfae0f0d1"
        ),
        "archive_sha256": (
            "0bb23c100c8df5d9de0b73630332096be58563e909ad954382654a187fda443d"
        ),
        "original_manifest_sha256": (
            "8ffa9b703b35df780b14daee60622f9ed0d6528d0b75f6219e6243e1d50bbd20"
        ),
        "generation_log_sha256": (
            "eb0673020085f238eee029fba7c640ae0464ff9552610e30c33af5171904c5a0"
        ),
        "validation_receipt_sha256": (
            "cb119bf70d3deee6cf007d2478c4cc6751f8c53177041e8854ea57f71f99d499"
        ),
        "evidence_root": (
            "artifacts/lora-robustness/imported/"
            "paired_v3_v32-current_lora-voxell_external_generation"
        ),
        "config": "v32",
        "model_path": "OliBomby/Mapperatorinator-v32",
        "model_revision": "74f22583400d259bf424819e11027c17933efe54",
        "validation_status": "verified_complete",
        "validation_kind": "aggregate_lora",
        "validation_role": "lora_robustness_child_4",
        "planned_record_count": 20,
        "usable_record_count": 20,
        "error_record_count": 0,
        "failure": None,
    },
)
