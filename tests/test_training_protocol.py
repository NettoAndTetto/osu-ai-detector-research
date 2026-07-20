from __future__ import annotations

from collections import defaultdict

import pytest


np = pytest.importorskip(
    "numpy",
    reason="offline training protocol tests run in the full generation Conda environment",
)

from scripts.train_content_detector import (
    _candidate_metrics_many,
    _human_stress_specs,
    _paired_window_specs,
    _aggregate_map_predictions,
    _balanced_human_ood_reference,
    _export_tree,
    _nested_candidate_metrics,
    _runtime_versions,
    _sample_weights,
    _stress_specs,
)
from scripts.train_whitebox_detector import (
    CandidateMap,
    _map_evaluation_weights,
    _row_data,
    _weighted_median,
)
from scripts.train_fusion_detector import _nested_fusion_audit
from osu_ai_detector.whitebox_model import BASE_FEATURE_NAMES, WhiteboxFeatureWindow
from osu_ai_detector.content_model import ContentEnsemble
from osu_ai_detector.forensic import ForensicEnsemble


def _item(label: int, group: str) -> dict:
    return {"spec": {"label": label, "group": group}}


def test_content_training_runtime_versions_are_resolved_in_helper_scope() -> None:
    versions = _runtime_versions()
    assert versions["python"]
    assert versions["numpy"]
    assert versions["scikit_learn"]


def test_generated_sources_become_exact_label_symmetric_human_windows() -> None:
    records = [
        {
            "set_id": 7,
            "seed": 101,
            "_generator": "v30-test",
            "_reference_path": "reference.osu",
            "reference_sha256": "a" * 64,
            "_range_ms": [12_000, 57_000],
        },
        {
            "set_id": 7,
            "seed": 202,
            "_generator": "v31-test",
            "_reference_path": "reference.osu",
            "reference_sha256": "a" * 64,
            "_range_ms": [12_000, 57_000],
        },
    ]
    specs = _paired_window_specs(records)
    assert len(specs) == 1
    assert specs[0].label == 0
    assert specs[0].group == "set:7"
    assert specs[0].generator == "human_paired_window"
    assert specs[0].interval_ms == (12_000, 57_000)


def test_ai_stress_files_are_not_clipped_by_the_human_reference_interval(monkeypatch) -> None:
    import scripts.train_content_detector as trainer

    monkeypatch.setattr(
        trainer,
        "verify_stress_manifests",
        lambda *args, **kwargs: [{
            "_output_path": "stress.osu",
            "set_id": 7,
            "generator": "v30-test",
            "variant": "identity_stripped_no_bom",
            "_interval_ms": [12_000, 57_000],
            "_manifest_path": "stress.json",
            "seed": 303,
            "source_sha256": "a" * 64,
            "output_sha256": "b" * 64,
            "_stress_lineage_sha256": "c" * 64,
        }],
    )
    specs = _stress_specs(["stress.json"], generation_records=[])
    assert len(specs) == 1
    assert specs[0].label == 1
    assert specs[0].interval_ms is None


def test_human_stress_files_keep_the_exact_reference_interval(monkeypatch) -> None:
    import scripts.train_content_detector as trainer

    monkeypatch.setattr(
        trainer,
        "verify_human_stress_manifests",
        lambda *args, **kwargs: [{
            "_output_path": "human-stress.osu",
            "_group": "set:7",
            "variant": "coordinates_edited_70pct",
            "_interval_ms": [12_000, 57_000],
            "_manifest_path": "human-stress.json",
            "source_sha256": "a" * 64,
            "output_sha256": "b" * 64,
            "parent_generation_lineage_sha256": "c" * 64,
        }],
    )
    specs = _human_stress_specs(["human-stress.json"])
    assert len(specs) == 1
    assert specs[0].label == 0
    assert specs[0].interval_ms == (12_000, 57_000)


def test_nested_grouped_cv_returns_only_honest_outer_oof_predictions() -> None:
    items = [
        {"spec": {"label": index % 2, "group": f"set:{index}"}}
        for index in range(30)
    ]
    x = np.asarray(
        [[float(item["spec"]["label"]), float(index % 3)] for index, item in enumerate(items)],
        dtype=np.float32,
    )
    y = np.asarray([item["spec"]["label"] for item in items], dtype=np.int8)
    map_indices = np.arange(len(items), dtype=np.int32)
    candidates = [
        {
            "n_estimators": trees,
            "max_depth": depth,
            "min_samples_leaf": 1,
            "max_features": 1.0,
            "aggregation_top_windows": 1,
        }
        for trees, depth in ((10, 2), (12, None))
    ]
    result = _nested_candidate_metrics(
        items,
        x,
        y,
        map_indices,
        candidates,
        outer_folds=5,
        inner_folds=3,
        seed=17,
    )
    assert result["protocol"] == "nested_stratified_group_cv"
    assert len(result["folds"]) == 5
    assert len(result["oof_scores"]) == len(items)
    assert result["candidate"] in candidates


def test_aggregation_candidates_reuse_the_same_forest_fit(monkeypatch) -> None:
    from sklearn.ensemble import ExtraTreesClassifier

    items = [
        {"spec": {"label": index % 2, "group": f"set:{index}"}}
        for index in range(18)
    ]
    x = np.asarray(
        [[float(item["spec"]["label"]), float(index % 3)] for index, item in enumerate(items)],
        dtype=np.float32,
    )
    y = np.asarray([item["spec"]["label"] for item in items], dtype=np.int8)
    map_indices = np.arange(len(items), dtype=np.int32)
    base = {
        "n_estimators": 7,
        "max_depth": 3,
        "min_samples_leaf": 1,
        "max_features": 1.0,
    }
    fits = 0
    original_fit = ExtraTreesClassifier.fit

    def counted_fit(self, *args, **kwargs):
        nonlocal fits
        fits += 1
        return original_fit(self, *args, **kwargs)

    monkeypatch.setattr(ExtraTreesClassifier, "fit", counted_fit)
    results = _candidate_metrics_many(
        items,
        x,
        y,
        map_indices,
        [base | {"aggregation_top_windows": 1}, base | {"aggregation_top_windows": 3}],
        folds=3,
        seed=19,
    )
    assert len(results) == 2
    assert fits == 3


def test_fusion_selection_has_honest_source_group_outer_folds() -> None:
    rows = []
    for index in range(40):
        rows.append({
            "label": 0,
            "group": f"human:{index}",
            "generator": "human",
            "content_v2": 0.05 + index / 2000,
            "revision_forensics_v3": 0.04 + index / 2500,
        })
    for index in range(20):
        rows.append({
            "label": 1,
            "group": f"ai:{index}",
            "generator": "v32:coordinates_edited_30pct",
            "content_v2": 0.75 + index / 1000,
            "revision_forensics_v3": 0.70 + index / 1200,
        })
    audit = _nested_fusion_audit(
        rows,
        [
            ("weighted_sum_tail_surprisal", {"content_v2": 1.0, "revision_forensics_v3": 0.0}),
            ("weighted_sum_tail_surprisal", {"content_v2": 1.0, "revision_forensics_v3": 1.0}),
        ],
        folds=5,
        seed=23,
    )
    assert len(audit["folds"]) == 5
    assert audit["auc"] > 0.9
    assert 0.5 <= audit["partial_auc_fpr_1pct"] <= 1.0


def test_training_weights_balance_classes_groups_maps_and_windows() -> None:
    # Human group h1 has two maps and one map has more windows.  AI group a1
    # has three maps while a2 has one.  Neither prolific source nor long map
    # may receive more total training mass.
    items = [
        _item(0, "h1"),
        _item(0, "h1"),
        _item(0, "h2"),
        _item(1, "a1"),
        _item(1, "a1"),
        _item(1, "a1"),
        _item(1, "a2"),
    ]
    map_indices = np.asarray([0, 0, 0, 1, 2, 3, 4, 5, 6], dtype=np.int32)
    weights = _sample_weights(items, map_indices, set(range(len(items))))
    by_label_group: dict[tuple[int, str], float] = defaultdict(float)
    by_map: dict[int, float] = defaultdict(float)
    for index, weight in zip(map_indices, weights):
        spec = items[int(index)]["spec"]
        by_label_group[(spec["label"], spec["group"])] += float(weight)
        by_map[int(index)] += float(weight)

    assert by_label_group[(0, "h1")] == pytest.approx(by_label_group[(0, "h2")])
    assert by_label_group[(1, "a1")] == pytest.approx(by_label_group[(1, "a2")])
    assert sum(value for (label, _), value in by_label_group.items() if label == 0) == pytest.approx(
        sum(value for (label, _), value in by_label_group.items() if label == 1)
    )
    assert by_map[0] == pytest.approx(by_map[1])
    assert by_map[3] == pytest.approx(by_map[4])


def test_map_aggregation_top_k_is_explicit() -> None:
    items = [_item(0, "h1")]
    indices = np.asarray([0, 0, 0], dtype=np.int32)
    predictions = np.asarray([0.1, 0.9, 0.5])
    assert _aggregate_map_predictions(items, indices, predictions, {0}, 1)[0] == pytest.approx(0.9)
    assert _aggregate_map_predictions(items, indices, predictions, {0}, 2)[0] == pytest.approx(0.7)
    assert _aggregate_map_predictions(items, indices, predictions, {0}, 3)[0] == pytest.approx(0.5)


def _whitebox_candidate(label: int, group: str, key: str, window_count: int) -> CandidateMap:
    candidate = CandidateMap(
        key=key,
        label=label,
        label_name="human_paired" if label == 0 else "generated",
        group=group,
        chart_sha256=(key * 64)[:64],
        start_ms=None,
        end_ms=None,
    )
    for index in range(window_count):
        window = WhiteboxFeatureWindow(
            checkpoint="v30",
            window_index=index,
            start_ms=index * 1000,
            end_ms=(index + 1) * 1000,
            token_count=16,
            values=tuple(float(index) for _ in BASE_FEATURE_NAMES),
        )
        candidate.windows[("v30", window.start_ms, window.end_ms, -1)] = window
    return candidate


def test_whitebox_training_weights_balance_sources_maps_and_windows() -> None:
    candidates = [
        _whitebox_candidate(0, "h1", "a", 3),
        _whitebox_candidate(0, "h1", "b", 1),
        _whitebox_candidate(0, "h2", "c", 1),
        _whitebox_candidate(1, "a1", "d", 1),
        _whitebox_candidate(1, "a1", "e", 2),
        _whitebox_candidate(1, "a1", "f", 1),
        _whitebox_candidate(1, "a2", "g", 1),
    ]
    _, _, row_maps, row_weights = _row_data(np, candidates, list(range(len(candidates))))
    by_label_group: dict[tuple[int, str], float] = defaultdict(float)
    by_map: dict[int, float] = defaultdict(float)
    for index, weight in zip(row_maps, row_weights, strict=True):
        candidate = candidates[int(index)]
        by_label_group[(candidate.label, candidate.group)] += float(weight)
        by_map[int(index)] += float(weight)

    assert by_label_group[(0, "h1")] == pytest.approx(by_label_group[(0, "h2")])
    assert by_label_group[(1, "a1")] == pytest.approx(by_label_group[(1, "a2")])
    assert sum(v for (label, _), v in by_label_group.items() if label == 0) == pytest.approx(
        sum(v for (label, _), v in by_label_group.items() if label == 1)
    )
    assert by_map[0] == pytest.approx(by_map[1])
    assert by_map[3] == pytest.approx(by_map[4])
    assert by_map[4] == pytest.approx(by_map[5])

    map_weights = _map_evaluation_weights(np, candidates, list(range(len(candidates))))
    metric_group_mass: dict[tuple[int, str], float] = defaultdict(float)
    for candidate, weight in zip(candidates, map_weights, strict=True):
        metric_group_mass[(candidate.label, candidate.group)] += float(weight)
    assert metric_group_mass[(0, "h1")] == pytest.approx(metric_group_mass[(0, "h2")])
    assert metric_group_mass[(1, "a1")] == pytest.approx(metric_group_mass[(1, "a2")])


def test_whitebox_imputation_uses_training_weights() -> None:
    values = np.asarray([0.0, 100.0, 100.0])
    assert _weighted_median(np, values, np.asarray([10.0, 1.0, 1.0])) == pytest.approx(0.0)


def test_content_ood_reference_does_not_overweight_prolific_windows() -> None:
    x = np.asarray([[0.0], [100.0], [100.0], [10.0]], dtype=np.float64)
    y = np.asarray([0, 0, 0, 1], dtype=np.int8)
    median, scale = _balanced_human_ood_reference(
        np,
        x,
        y,
        np.asarray([10.0, 1.0, 1.0, 1.0], dtype=np.float64),
    )
    assert median[0] == pytest.approx(0.0)
    assert scale[0] > 0


def test_exported_tree_probabilities_match_sklearn_runtime() -> None:
    sklearn = pytest.importorskip("sklearn.ensemble")
    x = np.asarray(
        [[0.0, 0.0], [0.1, 1.0], [0.2, 0.0], [0.8, 1.0], [0.9, 0.0], [1.0, 1.0]],
        dtype=np.float32,
    )
    y = np.asarray([0, 0, 0, 1, 1, 1], dtype=np.int8)
    fitted = sklearn.ExtraTreesClassifier(
        n_estimators=17,
        max_depth=4,
        min_samples_leaf=1,
        random_state=7,
    ).fit(x, y)
    trees = [_export_tree(estimator) for estimator in fitted.estimators_]
    expected = fitted.predict_proba(x)[:, 1]

    content = ContentEnsemble(
        {
            "schema_version": 2,
            "model_id": "parity-content",
            "feature_names": ["f0", "f1"],
            "ngram_dimensions": 8,
            "trees": trees,
            "ood_reference": {
                "median": [0.0, 0.0],
                "robust_scale": [1.0, 1.0],
                "abstain_distance": None,
            },
            "calibration": {"human_scores": [], "thresholds": {}},
        }
    )
    forensic = ForensicEnsemble(
        {
            "schema_version": 1,
            "model_id": "parity-forensic",
            "feature_names": ["file_utf8_bom", "timing_sv_epsilon_ratio"],
            "trees": trees,
            "calibration": {"human_scores": [], "thresholds": {}},
        }
    )
    content_scores = [content.score_vector(row.astype(float).tolist())[0] for row in x]
    forensic_scores = [forensic.score_vector(row.astype(float).tolist())[0] for row in x]
    assert content_scores == pytest.approx(expected, abs=1e-12)
    assert forensic_scores == pytest.approx(expected, abs=1e-12)
