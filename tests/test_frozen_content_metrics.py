from __future__ import annotations

import pytest

pytest.importorskip("scipy")

from scripts.evaluate_frozen_content import _threshold_metrics


def test_positive_metrics_count_abstentions_as_operational_misses() -> None:
    rows = [
        {"status": "scored", "score": 0.9},
        {"status": "scored", "score": 0.1},
        {"status": "abstained_ood", "score": 0.99},
    ]
    metrics = _threshold_metrics(rows, {"high": 0.8}, positive=True)
    assert metrics["coverage"] == pytest.approx(2 / 3)
    assert metrics["high"]["conditional_on_scored"]["rate"] == pytest.approx(1 / 2)
    assert metrics["high"]["operational_all_inputs"]["rate"] == pytest.approx(1 / 3)


def test_human_operational_fpr_does_not_treat_abstention_as_positive() -> None:
    rows = [
        {"status": "scored", "score": 0.9},
        {"status": "abstained_ood", "score": 0.99},
    ]
    metrics = _threshold_metrics(rows, {"high": 0.8}, positive=False)
    assert metrics["high"]["conditional_on_scored"]["rate"] == pytest.approx(1.0)
    assert metrics["high"]["operational_all_inputs"]["rate"] == pytest.approx(0.5)
