from __future__ import annotations

from pathlib import Path

import concurrent.futures
import numpy as np
from sklearn.linear_model import LogisticRegression

from scripts.train_whitebox_detector import _fit_preprocessor


ROOT = Path(__file__).resolve().parents[1]


def _script(name: str) -> str:
    return (ROOT / "scripts" / name).read_text(encoding="utf-8")


def test_whitebox_training_and_extraction_keep_bounded_acceleration() -> None:
    worker = _script("remote_whitebox_worker.sh")
    trainer = _script("train_whitebox_detector.py")

    assert "--device cuda" in worker
    assert "--precision bf16" in worker
    assert 'MAX_PARALLEL_CHECKPOINTS="${OSU_WHITEBOX_PARALLEL_CHECKPOINTS:-8}"' in worker
    assert "logical_cpus / 2" in worker
    assert "--cv-workers 12 --fold-workers 3" in worker
    assert "ThreadPoolExecutor(" in trainer
    assert "max_workers=cv_workers" in trainer
    assert "export OMP_NUM_THREADS=1" in worker
    assert "export MKL_NUM_THREADS=1" in worker
    assert "export OPENBLAS_NUM_THREADS=1" in worker


def test_remote_worker_rebases_frozen_paths_for_deep_fusion() -> None:
    worker = _script("remote_whitebox_worker.sh")
    deep_fusion = worker.split('phase="train-deep-fusion"', 1)[1].split(
        'phase="calibrate-deep-fusion"', 1
    )[0]
    assert '--path-prefix-map "D:/osu_AI_detection=$WORKSPACE"' in deep_fusion
    assert '--path-prefix-map "data/paired_v3=$WORKSPACE/data/paired_v3"' in deep_fusion


def test_final_evaluation_keeps_gpu_checkpoint_parallelism_and_shared_host_cap() -> None:
    freeze = _script("create_remote_production_freeze.sh")
    worker = _script("remote_final_evaluation_worker.sh")

    assert "--whitebox-checkpoint-workers 5" in freeze
    assert '--workers "${OSU_FINAL_AUDIO_WORKERS:-8}"' in worker
    assert "export OMP_NUM_THREADS=1" in worker
    assert "export MKL_NUM_THREADS=1" in worker
    assert "export OPENBLAS_NUM_THREADS=1" in worker
    assert "PYTORCH_CUDA_ALLOC_CONF" in worker


def test_shared_cross_fold_preprocessing_is_logistic_fit_equivalent() -> None:
    """Cross-fold scheduling must match independent serial preprocessing."""

    rng = np.random.default_rng(20260717)
    matrices = [rng.normal(size=(240, 24)) for _ in range(3)]
    for matrix in matrices:
        matrix[rng.random(matrix.shape) < 0.08] = np.nan
    labels = np.asarray([0, 1] * 120, dtype=np.int64)
    weights = rng.uniform(0.25, 2.0, size=len(labels))
    c_values = (0.03, 0.3, 3.0, 10.0)

    def fit_with_transform(c_value: float, transformed: np.ndarray) -> np.ndarray:
        estimator = LogisticRegression(
            C=c_value,
            penalty="l2",
            solver="liblinear",
            max_iter=5000,
            random_state=20260713,
        )
        estimator.fit(transformed, labels, sample_weight=weights)
        return estimator.predict_proba(transformed)[:, 1]

    serial = {}
    for fold_index, matrix in enumerate(matrices):
        for c_value in c_values:
            _, _, _, independently_transformed = _fit_preprocessor(np, matrix, weights)
            serial[(fold_index, c_value)] = fit_with_transform(
                c_value, independently_transformed
            )

    shared_transforms = [
        _fit_preprocessor(np, matrix, weights)[3] for matrix in matrices
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as executor:
        futures = {
            executor.submit(fit_with_transform, c_value, transformed): (
                fold_index,
                c_value,
            )
            for fold_index, transformed in enumerate(shared_transforms)
            for c_value in c_values
        }
        for future, key in futures.items():
            np.testing.assert_array_equal(future.result(), serial[key])
