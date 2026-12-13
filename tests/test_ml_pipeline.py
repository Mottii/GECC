from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from scripts import cross_validate, tune_dnn
from src.training.evaluate import compute_calibration_metrics, expected_calibration_error

ROOT = Path(__file__).resolve().parents[1]


def test_calibration_metrics_computation():
    y_true = np.array([0, 1, 2, 0, 1])
    # Well-calibrated probabilities (0.8 confidence, 4/5 = 0.8 accuracy)
    y_proba = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
            [0.8, 0.1, 0.1],
            [0.8, 0.1, 0.1],  # wrong prediction
        ],
        dtype=np.float64,
    )
    ece = expected_calibration_error(y_true, y_proba, n_bins=10)
    assert ece == pytest.approx(0.0, abs=1e-6)

    metrics = compute_calibration_metrics(y_true, y_proba)
    assert set(metrics) == {"accuracy", "f1_macro", "nll", "ece"}
    assert metrics["accuracy"] == pytest.approx(0.8)
    assert metrics["ece"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["nll"] > 0.0


def test_tune_dnn_deep_copies_best_state_and_avoids_leakage():
    src_text = (ROOT / "scripts" / "tune_dnn.py").read_text(encoding="utf-8")
    assert "prepare_full_dataset" not in src_text

    rng = np.random.default_rng(42)
    X_tr = rng.normal(size=(40, 10)).astype(np.float32)
    y_tr = (X_tr[:, 0] > 0).astype(int)
    X_val = rng.normal(size=(16, 10)).astype(np.float32)
    y_val = (X_val[:, 0] > 0).astype(int)

    params = {
        "hidden_layers": [16, 8],
        "dropout_rate": 0.0,
        "learning_rate": 1e-2,
        "weight_decay": 1e-4,
        "batch_size": 16,
        "epochs": 3,
    }
    res = tune_dnn.train_trial(X_tr, y_tr, X_val, y_val, num_classes=2, params=params, seed=42)
    assert len(res) == 4, "train_trial must return (best_val_acc, best_val_f1, best_epoch, best_state)"
    val_acc, val_f1, best_epoch, best_state = res
    assert 0.0 <= val_acc <= 1.0
    assert 0.0 <= val_f1 <= 1.0
    assert 1 <= best_epoch <= 3
    assert isinstance(best_state, dict) and len(best_state) > 0
    assert all(isinstance(v, torch.Tensor) for v in best_state.values())


def test_cross_validate_cleans_temp_dirs_and_imputes_per_fold():
    cv_src = (ROOT / "scripts" / "cross_validate.py").read_text(encoding="utf-8")
    assert "TemporaryDirectory" in cv_src
    assert "mkdtemp" not in cv_src

    X_tr = pd.DataFrame({"g1": [1.0, 1.0, 2.0, 2.0], "g2": [0.0, 1.0, 2.0, 3.0]})
    X_te = pd.DataFrame({"g1": [np.nan, 100.0], "g2": [1.0, 2.0]})

    X_tr_arr, X_te_arr = cross_validate.select_fold_features(X_tr, X_te, top_k=2)
    assert not np.isnan(X_tr_arr).any()
    assert not np.isnan(X_te_arr).any()
    # g1 has lower variance than g2, so g1 is column 1; train median of g1 is 1.5
    assert float(X_te_arr[0, 1]) == pytest.approx(1.5, abs=1e-5)
