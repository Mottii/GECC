"""Unit tests for DetectAI v2 feasibility spike utilities."""

from __future__ import annotations

import math

import numpy as np

from spike.v2_feasibility.spike_utils import (
    infer_biological_sex,
    linear_tpm_to_bulkrnabert_log10,
    tiled_self_attention,
    toil_log2_to_linear_tpm,
    within_sample_percentile_rank,
)


def test_toil_log2_to_linear_tpm_and_log10_roundtrip():
    toil_vals = np.array([math.log2(0.001), -12.0, math.log2(99.0 + 0.001)], dtype=np.float32)
    tpm = toil_log2_to_linear_tpm(toil_vals)
    assert tpm.dtype == np.float32
    assert np.isfinite(tpm).all()
    assert tpm[0] == 0.0 or math.isclose(float(tpm[0]), 0.0, abs_tol=1e-6)
    assert float(tpm[1]) == 0.0
    assert math.isclose(float(tpm[2]), 99.0, rel_tol=1e-4)

    log10_vals = linear_tpm_to_bulkrnabert_log10(tpm)
    assert log10_vals.dtype == np.float32
    assert np.isfinite(log10_vals).all()
    assert math.isclose(float(log10_vals[0]), 0.0, abs_tol=1e-6)
    assert math.isclose(float(log10_vals[1]), 0.0, abs_tol=1e-6)
    assert math.isclose(float(log10_vals[2]), 2.0, rel_tol=1e-4)


def test_within_sample_rank_scale_invariance():
    rng = np.random.default_rng(42)
    raw = rng.uniform(0.0, 500.0, size=(4, 250)).astype(np.float32)

    r_raw = within_sample_percentile_rank(raw)
    r_scaled = within_sample_percentile_rank(raw * 10.0)
    r_power = within_sample_percentile_rank(np.power(raw, 1.5))
    r_log = within_sample_percentile_rank(np.log1p(raw))

    assert r_raw.dtype == np.float32
    assert np.allclose(r_raw, r_scaled, atol=1e-6)
    assert np.allclose(r_raw, r_power, atol=1e-6)
    assert np.allclose(r_raw, r_log, atol=1e-6)

    # Also verify 1D vector support
    r_1d = within_sample_percentile_rank(raw[0])
    assert r_1d.shape == (250,)
    assert np.allclose(r_1d, r_raw[0], atol=1e-6)


def test_sex_qc_marker_logic():
    female = infer_biological_sex({"XIST": 80.0, "RPS4Y1": 0.0, "UTY": 0.0})
    assert female["predicted_sex"] == "female"
    assert female["log_ratio"] > 0.5

    male = infer_biological_sex({"xist": 0.0, "RPS4Y1": 25.0, "UTY": 18.0, "DDX3Y": 22.0})
    assert male["predicted_sex"] == "male"
    assert male["log_ratio"] < -0.5

    ambiguous_high = infer_biological_sex({"XIST": 20.0, "RPS4Y1": 20.0})
    assert ambiguous_high["predicted_sex"] == "ambiguous"

    low_signal = infer_biological_sex({"XIST": 0.1, "RPS4Y1": 0.1})
    assert low_signal["predicted_sex"] == "unknown"

    missing = infer_biological_sex({})
    assert missing["predicted_sex"] == "unknown"
    assert missing["log_ratio"] is None


def test_tiled_self_attention_matches_dense():
    import math
    import torch

    torch.manual_seed(42)
    q = torch.randn((1, 4, 64, 32), dtype=torch.float32)
    k = torch.randn((1, 4, 64, 32), dtype=torch.float32)
    v = torch.randn((1, 4, 64, 32), dtype=torch.float32)
    scale = 1.0 / math.sqrt(32.0)

    dense_scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    dense_probs = torch.softmax(dense_scores, dim=-1)
    dense_out = torch.matmul(dense_probs, v)

    tiled_out = tiled_self_attention(q, k, v, scale=scale, block_size=16)
    assert tiled_out.shape == dense_out.shape
    assert torch.allclose(tiled_out, dense_out, atol=1e-5)
