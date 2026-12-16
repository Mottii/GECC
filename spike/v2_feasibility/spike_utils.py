"""Core math and sample-QC helpers for the DetectAI v2 feasibility spike."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import rankdata

SEX_FEMALE_MARKERS: tuple[str, ...] = ("XIST",)
SEX_MALE_MARKERS: tuple[str, ...] = ("RPS4Y1", "UTY", "DDX3Y", "KDM5D")


def toil_log2_to_linear_tpm(x_log2: np.ndarray) -> np.ndarray:
    """Convert UCSC Toil log2(TPM + 0.001) safely back to non-negative linear TPM."""
    arr = np.asarray(x_log2, dtype=np.float32)
    linear = np.exp2(arr) - np.float32(0.001)
    return np.maximum(linear, np.float32(0.0)).astype(np.float32, copy=False)


def linear_tpm_to_bulkrnabert_log10(tpm: np.ndarray) -> np.ndarray:
    """Convert linear TPM to BulkRNABert's expected log10(1 + TPM) input scale."""
    arr = np.maximum(np.asarray(tpm, dtype=np.float32), np.float32(0.0))
    return np.log10(np.float32(1.0) + arr).astype(np.float32, copy=False)


def within_sample_percentile_rank(matrix: np.ndarray) -> np.ndarray:
    """Transform each sample independently into within-sample percentile ranks in (0, 1]."""
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        if arr.size == 0:
            raise ValueError("Input vector cannot be empty.")
        ranks = rankdata(arr, method="average") / float(arr.size)
        return ranks.astype(np.float32)
    if arr.ndim == 2:
        if arr.shape[1] == 0:
            raise ValueError("Input matrix must have at least one feature column.")
        ranks = rankdata(arr, method="average", axis=1) / float(arr.shape[1])
        return ranks.astype(np.float32)
    raise ValueError(f"Expected 1D or 2D array, got shape {arr.shape}.")


def infer_biological_sex(
    expr_by_gene: dict[str, float],
    min_signal: float = 0.5,
) -> dict[str, Any]:
    """Infer donor biological sex from RNA-seq linear TPM marker expression."""
    lookup: dict[str, float] = {}
    for key, val in expr_by_gene.items():
        if val is None:
            continue
        fval = float(val)
        if np.isfinite(fval):
            lookup[str(key).strip().upper()] = max(fval, 0.0)

    female_found = [m for m in SEX_FEMALE_MARKERS if m in lookup]
    male_found = [m for m in SEX_MALE_MARKERS if m in lookup]
    markers_found = {"female": female_found, "male": male_found}

    if not female_found and not male_found:
        return {
            "predicted_sex": "unknown",
            "female_score": None,
            "male_score": None,
            "log_ratio": None,
            "markers_found": markers_found,
        }

    female_vals = [lookup[m] for m in female_found]
    male_vals = [lookup[m] for m in male_found]
    max_signal = max(female_vals + male_vals)

    female_score = float(np.mean(np.log1p(female_vals))) if female_vals else 0.0
    male_score = float(np.mean(np.log1p(male_vals))) if male_vals else 0.0
    log_ratio = female_score - male_score

    if max_signal < min_signal:
        predicted_sex = "unknown"
    elif log_ratio >= 0.5:
        predicted_sex = "female"
    elif log_ratio <= -0.5:
        predicted_sex = "male"
    else:
        predicted_sex = "ambiguous"

    return {
        "predicted_sex": predicted_sex,
        "female_score": round(female_score, 4),
        "male_score": round(male_score, 4),
        "log_ratio": round(log_ratio, 4),
        "markers_found": markers_found,
    }


def tiled_self_attention(
    q: Any,
    k: Any,
    v: Any,
    scale: float,
    block_size: int = 256,
) -> Any:
    """Compute exact scaled dot-product attention in query blocks to avoid O(N^2) RAM."""
    import torch

    if block_size <= 0:
        raise ValueError("block_size must be positive.")
    batch, heads, q_len, _ = q.shape
    v_dim = v.shape[-1]
    out = torch.empty((batch, heads, q_len, v_dim), dtype=q.dtype, device=q.device)
    k_t = k.transpose(-2, -1)
    for start in range(0, q_len, block_size):
        end = min(start + block_size, q_len)
        scores = torch.matmul(q[:, :, start:end, :], k_t) * scale
        probs = torch.softmax(scores, dim=-1)
        out[:, :, start:end, :] = torch.matmul(probs, v)
    return out
