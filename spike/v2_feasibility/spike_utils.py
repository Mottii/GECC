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


def strip_ensembl_version(gene_id: str) -> str:
    """Normalize a versioned Ensembl gene identifier (e.g. ENSG...14 -> ENSG...)."""
    return str(gene_id).strip().upper().split(".", 1)[0]


def select_top_reo_pairs(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_pairs_per_class: int = 30,
    top_candidate_genes: int = 400,
) -> np.ndarray:
    """Select discriminative high-vs-low gene pairs strictly on training data."""
    X_arr = np.asarray(X_train, dtype=np.float32)
    y_arr = np.asarray(y_train)
    if X_arr.ndim != 2:
        raise ValueError(f"Expected 2D X_train array, got shape {X_arr.shape}.")
    n_samples, n_genes = X_arr.shape
    if n_samples == 0 or n_genes < 2:
        raise ValueError("X_train must contain samples and at least 2 gene columns.")
    if n_pairs_per_class <= 0:
        raise ValueError("n_pairs_per_class must be positive.")

    X_rank = within_sample_percentile_rank(X_arr)
    classes = np.unique(y_arr)
    m = max(1, min(top_candidate_genes // 2, n_genes // 2))

    selected_pairs: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()

    for cls in classes:
        in_mask = y_arr == cls
        if not np.any(in_mask) or np.all(in_mask):
            continue
        mean_in = X_rank[in_mask].mean(axis=0)
        mean_out = X_rank[~in_mask].mean(axis=0)
        diff = mean_in - mean_out

        high_idx = np.argsort(diff)[::-1][:m]
        low_idx = np.argsort(diff)[:m]

        added = 0
        for h_gene, l_gene in zip(high_idx, low_idx):
            pair = (int(h_gene), int(l_gene))
            if pair[0] == pair[1] or pair in seen:
                continue
            seen.add(pair)
            selected_pairs.append(pair)
            added += 1
            if added >= n_pairs_per_class:
                break

        # If deduplication reduced pairs below quota, add staggered contrasting pairs
        if added < n_pairs_per_class:
            for offset in range(1, min(m, 8)):
                if added >= n_pairs_per_class:
                    break
                for pos in range(m):
                    h_gene = int(high_idx[pos])
                    l_gene = int(low_idx[(pos + offset) % m])
                    pair = (h_gene, l_gene)
                    if pair[0] == pair[1] or pair in seen:
                        continue
                    seen.add(pair)
                    selected_pairs.append(pair)
                    added += 1
                    if added >= n_pairs_per_class:
                        break

    if not selected_pairs:
        return np.empty((0, 2), dtype=np.int32)
    return np.asarray(selected_pairs, dtype=np.int32)


def within_sample_reo_features(
    matrix: np.ndarray,
    pair_indices: np.ndarray,
) -> np.ndarray:
    """Compute scale-invariant Relative Expression Ordering features (gene_i > gene_j)."""
    arr = np.asarray(matrix, dtype=np.float32)
    pairs = np.asarray(pair_indices, dtype=np.int32)
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError(f"pair_indices must have shape (K, 2), got {pairs.shape}.")

    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D array, got shape {arr.shape}.")

    if pairs.shape[0] == 0:
        out = np.empty((arr.shape[0], 0), dtype=np.float32)
        return out[0] if is_1d else out

    a = arr[:, pairs[:, 0]]
    b = arr[:, pairs[:, 1]]
    out = np.where(a > b, 1.0, np.where(a < b, 0.0, 0.5)).astype(np.float32)
    return out[0] if is_1d else out


def softmax_numpy(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable row-wise softmax over temperature-scaled logits."""
    arr = np.asarray(logits, dtype=np.float64)
    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr.reshape(1, -1)
    temp = max(float(temperature), 1e-3)
    scaled = arr / temp
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    probs = exp_vals / np.sum(exp_vals, axis=1, keepdims=True)
    return probs[0] if is_1d else probs


def compute_calibration_metrics(
    probs: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 15,
) -> dict[str, float]:
    """Compute NLL, ECE, Top-1 accuracy, Top-3 accuracy, and Macro-F1."""
    from sklearn.metrics import f1_score

    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    if p.ndim != 2:
        raise ValueError(f"Expected 2D probability array, got shape {p.shape}.")
    n_samples, n_classes = p.shape
    if n_samples == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")

    eps = 1e-12
    p_clipped = np.clip(p, eps, 1.0)
    p_clipped = p_clipped / np.sum(p_clipped, axis=1, keepdims=True)

    row_idx = np.arange(n_samples)
    nll = float(-np.mean(np.log(p_clipped[row_idx, y])))

    confidences = np.max(p_clipped, axis=1)
    preds = np.argmax(p_clipped, axis=1)
    accuracies = (preds == y).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        if np.any(mask):
            weight = float(np.sum(mask)) / float(n_samples)
            ece += weight * abs(float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask])))

    top1_acc = float(np.mean(accuracies))
    k_top = min(3, n_classes)
    topk_preds = np.argsort(p_clipped, axis=1)[:, -k_top:]
    top3_acc = float(np.mean([y[i] in topk_preds[i] for i in range(n_samples)]))
    macro_f1 = float(f1_score(y, preds, average="macro", zero_division=0))

    return {
        "nll": round(nll, 6),
        "ece": round(float(ece), 6),
        "top1_acc": round(top1_acc, 6),
        "top3_acc": round(top3_acc, 6),
        "macro_f1": round(macro_f1, 6),
    }


def fit_temperature_scaling(
    logits: np.ndarray,
    y_true: np.ndarray,
) -> dict[str, float]:
    """Fit unconstrained log(T) temperature scaling by minimizing validation NLL."""
    from scipy.optimize import minimize

    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    row_idx = np.arange(z.shape[0])

    before_probs = softmax_numpy(z, temperature=1.0)
    before_metrics = compute_calibration_metrics(before_probs, y)

    def _nll_obj(log_t_arr: np.ndarray) -> float:
        temp = float(np.exp(log_t_arr[0]))
        probs = softmax_numpy(z, temperature=temp)
        p_true = np.clip(probs[row_idx, y], 1e-12, 1.0)
        return float(-np.mean(np.log(p_true)))

    res = minimize(
        _nll_obj,
        x0=np.array([0.0], dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(-4.0, 4.0)],
    )
    best_temp = float(np.exp(res.x[0]))
    after_probs = softmax_numpy(z, temperature=best_temp)
    after_metrics = compute_calibration_metrics(after_probs, y)

    return {
        "temperature": round(best_temp, 6),
        "nll_before": before_metrics["nll"],
        "nll_after": after_metrics["nll"],
        "ece_before": before_metrics["ece"],
        "ece_after": after_metrics["ece"],
    }
