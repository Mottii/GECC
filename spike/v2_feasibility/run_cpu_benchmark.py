"""Job 2 (CPU-only, 0 GPU hrs): Full 19,131-sample Naive vs. Rank vs. REO + QC benchmark."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spike.v2_feasibility.spike_utils import (
    compute_calibration_metrics,
    fit_temperature_scaling,
    infer_biological_sex,
    select_top_reo_pairs,
    softmax_numpy,
    toil_log2_to_linear_tpm,
    within_sample_percentile_rank,
    within_sample_reo_features,
)

DEFAULT_DATA_CANDIDATES = (
    Path("/kaggle/input/detectai-stage2-01-prepare-data"),
    Path("/kaggle/input/detectai-toil-geo-v2"),
    Path("data/spike"),
)


def auto_discover_data_dir(explicit_dir: Path | None) -> Path:
    if explicit_dir is not None:
        return Path(explicit_dir)
    for candidate in DEFAULT_DATA_CANDIDATES:
        if (candidate / "toil_harmonized.npz").exists():
            return candidate
    raise FileNotFoundError(
        "Could not locate toil_harmonized.npz. Pass --data-dir explicitly."
    )


def build_toil_splits(
    metadata_df: pd.DataFrame,
    min_class_count: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Build deterministic stratified train/val/test splits plus held-out TCGA solid normals."""
    is_solid_normal = metadata_df["is_tcga_solid_normal"].astype(bool).to_numpy()
    solid_normal_idx = np.where(is_solid_normal)[0]

    eligible_mask = ~is_solid_normal
    counts = metadata_df.loc[eligible_mask, "cohort_label"].value_counts()
    valid_classes = sorted(counts[counts >= min_class_count].index.tolist())
    if len(valid_classes) < 2:
        raise ValueError(
            f"Need at least 2 classes with >= {min_class_count} samples, got {valid_classes}."
        )

    keep_mask = eligible_mask & metadata_df["cohort_label"].isin(valid_classes).to_numpy()
    eligible_idx = np.where(keep_mask)[0]
    label_to_idx = {cls: i for i, cls in enumerate(valid_classes)}
    y_eligible = np.asarray(
        [label_to_idx[c] for c in metadata_df.iloc[eligible_idx]["cohort_label"]],
        dtype=np.int64,
    )

    train_idx, temp_idx, y_train, y_temp = train_test_split(
        eligible_idx,
        y_eligible,
        test_size=0.30,
        stratify=y_eligible,
        random_state=seed,
    )
    val_idx, test_idx, y_val, y_test = train_test_split(
        temp_idx,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=seed,
    )

    tumor_class_indices = [
        i for i, cls in enumerate(valid_classes)
        if cls.startswith("TCGA-") or cls.startswith("TARGET-")
    ]

    return {
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "solid_normal_idx": solid_normal_idx,
        "class_names": valid_classes,
        "label_to_idx": label_to_idx,
        "tumor_class_indices": tumor_class_indices,
    }


def get_classifier_logits(model: Any, X: np.ndarray) -> np.ndarray:
    """Return 2D (N, C) logits or log-probabilities safely for both binary and multiclass heads."""
    if hasattr(model, "decision_function"):
        raw = np.asarray(model.decision_function(X), dtype=np.float64)
        if raw.ndim == 1:
            return np.column_stack([-raw * 0.5, raw * 0.5])
        return raw
    probs = np.clip(np.asarray(model.predict_proba(X), dtype=np.float64), 1e-12, 1.0)
    return np.log(probs)


def evaluate_external_geo_probs(
    probs: np.ndarray,
    meta_df: pd.DataFrame,
    label_to_idx: dict[str, int],
    tumor_class_indices: list[int],
) -> dict[str, Any]:
    """Evaluate calibrated N=1 class probabilities against a GEO cohort's tumor/normal labels."""
    tumor_idx_list: list[int] = []
    tumor_true_y: list[int] = []
    for i, row in enumerate(meta_df.itertuples(index=False)):
        cohort = str(getattr(row, "expected_cohort", "unknown"))
        if getattr(row, "is_tumor", None) is True and cohort in label_to_idx:
            tumor_idx_list.append(i)
            tumor_true_y.append(label_to_idx[cohort])

    metrics: dict[str, Any] = {"n_total": int(len(meta_df)), "n_eval_tumors": len(tumor_idx_list)}
    if tumor_idx_list:
        tumor_metrics = compute_calibration_metrics(
            probs[tumor_idx_list],
            np.asarray(tumor_true_y, dtype=np.int64),
        )
        metrics.update(tumor_metrics)
    else:
        metrics.update({"top1_acc": None, "top3_acc": None, "macro_f1": None, "nll": None, "ece": None})

    # Tumor-vs-normal contamination AUROC if both tumor and normal samples exist
    is_tumor_col = meta_df["is_tumor"]
    known_mask = is_tumor_col.isin([True, False]).to_numpy()
    if np.any(known_mask) and tumor_class_indices:
        y_bin = is_tumor_col.iloc[np.where(known_mask)[0]].astype(bool).astype(int).to_numpy()
        p_tumor = np.sum(probs[known_mask][:, tumor_class_indices], axis=1)
        if len(np.unique(y_bin)) == 2:
            metrics["tumor_vs_normal_auroc"] = round(float(roc_auc_score(y_bin, p_tumor)), 6)
        else:
            metrics["tumor_vs_normal_auroc"] = None
        if np.any(y_bin == 0):
            metrics["normal_false_tumor_rate_at_0_5"] = round(float(np.mean(p_tumor[y_bin == 0] >= 0.5)), 6)
        else:
            metrics["normal_false_tumor_rate_at_0_5"] = None
    else:
        metrics["tumor_vs_normal_auroc"] = None
        metrics["normal_false_tumor_rate_at_0_5"] = None

    return metrics


def _load_geo_cohorts(data_dir: Path) -> dict[str, tuple[np.ndarray, pd.DataFrame]]:
    manifest_path = data_dir / "geo_manifest.json"
    cohorts: dict[str, tuple[np.ndarray, pd.DataFrame]] = {}
    if not manifest_path.exists():
        return cohorts
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for gse, info in manifest.get("cohorts", {}).items():
        if info.get("status") != "ok":
            continue
        npz_path = data_dir / f"geo_{gse}.npz"
        meta_path = data_dir / f"geo_{gse}_metadata.csv"
        if npz_path.exists() and meta_path.exists():
            with np.load(npz_path, allow_pickle=False) as arc:
                X_tpm = arc["X_tpm"].astype(np.float32)
            meta = pd.read_csv(meta_path)
            cohorts[gse] = (X_tpm, meta)
    return cohorts


def _evaluate_sex_qc(
    X_tpm: np.ndarray,
    true_sex_series: pd.Series,
    sex_marker_indices: dict[str, int | None],
) -> dict[str, Any]:
    active_markers = {k: v for k, v in sex_marker_indices.items() if v is not None}
    if not active_markers:
        return {"n_known": 0, "n_called": 0, "accuracy": None}

    y_true: list[str] = []
    y_pred: list[str] = []
    n_unknown = 0
    for i, truth in enumerate(true_sex_series.astype(str).str.lower()):
        if truth not in ("male", "female"):
            continue
        marker_expr = {sym: float(X_tpm[i, idx]) for sym, idx in active_markers.items()}
        pred = infer_biological_sex(marker_expr)["predicted_sex"]
        if pred in ("male", "female"):
            y_true.append(truth)
            y_pred.append(pred)
        else:
            n_unknown += 1

    if not y_true:
        return {"n_known": n_unknown, "n_called": 0, "accuracy": None}
    correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    return {
        "n_known": len(y_true) + n_unknown,
        "n_called": len(y_true),
        "n_abstained": n_unknown,
        "accuracy": round(float(correct) / float(len(y_true)), 6),
    }


def _compute_centroids(X_rank_train: np.ndarray, y_train: np.ndarray, n_classes: int) -> np.ndarray:
    centroids = np.zeros((n_classes, X_rank_train.shape[1]), dtype=np.float32)
    for cls in range(n_classes):
        mask = y_train == cls
        if np.any(mask):
            vec = X_rank_train[mask].mean(axis=0)
            norm = float(np.linalg.norm(vec))
            centroids[cls] = vec / max(norm, 1e-12)
    return centroids


def _min_cosine_distance(X_rank: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X_rank, axis=1, keepdims=True)
    X_norm = X_rank / np.maximum(norms, 1e-12)
    sims = X_norm @ centroids.T
    return (1.0 - np.max(sims, axis=1)).astype(np.float32)


def _aggregate_external_metrics(per_cohort: dict[str, dict[str, Any]]) -> dict[str, float | None]:
    top1 = [v["top1_acc"] for v in per_cohort.values() if v.get("top1_acc") is not None]
    top3 = [v["top3_acc"] for v in per_cohort.values() if v.get("top3_acc") is not None]
    macro_f1 = [v["macro_f1"] for v in per_cohort.values() if v.get("macro_f1") is not None]
    auroc = [v["tumor_vs_normal_auroc"] for v in per_cohort.values() if v.get("tumor_vs_normal_auroc") is not None]
    return {
        "mean_top1_acc": round(float(np.mean(top1)), 6) if top1 else None,
        "mean_top3_acc": round(float(np.mean(top3)), 6) if top3 else None,
        "mean_macro_f1": round(float(np.mean(macro_f1)), 6) if macro_f1 else None,
        "mean_tumor_vs_normal_auroc": round(float(np.mean(auroc)), 6) if auroc else None,
    }


def render_feasibility_markdown(report: dict[str, Any]) -> str:
    """Render clean FEASIBILITY_REPORT.md covering CPU models, optional BulkRNABert, and GO/PIVOT gates."""
    lines = [
        "# DetectAI v2 — Stage 2 Cross-Cohort Feasibility Report",
        "",
        "## Model Comparison (`N = 1`, Zero Test-Set `ComBat`)",
        "",
        "| Model | Toil Test Top-1 | Toil Test Macro-F1 | Calib T | External GEO Mean Top-1 | External GEO Mean Top-3 | Tumor-vs-Normal AUROC | Latency (ms/sample) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    def _fmt(val: Any, pct: bool = False) -> str:
        if val is None:
            return "—"
        if pct:
            return f"{float(val) * 100:.2f}%"
        return f"{float(val):.4f}"

    for name, m in report.get("models", {}).items():
        tt = m.get("toil_test", {})
        ext = m.get("external_aggregate", {})
        lat = m.get("latency_ms_per_sample")
        lat_str = f"{float(lat):.1f}" if lat is not None else "—"
        lines.append(
            f"| `{name}` | {_fmt(tt.get('top1_acc'), True)} | {_fmt(tt.get('macro_f1'))} | "
            f"{_fmt(m.get('temperature'))} | {_fmt(ext.get('mean_top1_acc'), True)} | "
            f"{_fmt(ext.get('mean_top3_acc'), True)} | {_fmt(ext.get('mean_tumor_vs_normal_auroc'))} | {lat_str} |"
        )

    lines.extend(["", "## Sample Truth & QC Benchmarks", ""])
    qc = report.get("qc_benchmarks", {})
    lines.append(f"- **Toil RNA-only Sex QC Accuracy:** `{qc.get('toil_sex_qc', {}).get('accuracy')}` ({qc.get('toil_sex_qc', {}).get('n_called', 0)} called)")
    lines.append(f"- **TCGA Solid-Normal vs. Primary Tumor AUROC (`rank_lr`):** `{qc.get('tcga_solid_normal_auroc')}`")
    ood = qc.get("ood_checks", {})
    lines.append(f"- **OOD Threshold (val p99 cosine dist):** `{ood.get('threshold')}`")
    lines.append(f"- **Synthetic Corruption Detection:** zero=`{ood.get('zero_vector_flagged')}`, uniform_noise=`{ood.get('uniform_noise_flagged')}`, shuffled=`{ood.get('shuffled_vector_flagged')}`")
    lines.append(f"- **External GEO Tumor False-Positive OOD Rate:** `{ood.get('external_geo_fp_rate')}`")

    lines.extend(["", "## Decision Gates", "", "| Gate | Result | Status |", "| :--- | :---: | :---: |"])
    for gate_name, g in report.get("gates", {}).items():
        lines.append(f"| {gate_name} | {g.get('value')} | **{g.get('status')}** |")
    lines.append("")
    return "\n".join(lines)


def _evaluate_cpu_gates(report: dict[str, Any]) -> dict[str, dict[str, str]]:
    models = report["models"]
    naive_top1 = (models.get("naive_standardscaler_lr", {}).get("external_aggregate", {}).get("mean_top1_acc"))
    best_candidates = [
        (name, m.get("external_aggregate", {}).get("mean_top1_acc"), m.get("external_aggregate", {}).get("mean_top3_acc"))
        for name, m in models.items()
        if name != "naive_standardscaler_lr"
    ]
    best_candidates = [c for c in best_candidates if c[1] is not None]
    if best_candidates:
        best_name, best_top1, best_top3 = max(best_candidates, key=lambda x: x[1])
        ext_ok = best_top1 >= 0.85 and (best_top3 or 0.0) >= 0.92 and (naive_top1 is None or best_top1 >= naive_top1)
        ext_gate = {
            "value": f"{best_name}: Top-1={best_top1 * 100:.1f}%, Top-3={(best_top3 or 0.0) * 100:.1f}%",
            "status": "GO" if ext_ok else "PIVOT",
        }
    else:
        ext_gate = {"value": "no external tumor labels", "status": "PENDING"}

    auroc_vals = [
        m.get("external_aggregate", {}).get("mean_tumor_vs_normal_auroc")
        for m in models.values()
        if m.get("external_aggregate", {}).get("mean_tumor_vs_normal_auroc") is not None
    ]
    solid_auroc = report["qc_benchmarks"].get("tcga_solid_normal_auroc")
    best_auroc = max(auroc_vals) if auroc_vals else solid_auroc
    if best_auroc is not None:
        tn_gate = {"value": f"AUROC={best_auroc:.3f}", "status": "GO" if best_auroc >= 0.90 else "PIVOT"}
    else:
        tn_gate = {"value": "N/A", "status": "PENDING"}

    sex_acc = report["qc_benchmarks"].get("toil_sex_qc", {}).get("accuracy")
    if sex_acc is not None:
        sex_gate = {"value": f"{sex_acc * 100:.2f}%", "status": "GO" if sex_acc >= 0.98 else "PIVOT"}
    else:
        sex_gate = {"value": "N/A", "status": "PENDING"}

    lat = models.get("rank_lr", {}).get("latency_ms_per_sample")
    lat_gate = {
        "value": f"{lat:.1f} ms/sample" if lat is not None else "N/A",
        "status": "GO" if (lat is not None and lat < 2000.0) else "PIVOT",
    }

    return {
        "External GEO Tumor Origin": ext_gate,
        "Tumor-vs-Normal Separation": tn_gate,
        "RNA-Only Sex Check": sex_gate,
        "Single-Sample CPU Speed": lat_gate,
    }


def run_cpu_benchmark(
    data_dir: Path,
    output_dir: Path,
    *,
    min_class_count: int = 10,
    n_pairs_per_class: int = 25,
    seed: int = 42,
) -> dict[str, Any]:
    """Run complete Job 2 CPU benchmark across UCSC Toil and aligned external GEO cohorts."""
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with np.load(data_dir / "toil_harmonized.npz", allow_pickle=False) as arc:
        X_log2 = arc["X_log2"].astype(np.float32)
    meta_df = pd.read_csv(data_dir / "toil_metadata.csv")
    gene_map = json.loads((data_dir / "toil_gene_map.json").read_text(encoding="utf-8"))
    sex_marker_indices: dict[str, int | None] = gene_map.get("sex_marker_indices", {})

    splits = build_toil_splits(meta_df, min_class_count=min_class_count, seed=seed)
    train_idx = splits["train_idx"]
    val_idx = splits["val_idx"]
    test_idx = splits["test_idx"]
    y_train, y_val, y_test = splits["y_train"], splits["y_val"], splits["y_test"]
    solid_normal_idx = splits["solid_normal_idx"]
    class_names = splits["class_names"]
    label_to_idx = splits["label_to_idx"]
    tumor_class_indices = splits["tumor_class_indices"]

    geo_cohorts = _load_geo_cohorts(data_dir)
    models_report: dict[str, Any] = {}

    # 1. Baseline: Naive StandardScaler(log2(TPM)) + Logistic Regression
    scaler = StandardScaler()
    X_tr_naive = scaler.fit_transform(X_log2[train_idx])
    X_va_naive = scaler.transform(X_log2[val_idx])
    X_te_naive = scaler.transform(X_log2[test_idx])
    naive_clf = LogisticRegression(max_iter=500, C=1.0, random_state=seed)
    naive_clf.fit(X_tr_naive, y_train)
    naive_cal = fit_temperature_scaling(get_classifier_logits(naive_clf, X_va_naive), y_val)
    naive_test_probs = softmax_numpy(get_classifier_logits(naive_clf, X_te_naive), temperature=naive_cal["temperature"])
    naive_ext: dict[str, dict[str, Any]] = {}
    for gse, (g_tpm, g_meta) in geo_cohorts.items():
        g_log2 = np.log2(np.maximum(g_tpm, 0.0) + np.float32(0.001)).astype(np.float32)
        g_scaled = scaler.transform(g_log2)
        g_probs = softmax_numpy(get_classifier_logits(naive_clf, g_scaled), temperature=naive_cal["temperature"])
        naive_ext[gse] = evaluate_external_geo_probs(g_probs, g_meta, label_to_idx, tumor_class_indices)
    models_report["naive_standardscaler_lr"] = {
        "temperature": naive_cal["temperature"],
        "calibration": naive_cal,
        "toil_test": compute_calibration_metrics(naive_test_probs, y_test),
        "external_cohorts": naive_ext,
        "external_aggregate": _aggregate_external_metrics(naive_ext),
        "latency_ms_per_sample": None,
    }
    del X_tr_naive, X_va_naive, X_te_naive, scaler, naive_clf
    gc.collect()

    # Convert to linear TPM once for Rank / REO / Sex QC
    X_tpm = toil_log2_to_linear_tpm(X_log2)
    del X_log2
    gc.collect()

    # 2. Candidate: Within-Sample Percentile Rank + L2 Logistic Regression
    X_rank_tr = within_sample_percentile_rank(X_tpm[train_idx])
    X_rank_va = within_sample_percentile_rank(X_tpm[val_idx])
    X_rank_te = within_sample_percentile_rank(X_tpm[test_idx])

    rank_lr = LogisticRegression(max_iter=500, C=1.0, random_state=seed)
    rank_lr.fit(X_rank_tr, y_train)
    rank_cal = fit_temperature_scaling(get_classifier_logits(rank_lr, X_rank_va), y_val)
    rank_test_probs = softmax_numpy(get_classifier_logits(rank_lr, X_rank_te), temperature=rank_cal["temperature"])

    geo_ranks: dict[str, np.ndarray] = {}
    rank_ext: dict[str, dict[str, Any]] = {}
    for gse, (g_tpm, g_meta) in geo_cohorts.items():
        g_rank = within_sample_percentile_rank(g_tpm)
        geo_ranks[gse] = g_rank
        g_probs = softmax_numpy(get_classifier_logits(rank_lr, g_rank), temperature=rank_cal["temperature"])
        rank_ext[gse] = evaluate_external_geo_probs(g_probs, g_meta, label_to_idx, tumor_class_indices)

    # Tumor-vs-Normal AUROC on held-out TCGA solid normals vs Toil primary test tumors
    tcga_solid_normal_auroc = None
    if solid_normal_idx.size > 0 and tumor_class_indices:
        X_rank_sn = within_sample_percentile_rank(X_tpm[solid_normal_idx])
        sn_probs = softmax_numpy(get_classifier_logits(rank_lr, X_rank_sn), temperature=rank_cal["temperature"])
        test_is_tumor = meta_df.iloc[test_idx]["is_tumor"].astype(bool).to_numpy()
        p_tumor_test = np.sum(rank_test_probs[test_is_tumor][:, tumor_class_indices], axis=1)
        p_tumor_sn = np.sum(sn_probs[:, tumor_class_indices], axis=1)
        if p_tumor_test.size > 0 and p_tumor_sn.size > 0:
            y_bin = np.concatenate([np.ones(p_tumor_test.size), np.zeros(p_tumor_sn.size)])
            scores = np.concatenate([p_tumor_test, p_tumor_sn])
            tcga_solid_normal_auroc = round(float(roc_auc_score(y_bin, scores)), 6)

    # OOD checks in rank space
    centroids = _compute_centroids(X_rank_tr, y_train, len(class_names))
    val_dists = _min_cosine_distance(X_rank_va, centroids)
    ood_threshold = float(np.percentile(val_dists, 99))

    rng = np.random.default_rng(seed)
    n_genes = X_tpm.shape[1]
    zero_vec = np.zeros((1, n_genes), dtype=np.float32)
    noise_vec = rng.uniform(0.0, 100.0, size=(1, n_genes)).astype(np.float32)
    shuffled_vec = rng.permutation(X_tpm[test_idx[0]]).reshape(1, -1)

    zero_ood = bool(_min_cosine_distance(within_sample_percentile_rank(zero_vec), centroids)[0] > ood_threshold)
    noise_ood = bool(_min_cosine_distance(within_sample_percentile_rank(noise_vec), centroids)[0] > ood_threshold)
    shuffled_ood = bool(_min_cosine_distance(within_sample_percentile_rank(shuffled_vec), centroids)[0] > ood_threshold)

    ext_fp_flags: list[bool] = []
    for gse, g_rank in geo_ranks.items():
        g_meta = geo_cohorts[gse][1]
        t_mask = g_meta["is_tumor"].isin([True]).to_numpy()
        if np.any(t_mask):
            g_dists = _min_cosine_distance(g_rank[t_mask], centroids)
            ext_fp_flags.extend((g_dists > ood_threshold).tolist())

    # Single-sample N=1 CPU latency timing (rank + LR + calibration + OOD + sex QC)
    active_sex = {k: v for k, v in sex_marker_indices.items() if v is not None}
    latencies_ms: list[float] = []
    for i in range(min(10, test_idx.size)):
        sample_vec = X_tpm[test_idx[i]]
        t0 = time.perf_counter()
        r_vec = within_sample_percentile_rank(sample_vec).reshape(1, -1)
        _ = softmax_numpy(get_classifier_logits(rank_lr, r_vec), temperature=rank_cal["temperature"])
        _ = _min_cosine_distance(r_vec, centroids)
        if active_sex:
            _ = infer_biological_sex({s: float(sample_vec[idx]) for s, idx in active_sex.items()})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    rank_lr_latency_ms = round(float(np.median(latencies_ms)), 3)

    models_report["rank_lr"] = {
        "temperature": rank_cal["temperature"],
        "calibration": rank_cal,
        "toil_test": compute_calibration_metrics(rank_test_probs, y_test),
        "external_cohorts": rank_ext,
        "external_aggregate": _aggregate_external_metrics(rank_ext),
        "latency_ms_per_sample": rank_lr_latency_ms,
    }

    # 3. Candidate: Within-Sample Rank (Top-2,000 variance on train) + HistGradientBoosting
    k_hgb = min(2000, n_genes)
    gene_vars = np.var(X_rank_tr, axis=0)
    hgb_cols = np.argsort(gene_vars)[::-1][:k_hgb]
    hgb_clf = HistGradientBoostingClassifier(max_iter=100, max_depth=6, random_state=seed)
    hgb_clf.fit(X_rank_tr[:, hgb_cols], y_train)
    hgb_cal = fit_temperature_scaling(get_classifier_logits(hgb_clf, X_rank_va[:, hgb_cols]), y_val)
    hgb_test_probs = softmax_numpy(get_classifier_logits(hgb_clf, X_rank_te[:, hgb_cols]), temperature=hgb_cal["temperature"])
    hgb_ext: dict[str, dict[str, Any]] = {}
    for gse, g_rank in geo_ranks.items():
        g_probs = softmax_numpy(get_classifier_logits(hgb_clf, g_rank[:, hgb_cols]), temperature=hgb_cal["temperature"])
        hgb_ext[gse] = evaluate_external_geo_probs(g_probs, geo_cohorts[gse][1], label_to_idx, tumor_class_indices)
    models_report["rank_hgb"] = {
        "temperature": hgb_cal["temperature"],
        "calibration": hgb_cal,
        "toil_test": compute_calibration_metrics(hgb_test_probs, y_test),
        "external_cohorts": hgb_ext,
        "external_aggregate": _aggregate_external_metrics(hgb_ext),
        "latency_ms_per_sample": None,
    }
    del X_rank_tr, X_rank_va, X_rank_te, hgb_clf
    gc.collect()

    # 4. Candidate: Within-Sample REO Gene-Pairs + Logistic Regression
    reo_pairs = select_top_reo_pairs(X_tpm[train_idx], y_train, n_pairs_per_class=n_pairs_per_class)
    X_reo_tr = within_sample_reo_features(X_tpm[train_idx], reo_pairs)
    X_reo_va = within_sample_reo_features(X_tpm[val_idx], reo_pairs)
    X_reo_te = within_sample_reo_features(X_tpm[test_idx], reo_pairs)
    reo_lr = LogisticRegression(max_iter=500, C=1.0, random_state=seed)
    reo_lr.fit(X_reo_tr, y_train)
    reo_cal = fit_temperature_scaling(get_classifier_logits(reo_lr, X_reo_va), y_val)
    reo_test_probs = softmax_numpy(get_classifier_logits(reo_lr, X_reo_te), temperature=reo_cal["temperature"])
    reo_ext: dict[str, dict[str, Any]] = {}
    for gse, (g_tpm, g_meta) in geo_cohorts.items():
        g_reo = within_sample_reo_features(g_tpm, reo_pairs)
        g_probs = softmax_numpy(get_classifier_logits(reo_lr, g_reo), temperature=reo_cal["temperature"])
        reo_ext[gse] = evaluate_external_geo_probs(g_probs, g_meta, label_to_idx, tumor_class_indices)
    models_report["reo_lr"] = {
        "n_pairs": int(reo_pairs.shape[0]),
        "temperature": reo_cal["temperature"],
        "calibration": reo_cal,
        "toil_test": compute_calibration_metrics(reo_test_probs, y_test),
        "external_cohorts": reo_ext,
        "external_aggregate": _aggregate_external_metrics(reo_ext),
        "latency_ms_per_sample": None,
    }

    # Sex QC evaluation (Toil + external GEO cohorts with known sex)
    toil_sex_qc = _evaluate_sex_qc(X_tpm, meta_df["gender"], sex_marker_indices)
    geo_sex_qc = {
        gse: _evaluate_sex_qc(g_tpm, g_meta["sex"], sex_marker_indices)
        for gse, (g_tpm, g_meta) in geo_cohorts.items()
        if "sex" in g_meta.columns
    }

    report: dict[str, Any] = {
        "stage": "cpu_benchmark",
        "seed": seed,
        "n_toil_samples": int(len(meta_df)),
        "n_genes": int(n_genes),
        "n_classes": len(class_names),
        "class_names": class_names,
        "split_sizes": {
            "train": int(train_idx.size),
            "val": int(val_idx.size),
            "test": int(test_idx.size),
            "tcga_solid_normals": int(solid_normal_idx.size),
        },
        "models": models_report,
        "qc_benchmarks": {
            "toil_sex_qc": toil_sex_qc,
            "external_geo_sex_qc": geo_sex_qc,
            "tcga_solid_normal_auroc": tcga_solid_normal_auroc,
            "ood_checks": {
                "threshold": round(ood_threshold, 6),
                "zero_vector_flagged": zero_ood,
                "uniform_noise_flagged": noise_ood,
                "shuffled_vector_flagged": shuffled_ood,
                "external_geo_fp_rate": round(float(np.mean(ext_fp_flags)), 6) if ext_fp_flags else None,
            },
        },
    }
    report["gates"] = _evaluate_cpu_gates(report)

    report_path = output_dir / "cpu_benchmark_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_path = output_dir / "FEASIBILITY_REPORT.md"
    md_path.write_text(render_feasibility_markdown(report), encoding="utf-8")

    joblib.dump(
        {
            "model": rank_lr,
            "class_names": class_names,
            "temperature": rank_cal["temperature"],
            "centroids": centroids,
            "ood_threshold": ood_threshold,
            "sex_marker_indices": sex_marker_indices,
            "seed": seed,
        },
        output_dir / "rank_lr_baseline.joblib",
    )

    print(md_path.read_text(encoding="utf-8"), flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Job 2 CPU-only full cross-cohort benchmark.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("data/spike"))
    parser.add_argument("--min-class-count", type=int, default=10)
    parser.add_argument("--n-pairs-per-class", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_dir = auto_discover_data_dir(args.data_dir)
    run_cpu_benchmark(
        data_dir=data_dir,
        output_dir=args.output_dir,
        min_class_count=args.min_class_count,
        n_pairs_per_class=args.n_pairs_per_class,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
