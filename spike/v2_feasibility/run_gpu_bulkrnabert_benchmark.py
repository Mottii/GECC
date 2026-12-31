"""Job 3 (GPU T4 x2): Tiled-attention FP16 BulkRNABert cross-cohort benchmark & report merger."""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spike.v2_feasibility.run_cpu_benchmark import (
    _aggregate_external_metrics,
    _load_geo_cohorts,
    auto_discover_data_dir,
    build_toil_splits,
    evaluate_external_geo_probs,
    get_classifier_logits,
    render_feasibility_markdown,
)
from spike.v2_feasibility.spike_utils import (
    compute_calibration_metrics,
    fit_temperature_scaling,
    linear_tpm_to_bulkrnabert_log10,
    softmax_numpy,
    toil_log2_to_linear_tpm,
)

DEFAULT_CPU_REPORT_CANDIDATES = (
    Path("/kaggle/input/detectai-stage2-02-cpu-benchmark/cpu_benchmark_report.json"),
    Path("data/spike/cpu_benchmark_report.json"),
)


def auto_discover_cpu_report(explicit_path: Path | None) -> Path | None:
    if explicit_path is not None:
        return Path(explicit_path) if Path(explicit_path).exists() else None
    for cand in DEFAULT_CPU_REPORT_CANDIDATES:
        if cand.exists():
            return cand
    return None


def subsample_stratified(
    indices: np.ndarray,
    labels: np.ndarray,
    max_per_class: int,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically cap samples per class (0 = keep all)."""
    if max_per_class <= 0:
        return indices, labels
    rng = np.random.default_rng(seed)
    chosen_pos: list[int] = []
    for cls in np.unique(labels):
        cls_pos = np.where(labels == cls)[0]
        if cls_pos.size > max_per_class:
            picked = rng.choice(cls_pos, size=max_per_class, replace=False)
            chosen_pos.extend(sorted(int(p) for p in picked))
        else:
            chosen_pos.extend(int(p) for p in cls_pos)
    pos_arr = np.asarray(chosen_pos, dtype=np.int64)
    return indices[pos_arr], labels[pos_arr]


def _embed_shard_on_device(
    X_log10_shard: np.ndarray,
    device_str: str,
    block_size: int,
    use_fp16: bool,
) -> tuple[np.ndarray, list[float]]:
    import torch

    from spike.v2_feasibility.probe_bulkrnabert import (
        _encode_inputs,
        _load_bulkrnabert_artifacts,
        patch_bulkrnabert_tiled_attention,
    )

    device = torch.device(device_str)
    _, tokenizer, model, _, _ = _load_bulkrnabert_artifacts()
    patch_bulkrnabert_tiled_attention(model, block_size=block_size)
    model.to(device)
    model.eval()
    sentinel_mask = torch.tensor(True, device=device)

    embs: list[np.ndarray] = []
    latencies_ms: list[float] = []
    with torch.no_grad():
        for i in range(X_log10_shard.shape[0]):
            t0 = time.perf_counter()
            row = X_log10_shard[i : i + 1, :]
            ids = _encode_inputs(tokenizer, row).to(device)
            if use_fp16 and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = model(ids, attention_mask=sentinel_mask)
            else:
                out = model(ids, attention_mask=sentinel_mask)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            emb_key = "embeddings_4" if "embeddings_4" in out else sorted(out.keys())[0]
            pooled = out[emb_key].float().mean(dim=1).cpu().numpy()[0]
            embs.append(pooled)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            if (i + 1) % 50 == 0 or (i + 1) == X_log10_shard.shape[0]:
                print(f"  [{device_str}] embedded {i + 1}/{X_log10_shard.shape[0]} samples", flush=True)

    return np.vstack(embs).astype(np.float32), latencies_ms


def _check_fp16_parity(sample_log10: np.ndarray, block_size: int) -> tuple[bool, float | None]:
    import torch

    if not torch.cuda.is_available():
        return False, None
    fp32_emb, _ = _embed_shard_on_device(sample_log10, "cuda:0", block_size=block_size, use_fp16=False)
    fp16_emb, _ = _embed_shard_on_device(sample_log10, "cuda:0", block_size=block_size, use_fp16=True)
    if not (np.isfinite(fp16_emb).all() and np.isfinite(fp32_emb).all()):
        return False, None
    diff = float(np.max(np.abs(fp32_emb - fp16_emb)))
    return diff <= 0.05, round(diff, 6)


def extract_bulkrnabert_embeddings(
    X_tpm: np.ndarray,
    *,
    block_size: int = 256,
    use_fp16: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute Layer-4 pooled [256] BulkRNABert embeddings across 1 or 2 T4 GPUs (or CPU fallback)."""
    import torch

    X_log10 = linear_tpm_to_bulkrnabert_log10(X_tpm)
    n_samples = X_log10.shape[0]
    if n_samples == 0:
        return np.empty((0, 256), dtype=np.float32), {"device": "none", "median_ms": None, "fp16_used": False}

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    fp16_used = False
    fp16_diff: float | None = None
    if n_gpus >= 1 and use_fp16:
        parity_slice = X_log10[: min(2, n_samples)]
        fp16_ok, fp16_diff = _check_fp16_parity(parity_slice, block_size=block_size)
        fp16_used = fp16_ok
        print(f"FP16 parity check: ok={fp16_ok}, max_abs_diff={fp16_diff}", flush=True)

    t_wall = time.perf_counter()
    if n_gpus >= 2 and n_samples >= 2:
        devices = [f"cuda:{i}" for i in range(min(2, n_gpus))]
        splits = np.array_split(np.arange(n_samples), len(devices))
        ordered_embs: list[np.ndarray | None] = [None] * len(devices)
        all_latencies: list[float] = []
        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            futs = [
                (slot, pool.submit(_embed_shard_on_device, X_log10[idx], devices[slot], block_size, fp16_used))
                for slot, idx in enumerate(splits)
                if idx.size > 0
            ]
            for slot, fut in futs:
                shard_emb, shard_lat = fut.result()
                ordered_embs[slot] = shard_emb
                all_latencies.extend(shard_lat)
        embs = np.vstack([e for e in ordered_embs if e is not None])
        device_label = f"dual-gpu ({','.join(devices)})"
    elif n_gpus >= 1:
        embs, all_latencies = _embed_shard_on_device(X_log10, "cuda:0", block_size=block_size, use_fp16=fp16_used)
        device_label = f"cuda:0 ({torch.cuda.get_device_name(0)})"
    else:
        embs, all_latencies = _embed_shard_on_device(X_log10, "cpu", block_size=block_size, use_fp16=False)
        device_label = "cpu"

    meta = {
        "device": device_label,
        "fp16_used": fp16_used,
        "fp16_vs_fp32_max_abs_diff": fp16_diff,
        "median_ms": round(float(np.median(all_latencies)), 2) if all_latencies else None,
        "wall_seconds": round(time.perf_counter() - t_wall, 2),
        "n_samples_embedded": int(n_samples),
    }
    return embs, meta


def _merge_and_evaluate_gates(report: dict[str, Any]) -> dict[str, dict[str, str]]:
    models = report.get("models", {})
    naive_top1 = models.get("naive_standardscaler_lr", {}).get("external_aggregate", {}).get("mean_top1_acc")
    candidates = [
        (name, m.get("external_aggregate", {}).get("mean_top1_acc"), m.get("external_aggregate", {}).get("mean_top3_acc"))
        for name, m in models.items()
        if name != "naive_standardscaler_lr"
    ]
    candidates = [c for c in candidates if c[1] is not None]
    if candidates:
        best_name, best_top1, best_top3 = max(candidates, key=lambda x: x[1])
        ok = best_top1 >= 0.85 and (best_top3 or 0.0) >= 0.92 and (naive_top1 is None or best_top1 >= naive_top1)
        ext_gate = {
            "value": f"{best_name}: Top-1={best_top1 * 100:.1f}%, Top-3={(best_top3 or 0.0) * 100:.1f}%",
            "status": "GO" if ok else "PIVOT",
        }
    else:
        ext_gate = {"value": "no external tumor labels", "status": "PENDING"}

    auroc_vals = [
        m.get("external_aggregate", {}).get("mean_tumor_vs_normal_auroc")
        for m in models.values()
        if m.get("external_aggregate", {}).get("mean_tumor_vs_normal_auroc") is not None
    ]
    qc = report.get("qc_benchmarks", {})
    best_auroc = max(auroc_vals) if auroc_vals else qc.get("tcga_solid_normal_auroc")
    tn_gate = (
        {"value": f"AUROC={best_auroc:.3f}", "status": "GO" if best_auroc >= 0.90 else "PIVOT"}
        if best_auroc is not None
        else {"value": "N/A", "status": "PENDING"}
    )

    sex_acc = qc.get("toil_sex_qc", {}).get("accuracy")
    sex_gate = (
        {"value": f"{sex_acc * 100:.2f}%", "status": "GO" if sex_acc >= 0.98 else "PIVOT"}
        if sex_acc is not None
        else {"value": "N/A", "status": "PENDING"}
    )

    rank_lat = models.get("rank_lr", {}).get("latency_ms_per_sample")
    cpu_speed_gate = {
        "value": f"{rank_lat:.1f} ms/sample" if rank_lat is not None else "N/A",
        "status": "GO" if (rank_lat is not None and rank_lat < 2000.0) else "PIVOT",
    }

    bert_lat = models.get("bulkrnabert_tiled_lr", {}).get("latency_ms_per_sample")
    bert_gate = {
        "value": f"{bert_lat:.1f} ms/sample" if bert_lat is not None else "N/A",
        "status": "GO" if (bert_lat is not None and bert_lat < 2000.0) else "PIVOT",
    }

    return {
        "External GEO Tumor Origin": ext_gate,
        "Tumor-vs-Normal Separation": tn_gate,
        "RNA-Only Sex Check": sex_gate,
        "Single-Sample CPU Speed (rank_lr)": cpu_speed_gate,
        "BulkRNABert Inference Speed": bert_gate,
    }


def run_bulkrnabert_evaluation(
    data_dir: Path,
    output_dir: Path,
    *,
    cpu_report_path: Path | None = None,
    min_class_count: int = 10,
    max_per_class: int = 40,
    max_normals: int = 200,
    block_size: int = 256,
    use_fp16: bool = True,
    seed: int = 42,
    embed_fn: Callable[[np.ndarray], tuple[np.ndarray, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Run stratified BulkRNABert benchmark, merge with Job 2 CPU report, emit unified verdict."""
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with np.load(data_dir / "toil_harmonized.npz", allow_pickle=False) as arc:
        X_log2 = arc["X_log2"].astype(np.float32)
    meta_df = pd.read_csv(data_dir / "toil_metadata.csv")
    splits = build_toil_splits(meta_df, min_class_count=min_class_count, seed=seed)

    # Cap training, val, and test per class for fast free-tier T4 benchmarking (0 = full)
    tr_idx, y_tr = subsample_stratified(splits["train_idx"], splits["y_train"], max_per_class, seed=seed)
    va_cap = max(1, max_per_class // 2) if max_per_class > 0 else 0
    va_idx, y_va = subsample_stratified(splits["val_idx"], splits["y_val"], va_cap, seed=seed + 1)
    te_idx, y_te = subsample_stratified(splits["test_idx"], splits["y_test"], va_cap, seed=seed + 2)

    sn_idx = splits["solid_normal_idx"]
    if max_normals > 0 and sn_idx.size > max_normals:
        rng = np.random.default_rng(seed)
        sn_idx = np.sort(rng.choice(sn_idx, size=max_normals, replace=False))

    geo_cohorts = _load_geo_cohorts(data_dir)

    if embed_fn is None:
        def _real_embed(arr_tpm: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
            return extract_bulkrnabert_embeddings(arr_tpm, block_size=block_size, use_fp16=use_fp16)
        embed_fn = _real_embed

    X_tpm_tr = toil_log2_to_linear_tpm(X_log2[tr_idx])
    X_tpm_va = toil_log2_to_linear_tpm(X_log2[va_idx])
    X_tpm_te = toil_log2_to_linear_tpm(X_log2[te_idx])
    X_tpm_sn = toil_log2_to_linear_tpm(X_log2[sn_idx]) if sn_idx.size > 0 else np.empty((0, X_log2.shape[1]), dtype=np.float32)

    print(f"Embedding Toil train={len(tr_idx)}, val={len(va_idx)}, test={len(te_idx)}, solid_normals={len(sn_idx)}", flush=True)
    emb_tr, meta_tr = embed_fn(X_tpm_tr)
    emb_va, _ = embed_fn(X_tpm_va)
    emb_te, _ = embed_fn(X_tpm_te)
    emb_sn, _ = embed_fn(X_tpm_sn) if sn_idx.size > 0 else (np.empty((0, emb_tr.shape[1]), dtype=np.float32), {})

    clf = LogisticRegression(max_iter=500, C=1.0, random_state=seed)
    clf.fit(emb_tr, y_tr)
    cal = fit_temperature_scaling(get_classifier_logits(clf, emb_va), y_va)
    test_probs = softmax_numpy(get_classifier_logits(clf, emb_te), temperature=cal["temperature"])

    # Evaluate on held-out TCGA solid normals
    sn_auroc = None
    tumor_class_indices = splits["tumor_class_indices"]
    if emb_sn.shape[0] > 0 and tumor_class_indices:
        sn_probs = softmax_numpy(get_classifier_logits(clf, emb_sn), temperature=cal["temperature"])
        te_is_tumor = meta_df.iloc[te_idx]["is_tumor"].astype(bool).to_numpy()
        p_t = np.sum(test_probs[te_is_tumor][:, tumor_class_indices], axis=1)
        p_n = np.sum(sn_probs[:, tumor_class_indices], axis=1)
        if p_t.size > 0 and p_n.size > 0:
            y_bin = np.concatenate([np.ones(p_t.size), np.zeros(p_n.size)])
            sn_auroc = round(float(roc_auc_score(y_bin, np.concatenate([p_t, p_n]))), 6)

    ext_results: dict[str, dict[str, Any]] = {}
    for gse, (g_tpm, g_meta) in geo_cohorts.items():
        print(f"Embedding external cohort {gse} ({len(g_meta)} samples)...", flush=True)
        g_emb, _ = embed_fn(g_tpm)
        g_probs = softmax_numpy(get_classifier_logits(clf, g_emb), temperature=cal["temperature"])
        ext_results[gse] = evaluate_external_geo_probs(g_probs, g_meta, splits["label_to_idx"], tumor_class_indices)

    bert_entry = {
        "temperature": cal["temperature"],
        "calibration": cal,
        "toil_subset_sizes": {
            "train": int(len(tr_idx)),
            "val": int(len(va_idx)),
            "test": int(len(te_idx)),
            "tcga_solid_normals": int(len(sn_idx)),
            "max_per_class": int(max_per_class),
        },
        "embedding_runtime": meta_tr,
        "toil_test": compute_calibration_metrics(test_probs, y_te),
        "tcga_solid_normal_auroc": sn_auroc,
        "external_cohorts": ext_results,
        "external_aggregate": _aggregate_external_metrics(ext_results),
        "latency_ms_per_sample": meta_tr.get("median_ms"),
    }

    # Merge with Job 2 CPU report when available
    if cpu_report_path is not None and Path(cpu_report_path).exists():
        unified = json.loads(Path(cpu_report_path).read_text(encoding="utf-8"))
        unified["stage"] = "unified_cpu_and_gpu"
    else:
        unified = {
            "stage": "gpu_only",
            "seed": seed,
            "n_toil_samples": int(len(meta_df)),
            "n_genes": int(X_log2.shape[1]),
            "n_classes": len(splits["class_names"]),
            "class_names": splits["class_names"],
            "models": {},
            "qc_benchmarks": {"tcga_solid_normal_auroc": sn_auroc},
        }

    unified.setdefault("models", {})["bulkrnabert_tiled_lr"] = bert_entry
    unified["gates"] = _merge_and_evaluate_gates(unified)

    out_json = output_dir / "feasibility_report.json"
    out_json.write_text(json.dumps(unified, indent=2), encoding="utf-8")

    out_md = output_dir / "FEASIBILITY_REPORT.md"
    out_md.write_text(render_feasibility_markdown(unified), encoding="utf-8")

    print(out_md.read_text(encoding="utf-8"), flush=True)
    return unified


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Job 3 GPU T4 x2 BulkRNABert benchmark.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--cpu-report", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("data/spike"))
    parser.add_argument("--min-class-count", type=int, default=10)
    parser.add_argument("--max-per-class", type=int, default=40)
    parser.add_argument("--max-normals", type=int, default=200)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--no-fp16", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_dir = auto_discover_data_dir(args.data_dir)
    cpu_report = auto_discover_cpu_report(args.cpu_report)
    run_bulkrnabert_evaluation(
        data_dir=data_dir,
        output_dir=args.output_dir,
        cpu_report_path=cpu_report,
        min_class_count=args.min_class_count,
        max_per_class=args.max_per_class,
        max_normals=args.max_normals,
        block_size=args.block_size,
        use_fp16=not args.no_fp16,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
