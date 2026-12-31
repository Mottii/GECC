"""Lightweight 24 MB InstaDeepAI/BulkRNABert smoke test with memory-safe tiled attention."""

from __future__ import annotations

import json
import math
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import transformers
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spike.v2_feasibility.spike_utils import (
    linear_tpm_to_bulkrnabert_log10,
    tiled_self_attention,
)

REPO_ID = "InstaDeepAI/BulkRNABert"
REPORT_PATH = ROOT / "data" / "spike" / "bulkrnabert_probe_report.json"

SEX_MARKERS_ENSEMBL = {
    "XIST": "ENSG00000229807",
    "RPS4Y1": "ENSG00000129824",
    "UTY": "ENSG00000183878",
    "DDX3Y": "ENSG00000067048",
    "KDM5D": "ENSG00000012817",
}


def _detect_sex_markers(gene_columns: list[str]) -> dict[str, str | None]:
    """Check whether canonical sex QC markers appear by HGNC symbol or Ensembl ID."""
    upper_map = {col.strip().upper(): col for col in gene_columns}
    base_ensembl_map = {
        col.strip().upper().split(".", 1)[0]: col for col in gene_columns
    }
    found: dict[str, str | None] = {}
    for symbol, ens_id in SEX_MARKERS_ENSEMBL.items():
        if symbol in upper_map:
            found[symbol] = upper_map[symbol]
        elif ens_id in base_ensembl_map:
            found[symbol] = base_ensembl_map[ens_id]
        else:
            found[symbol] = None
    return found


def _encode_inputs(tokenizer: Any, expr_array: np.ndarray) -> torch.Tensor:
    """Tokenize log10(1 + TPM) expression array into BulkRNABert token IDs."""
    if hasattr(tokenizer, "batch_encode_plus"):
        encoded = tokenizer.batch_encode_plus(expr_array, return_tensors="pt")
    else:
        encoded = tokenizer(expr_array, return_tensors="pt")
    return encoded["input_ids"]


def _is_passthrough_mask(attention_mask: torch.Tensor | None) -> bool:
    return attention_mask is None or (
        attention_mask.ndim == 0 and bool(attention_mask.item())
    )


def _make_tiled_mha_forward(mha_mod: Any, orig_forward: Any, block_size: int):
    def _patched_forward(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        attention_weight_bias: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        if attention_weight_bias is not None or not _is_passthrough_mask(attention_mask):
            return orig_forward(
                query,
                key,
                value,
                attention_mask=attention_mask,
                attention_weight_bias=attention_weight_bias,
            )

        k_heads = (
            mha_mod.w_k(key)
            .reshape((*key.shape[:-1], mha_mod.num_heads, mha_mod.key_size))
            .transpose(-3, -2)
        )
        q_heads = (
            mha_mod.w_q(query)
            .reshape((*query.shape[:-1], mha_mod.num_heads, mha_mod.key_size))
            .transpose(-3, -2)
        )
        v_heads = (
            mha_mod.w_v(value)
            .reshape((*value.shape[:-1], mha_mod.num_heads, mha_mod.value_size))
            .transpose(-3, -2)
        )
        scale = 1.0 / math.sqrt(float(mha_mod.key_size))
        attended = tiled_self_attention(q_heads, k_heads, v_heads, scale=scale, block_size=block_size)
        value_out = attended.transpose(-3, -2).reshape((*query.shape[:-1], -1))
        embeddings = mha_mod.output(value_out)
        return {"attention_weights": None, "embeddings": embeddings}

    return _patched_forward


def patch_bulkrnabert_tiled_attention(model: Any, block_size: int = 256) -> int:
    """Replace dense quadratic self-attention with exact query-block tiled attention."""
    patched_layers = 0
    for layer in model.transformer_layers:
        mha_mod = layer.mha
        mha_mod.forward = _make_tiled_mha_forward(mha_mod, mha_mod.forward, block_size=block_size)
        patched_layers += 1
    return patched_layers


def _load_bulkrnabert_artifacts() -> tuple[Any, Any, Any, str, bool]:
    for local_only in (True, False):
        try:
            config = AutoConfig.from_pretrained(
                REPO_ID,
                trust_remote_code=True,
                local_files_only=local_only,
            )
            config.embeddings_layers_to_save = (4,)
            tokenizer = AutoTokenizer.from_pretrained(
                REPO_ID,
                trust_remote_code=True,
                local_files_only=local_only,
            )
            model = AutoModel.from_pretrained(
                REPO_ID,
                config=config,
                trust_remote_code=True,
                local_files_only=local_only,
            )
            csv_path = hf_hub_download(
                repo_id=REPO_ID,
                filename="data/tcga_sample.csv",
                repo_type="model",
                local_files_only=local_only,
            )
            return config, tokenizer, model, csv_path, local_only
        except OSError:
            if not local_only:
                raise
    raise RuntimeError("Failed to load BulkRNABert artifacts.")


def _run_device_bench(
    model: Any,
    tokenizer: Any,
    single_row: np.ndarray,
    device: torch.device,
    runs: int = 2,
) -> tuple[list[float], np.ndarray, np.ndarray, str]:
    model.to(device)
    model.eval()
    sentinel_mask = torch.tensor(True, device=device)

    with torch.no_grad():
        warm_ids = _encode_inputs(tokenizer, single_row).to(device)
        warm_out = model(warm_ids, attention_mask=sentinel_mask)
        if device.type == "mps":
            torch.mps.synchronize()
    emb_key = "embeddings_4" if "embeddings_4" in warm_out else sorted(warm_out.keys())[0]
    warm_emb = warm_out[emb_key].mean(dim=1).cpu().numpy()

    latencies_ms: list[float] = []
    last_emb = warm_emb
    with torch.no_grad():
        for idx in range(runs):
            t_start = time.perf_counter()
            input_ids = _encode_inputs(tokenizer, single_row).to(device)
            outputs = model(input_ids, attention_mask=sentinel_mask)
            if device.type == "mps":
                torch.mps.synchronize()
            pooled = outputs[emb_key].mean(dim=1).cpu().numpy()
            elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            latencies_ms.append(elapsed_ms)
            last_emb = pooled
            print(f"[{device.type}] run {idx + 1}/{runs}: {elapsed_ms:.1f} ms", flush=True)

    return latencies_ms, warm_emb, last_emb, emb_key


def _peak_rss_mb() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
    return round(float(raw) / divisor, 2)


def main() -> int:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    t0 = time.perf_counter()
    config, tokenizer, model, csv_path, loaded_from_local_cache = _load_bulkrnabert_artifacts()
    patched_layers = patch_bulkrnabert_tiled_attention(model, block_size=256)
    load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    print(
        f"Loaded BulkRNABert in {load_ms:.1f} ms (local_cache={loaded_from_local_cache}, patched_layers={patched_layers})",
        flush=True,
    )

    df_sample = pd.read_csv(csv_path)
    non_gene_cols = [
        col
        for col in df_sample.columns
        if col.lower() in ("identifier", "sample_id", "sample", "cohort", "label")
        or not pd.api.types.is_numeric_dtype(df_sample[col])
    ]
    gene_cols = [col for col in df_sample.columns if col not in non_gene_cols]

    ensembl_count = sum(1 for col in gene_cols if col.strip().upper().startswith("ENSG"))
    id_format = "ensembl" if ensembl_count > len(gene_cols) * 0.5 else "hgnc_or_other"
    sex_marker_coverage = _detect_sex_markers(gene_cols)

    raw_expr = df_sample[gene_cols].to_numpy(dtype=np.float32)
    raw_stats = {
        "n_rows_in_sample_csv": int(raw_expr.shape[0]),
        "n_gene_cols": int(raw_expr.shape[1]),
        "config_n_genes": int(getattr(config, "n_genes", len(gene_cols))),
        "min": float(np.nanmin(raw_expr)),
        "median": float(np.nanmedian(raw_expr)),
        "max": float(np.nanmax(raw_expr)),
        "likely_raw_linear_tpm": bool(float(np.nanmax(raw_expr)) > 100.0 and float(np.nanmin(raw_expr)) >= 0.0),
    }

    expr_log10 = linear_tpm_to_bulkrnabert_log10(raw_expr)
    single_row = expr_log10[:1, :]

    cpu_latencies_ms, cpu_warm_emb, cpu_last_emb, emb_key = _run_device_bench(
        model, tokenizer, single_row, torch.device("cpu"), runs=2
    )
    finite_ok = bool(np.isfinite(cpu_warm_emb).all() and np.isfinite(cpu_last_emb).all())
    deterministic = bool(np.allclose(cpu_warm_emb, cpu_last_emb, atol=1e-6))

    mps_available = bool(torch.backends.mps.is_available())
    mps_latencies_ms: list[float] | None = None
    mps_median_ms: float | None = None
    mps_vs_cpu_max_abs_diff: float | None = None
    if mps_available:
        mps_latencies_ms, _, mps_last_emb, _ = _run_device_bench(
            model, tokenizer, single_row, torch.device("mps"), runs=2
        )
        mps_median_ms = round(float(np.median(mps_latencies_ms)), 2)
        mps_vs_cpu_max_abs_diff = round(float(np.max(np.abs(cpu_last_emb - mps_last_emb))), 6)
        finite_ok = finite_ok and bool(np.isfinite(mps_last_emb).all())

    peak_rss_mb = _peak_rss_mb()

    report = {
        "repo_id": REPO_ID,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "loaded_from_local_cache": loaded_from_local_cache,
        "tiled_attention_block_size": 256,
        "patched_layers": patched_layers,
        "stock_bulkrnabert_oom_finding": (
            "Stock MultiHeadAttention.forward materializes dense (B, 8, 19062, 19062) float32 "
            "attention tensors (~11.63 GB each, ~34.9 GB peak for batch=1), causing OOM SIGKILL "
            "(exit 137) on 16 GB RAM; resolved via exact query-block tiled attention (block_size=256)."
        ),
        "load_ms": load_ms,
        "non_gene_columns": non_gene_cols,
        "id_format": id_format,
        "ensembl_column_count": int(ensembl_count),
        "first_10_gene_columns": gene_cols[:10],
        "sex_marker_coverage": sex_marker_coverage,
        "raw_sample_stats": raw_stats,
        "embedding_key": emb_key,
        "single_embedding_shape": list(cpu_warm_emb.shape),
        "finite_embeddings": finite_ok,
        "deterministic_repeat": deterministic,
        "cpu_batch1_latencies_ms": cpu_latencies_ms,
        "cpu_batch1_median_ms": round(float(np.median(cpu_latencies_ms)), 2),
        "cpu_batch1_max_ms": round(float(np.max(cpu_latencies_ms)), 2),
        "mps_available": mps_available,
        "mps_batch1_latencies_ms": mps_latencies_ms,
        "mps_batch1_median_ms": mps_median_ms,
        "mps_vs_cpu_max_abs_diff": mps_vs_cpu_max_abs_diff,
        "peak_rss_mb": peak_rss_mb,
    }

    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("## BulkRNABert Stage 1 Smoke Test (Tiled Attention)")
    print(f"- Load + patch time: {load_ms:.1f} ms | Peak RSS: {peak_rss_mb:.1f} MB")
    print(f"- Gene count: {raw_stats['n_gene_cols']} (config.n_genes={raw_stats['config_n_genes']}), format={id_format}")
    print(f"- Sex markers found: {sex_marker_coverage}")
    print(f"- Raw sample CSV stats: min={raw_stats['min']:.3f}, median={raw_stats['median']:.3f}, max={raw_stats['max']:.2f}")
    print(f"- Pooled embedding shape: {report['single_embedding_shape']} | finite={finite_ok} | deterministic={deterministic}")
    print(f"- CPU batch=1 median: {report['cpu_batch1_median_ms']:.1f} ms (runs={cpu_latencies_ms})")
    if mps_available:
        print(f"- MPS batch=1 median: {mps_median_ms:.1f} ms (max_abs_diff vs CPU={mps_vs_cpu_max_abs_diff})")
    else:
        print("- MPS available: False")
    print(f"- Report saved: {REPORT_PATH}")

    return 0 if (finite_ok and deterministic) else 1


if __name__ == "__main__":
    raise SystemExit(main())
