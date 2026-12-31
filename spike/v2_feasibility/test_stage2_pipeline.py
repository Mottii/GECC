"""Offline unit and end-to-end synthetic integration tests for Stage 2 Kaggle pipeline."""

from __future__ import annotations

import ast
import gzip
import io
import json
import subprocess
import sys
import tokenize
from pathlib import Path

import numpy as np
import pandas as pd

from spike.v2_feasibility.fetch_external_geo import (
    align_geo_tpm_to_toil,
    fetch_external_geo_cohorts,
    parse_geo_series_matrix,
    parse_ncbi_annotation,
)
from spike.v2_feasibility.prepare_toil_data import prepare_toil_dataset
from spike.v2_feasibility.run_cpu_benchmark import run_cpu_benchmark
from spike.v2_feasibility.run_gpu_bulkrnabert_benchmark import run_bulkrnabert_evaluation
from spike.v2_feasibility.spike_utils import (
    compute_calibration_metrics,
    fit_temperature_scaling,
    select_top_reo_pairs,
    softmax_numpy,
    strip_ensembl_version,
    within_sample_reo_features,
)

ROOT = Path(__file__).resolve().parents[2]
SPIKE_DIR = Path(__file__).resolve().parent


def _write_synthetic_toil_and_geo(tmp_path: Path) -> tuple[Path, Path, dict[str, dict[str, Path]], Path]:
    """Create tiny multi-cohort UCSC Toil + scale-shifted external GEO fixtures."""
    rng = np.random.default_rng(42)
    n_genes = 60
    ensembl_ids = [f"ENSG{100000 + i:011d}" for i in range(n_genes)]
    # Reserve last 5 genes for canonical sex QC markers
    sex_ens = ["ENSG00000229807", "ENSG00000129824", "ENSG00000183878", "ENSG00000067048", "ENSG00000012817"]
    sex_sym = ["XIST", "RPS4Y1", "UTY", "DDX3Y", "KDM5D"]
    for offset in range(5):
        ensembl_ids[n_genes - 5 + offset] = sex_ens[offset]
    hgnc_symbols = [f"GENE_{i}" for i in range(n_genes - 5)] + sex_sym

    # 3 classes: TCGA-LUAD (0-14 high), TCGA-BRCA (15-29 high), GTEX-Lung (30-44 high)
    # Plus held-out TCGA solid normal lung samples resembling GTEX-Lung
    class_specs = [
        ("TCGA", "Lung Adenocarcinoma", "Primary Tumor", "Lung", 24, (0, 15)),
        ("TCGA", "Breast Invasive Carcinoma", "Primary Tumor", "Breast", 24, (15, 30)),
        ("GTEX", "Lung", "Normal Tissue", "Lung", 24, (30, 45)),
        ("TCGA", "Lung Adenocarcinoma", "Solid Tissue Normal", "Lung", 10, (30, 45)),
    ]

    sample_ids: list[str] = []
    pheno_rows: list[dict[str, str]] = []
    tpm_cols: list[np.ndarray] = []

    counter = 0
    for study, disease, stype, site, count, (lo, hi) in class_specs:
        for _ in range(count):
            sid = f"{study}-{counter:04d}"
            sex = "female" if counter % 2 == 0 else "male"
            vec = rng.uniform(1.0, 5.0, size=n_genes).astype(np.float32)
            vec[lo:hi] += rng.uniform(40.0, 80.0, size=(hi - lo)).astype(np.float32)
            if sex == "female":
                vec[n_genes - 5] = 85.0
                vec[n_genes - 4 :] = 0.05
            else:
                vec[n_genes - 5] = 0.05
                vec[n_genes - 4 :] = 30.0
            sample_ids.append(sid)
            pheno_rows.append({
                "sample": sid,
                "detailed_category": f"{disease} - café",  # Latin-1 character test
                "primary disease or tissue": disease,
                "_primary_site": site,
                "_sample_type": stype,
                "_gender": sex,
                "_study": study,
            })
            tpm_cols.append(vec)
            counter += 1

    X_tpm = np.column_stack(tpm_cols)  # (n_genes, n_samples)
    X_log2 = np.log2(X_tpm + np.float32(0.001))

    toil_tmp = tmp_path / "toil_tmp"
    toil_tmp.mkdir()
    tpm_gz = toil_tmp / "TcgaTargetGtex_rsem_gene_tpm.gz"
    with gzip.open(tpm_gz, "wt", encoding="utf-8") as handle:
        handle.write("sample\t" + "\t".join(sample_ids) + "\n")
        for g_idx, ens in enumerate(ensembl_ids):
            vals = "\t".join(f"{float(v):.4f}" for v in X_log2[g_idx])
            handle.write(f"{ens}.7\t{vals}\n")
        # Extra unmatched gene row to verify streaming filter
        extra_vals = "\t".join("0.0" for _ in sample_ids)
        handle.write(f"ENSG99999999999.1\t{extra_vals}\n")

    pheno_gz = toil_tmp / "TcgaTargetGTEX_phenotype.txt.gz"
    pd.DataFrame(pheno_rows).to_csv(pheno_gz, sep="\t", index=False, encoding="latin-1", compression="gzip")

    probemap = toil_tmp / "gencode.v23.annotation.gene.probemap"
    with probemap.open("wt", encoding="utf-8") as handle:
        handle.write("id\tgene\tchrom\n")
        for ens, sym in zip(ensembl_ids, hgnc_symbols):
            handle.write(f"{ens}.7\t{sym}\tchr1\n")

    gene_list = toil_tmp / "target_genes.json"
    gene_list.write_text(json.dumps(ensembl_ids), encoding="utf-8")

    # Build annotation file for NCBI GEO
    annot_gz = tmp_path / "Human.GRCh38.p13.annot.tsv.gz"
    with gzip.open(annot_gz, "wt", encoding="utf-8") as handle:
        handle.write("GeneID\tSymbol\tEnsemblGeneID\n")
        for idx, (ens, sym) in enumerate(zip(ensembl_ids, hgnc_symbols), start=1):
            handle.write(f"{idx}\t{sym}\t{ens}\n")

    def _make_geo(gse_id: str, tumor_lo_hi: tuple[int, int], normal_lo_hi: tuple[int, int], scale_factor: float) -> dict[str, Path]:
        g_dir = tmp_path / gse_id
        g_dir.mkdir()
        gsms: list[str] = []
        titles: list[str] = []
        sources: list[str] = []
        chars: list[str] = []
        cols: list[np.ndarray] = []

        for j in range(16):
            is_norm = j >= 10
            lo, hi = normal_lo_hi if is_norm else tumor_lo_hi
            sex = "female" if j % 2 == 0 else "male"
            vec = rng.uniform(1.0, 5.0, size=n_genes).astype(np.float32)
            vec[lo:hi] += rng.uniform(40.0, 80.0, size=(hi - lo)).astype(np.float32)
            if sex == "female":
                vec[n_genes - 5] = 85.0
                vec[n_genes - 4 :] = 0.05
            else:
                vec[n_genes - 5] = 0.05
                vec[n_genes - 4 :] = 30.0
            # Apply harsh monotonic cross-lab shift so Naive StandardScaler breaks
            vec = vec * np.float32(scale_factor) + np.float32(scale_factor * 2.0)

            gsms.append(f"GSM{gse_id[-3:]}{j:03d}")
            titles.append("adjacent normal lung" if is_norm else "lung adenocarcinoma tumor")
            sources.append("normal lung tissue" if is_norm else "primary lung adenocarcinoma")
            chars.append(f"sex: {sex}")
            cols.append(vec)

        g_mat = np.column_stack(cols)
        g_tpm = g_dir / f"{gse_id}_norm_counts_TPM_GRCh38.p13_NCBI.tsv.gz"
        with gzip.open(g_tpm, "wt", encoding="utf-8") as handle:
            handle.write("GeneID\t" + "\t".join(gsms) + "\n")
            for idx in range(n_genes):
                handle.write(f"{idx + 1}\t" + "\t".join(f"{float(v):.4f}" for v in g_mat[idx]) + "\n")

        g_ser = g_dir / f"{gse_id}_series_matrix.txt.gz"
        with gzip.open(g_ser, "wt", encoding="utf-8") as handle:
            handle.write("!Sample_geo_accession\t" + "\t".join(f'"{g}"' for g in gsms) + "\n")
            handle.write("!Sample_title\t" + "\t".join(f'"{t}"' for t in titles) + "\n")
            handle.write("!Sample_source_name_ch1\t" + "\t".join(f'"{s}"' for s in sources) + "\n")
            handle.write("!Sample_characteristics_ch1\t" + "\t".join(f'"{c}"' for c in chars) + "\n")
            handle.write("!series_matrix_table_begin\n")

        return {"tpm_path": g_tpm, "series_path": g_ser}

    fixtures = {
        "GSE81089": _make_geo("GSE81089", (0, 15), (30, 45), scale_factor=15.0),
        "GSE40419": _make_geo("GSE40419", (0, 15), (30, 45), scale_factor=20.0),
    }

    toil_out = tmp_path / "data_out"
    prepare_toil_dataset(
        output_dir=toil_out,
        tmp_dir=toil_tmp,
        tpm_gz_path=tpm_gz,
        phenotype_path=pheno_gz,
        probemap_path=probemap,
        gene_list_path=gene_list,
        keep_raw=True,
    )
    return toil_out, annot_gz, fixtures, tpm_gz


def test_reo_pair_selection_and_monotonic_invariance():
    rng = np.random.default_rng(7)
    X = rng.uniform(0.1, 100.0, size=(30, 40)).astype(np.float32)
    y = np.array([0] * 10 + [1] * 10 + [2] * 10)
    X[:10, :5] += 200.0
    X[10:20, 10:15] += 200.0
    X[20:, 20:25] += 200.0

    pairs = select_top_reo_pairs(X, y, n_pairs_per_class=8, top_candidate_genes=20)
    assert pairs.ndim == 2 and pairs.shape[1] == 2 and pairs.shape[0] > 0

    f_raw = within_sample_reo_features(X, pairs)
    f_scaled = within_sample_reo_features(X * 10.0, pairs)
    f_power = within_sample_reo_features(np.power(X, 1.7), pairs)
    f_log = within_sample_reo_features(np.log1p(X), pairs)

    assert np.allclose(f_raw, f_scaled)
    assert np.allclose(f_raw, f_power)
    assert np.allclose(f_raw, f_log)


def test_temperature_calibration_improves_overconfident_logits():
    rng = np.random.default_rng(123)
    logits = rng.normal(0.0, 6.0, size=(120, 3))
    y_true = np.argmax(logits, axis=1)
    # Flip 20% labels to create severe overconfidence at T=1.0
    flip_idx = rng.choice(120, size=24, replace=False)
    y_true[flip_idx] = (y_true[flip_idx] + 1) % 3

    cal = fit_temperature_scaling(logits, y_true)
    assert cal["temperature"] > 1.0
    assert cal["nll_after"] < cal["nll_before"]

    probs = softmax_numpy(logits, temperature=cal["temperature"])
    metrics = compute_calibration_metrics(probs, y_true)
    assert 0.0 <= metrics["top1_acc"] <= metrics["top3_acc"] <= 1.0
    assert 0.0 <= metrics["ece"] <= 1.0


def test_prepare_toil_streaming_with_latin1_phenotype(tmp_path: Path):
    toil_out, _, _, raw_tpm = _write_synthetic_toil_and_geo(tmp_path)
    assert strip_ensembl_version("ENSG00000141736.14") == "ENSG00000141736"

    with np.load(toil_out / "toil_harmonized.npz", allow_pickle=False) as arc:
        assert arc["X_log2"].shape == (82, 60)
        assert arc["X_log2"].dtype == np.float32
        assert len(arc["sample_ids"]) == 82
        assert len(arc["ensembl_ids"]) == 60

    meta = pd.read_csv(toil_out / "toil_metadata.csv")
    assert set(meta["cohort_label"]) == {"TCGA-LUAD", "TCGA-BRCA", "GTEX-Lung"}
    assert int(meta["is_tcga_solid_normal"].sum()) == 10
    assert set(meta["gender"]) == {"male", "female"}
    assert raw_tpm.exists()


def test_fetch_external_geo_parsing_and_alignment(tmp_path: Path):
    toil_out, annot_gz, fixtures, _ = _write_synthetic_toil_and_geo(tmp_path)
    geneid_to_ens, geneid_to_sym = parse_ncbi_annotation(annot_gz)
    assert len(geneid_to_ens) == 60 and geneid_to_sym["60"] == "KDM5D"

    parsed = parse_geo_series_matrix(fixtures["GSE81089"]["series_path"], "GSE81089")
    assert len(parsed) == 16
    assert (parsed["expected_cohort"] == "TCGA-LUAD").sum() == 10
    assert (parsed["expected_cohort"] == "Normal_Lung").sum() == 6

    gene_map = json.loads((toil_out / "toil_gene_map.json").read_text(encoding="utf-8"))
    X_tpm, sample_ids, matched_mask, overlap = align_geo_tpm_to_toil(
        fixtures["GSE81089"]["tpm_path"],
        geneid_to_ens,
        geneid_to_sym,
        gene_map["ensembl_ids"],
        gene_map["hgnc_symbols"],
    )
    assert X_tpm.shape == (16, 60) and len(sample_ids) == 16
    assert bool(matched_mask.all()) and overlap == 1.0

    manifest = fetch_external_geo_cohorts(
        toil_dir=toil_out,
        output_dir=toil_out,
        tmp_dir=tmp_path / "geo_tmp",
        gse_ids=["GSE81089", "GSE40419"],
        annot_path=annot_gz,
        local_fixtures=fixtures,
        min_cohorts=2,
        min_overlap=0.70,
    )
    assert manifest["valid_cohort_count"] == 2
    assert (toil_out / "geo_GSE81089.npz").exists()
    assert (toil_out / "geo_GSE40419.npz").exists()


def test_cpu_and_gpu_benchmark_end_to_end_offline(tmp_path: Path):
    toil_out, annot_gz, fixtures, _ = _write_synthetic_toil_and_geo(tmp_path)
    fetch_external_geo_cohorts(
        toil_dir=toil_out,
        output_dir=toil_out,
        tmp_dir=tmp_path / "geo_tmp",
        gse_ids=["GSE81089", "GSE40419"],
        annot_path=annot_gz,
        local_fixtures=fixtures,
        min_cohorts=2,
        min_overlap=0.70,
    )

    cpu_out = tmp_path / "cpu_out"
    cpu_report = run_cpu_benchmark(toil_out, cpu_out, min_class_count=10, n_pairs_per_class=8, seed=42)
    assert (cpu_out / "cpu_benchmark_report.json").exists()
    assert (cpu_out / "FEASIBILITY_REPORT.md").exists()
    assert (cpu_out / "rank_lr_baseline.joblib").exists()

    rank_ext_top1 = cpu_report["models"]["rank_lr"]["external_aggregate"]["mean_top1_acc"]
    reo_ext_top1 = cpu_report["models"]["reo_lr"]["external_aggregate"]["mean_top1_acc"]
    assert rank_ext_top1 >= 0.90
    assert reo_ext_top1 >= 0.90
    assert cpu_report["qc_benchmarks"]["toil_sex_qc"]["accuracy"] == 1.0
    assert cpu_report["qc_benchmarks"]["tcga_solid_normal_auroc"] >= 0.90

    # Deterministic rank-preserving stub embedder to test Job 3 merge pipeline offline
    def _stub_embed(arr_tpm: np.ndarray):
        from spike.v2_feasibility.spike_utils import within_sample_percentile_rank

        return within_sample_percentile_rank(arr_tpm), {"device": "stub", "median_ms": 12.5, "fp16_used": False}

    gpu_out = tmp_path / "gpu_out"
    unified = run_bulkrnabert_evaluation(
        data_dir=toil_out,
        output_dir=gpu_out,
        cpu_report_path=cpu_out / "cpu_benchmark_report.json",
        min_class_count=10,
        max_per_class=12,
        embed_fn=_stub_embed,
    )
    assert unified["stage"] == "unified_cpu_and_gpu"
    assert "bulkrnabert_tiled_lr" in unified["models"]
    assert "rank_lr" in unified["models"]
    assert (gpu_out / "feasibility_report.json").exists()
    md_text = (gpu_out / "FEASIBILITY_REPORT.md").read_text(encoding="utf-8")
    assert "bulkrnabert_tiled_lr" in md_text
    assert "GO" in md_text


def test_kaggle_templates_and_notebooks_enforce_golden_rules(tmp_path: Path):
    kaggle_dir = SPIKE_DIR / "kaggle"
    notebooks = [
        kaggle_dir / "01_prepare_data" / "01_prepare_data.ipynb",
        kaggle_dir / "02_cpu_benchmark" / "02_cpu_benchmark.ipynb",
        kaggle_dir / "03_gpu_bulkrnabert" / "03_gpu_bulkrnabert.ipynb",
    ]
    for nb_path in notebooks:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        assert len(code_cells) >= 3
        assert all("".join(c["source"]).strip() for c in code_cells)

    stage_dir = tmp_path / "kaggle_stage"
    res = subprocess.run(
        [
            sys.executable,
            str(kaggle_dir / "push_kaggle_jobs.py"),
            "--username", "demo-user",
            "--job", "all",
            "--action", "push",
            "--stage-dir", str(stage_dir),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[dry-run] kaggle kernels push" in res.stdout

    m1 = json.loads((stage_dir / "01_prepare_data" / "kernel-metadata.json").read_text(encoding="utf-8"))
    m2 = json.loads((stage_dir / "02_cpu_benchmark" / "kernel-metadata.json").read_text(encoding="utf-8"))
    m3 = json.loads((stage_dir / "03_gpu_bulkrnabert" / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert m1["enable_gpu"] is False
    assert m2["enable_gpu"] is False
    assert "demo-user/detectai-stage2-01-prepare-data" in m2["kernel_sources"]
    assert m3["enable_gpu"] is True and m3["machine_shape"] == "NvidiaTeslaT4"
    assert "demo-user/detectai-stage2-01-prepare-data" in m3["kernel_sources"]
    assert "demo-user/detectai-stage2-02-cpu-benchmark" in m3["kernel_sources"]


def test_stage2_python310_syntax_hygiene():
    fstring_start = getattr(tokenize, "FSTRING_START", None)
    fstring_end = getattr(tokenize, "FSTRING_END", None)
    issues: list[str] = []

    for py_path in sorted(SPIKE_DIR.rglob("*.py")):
        src = py_path.read_text(encoding="utf-8")
        ast.parse(src, filename=str(py_path))
        if fstring_start is None or fstring_end is None:
            continue
        stack: list[tuple[str, int]] = []
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == fstring_start:
                quote = tok.string.lstrip("fFrRuUbB")
                for outer_q, outer_ln in stack:
                    if len(outer_q) == 1 and outer_q == quote:
                        issues.append(f"{py_path.relative_to(ROOT)}:{tok.start[0]} reuses {quote} from line {outer_ln}")
                stack.append((quote, tok.start[0]))
            elif tok.type == fstring_end and stack:
                stack.pop()
            elif tok.type == tokenize.STRING and stack:
                outer_q = stack[-1][0]
                if len(outer_q) == 1 and outer_q in tok.string:
                    issues.append(f"{py_path.relative_to(ROOT)}:{tok.start[0]} nests {outer_q} inside f-string")

    assert not issues, "Python 3.10 incompatible f-strings:\n" + "\n".join(issues)
