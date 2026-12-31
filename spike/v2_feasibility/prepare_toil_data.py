"""Memory-safe UCSC Xena Toil streamer aligned to BulkRNABert's 19,062 Ensembl IDs."""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spike.v2_feasibility.spike_utils import strip_ensembl_version

TOIL_TPM_URLS = (
    "https://toil-xena-hub.s3.us-east-1.amazonaws.com/download/TcgaTargetGtex_rsem_gene_tpm.gz",
    "https://toil.xenahubs.net/download/TcgaTargetGtex_rsem_gene_tpm.gz",
)
TOIL_PHENOTYPE_URL = "https://toil.xenahubs.net/download/TcgaTargetGTEX_phenotype.txt.gz"
TOIL_PROBEMAP_URL = "https://toil.xenahubs.net/download/probeMap/gencode.v23.annotation.gene.probemap"

BULKRNABERT_REPO_ID = "InstaDeepAI/BulkRNABert"
SEX_MARKER_ENSEMBL: dict[str, str] = {
    "XIST": "ENSG00000229807",
    "RPS4Y1": "ENSG00000129824",
    "UTY": "ENSG00000183878",
    "DDX3Y": "ENSG00000067048",
    "KDM5D": "ENSG00000012817",
}

TCGA_DISEASE_TO_CODE: dict[str, str] = {
    "acute myeloid leukemia": "TCGA-LAML",
    "adrenocortical cancer": "TCGA-ACC",
    "adrenocortical carcinoma": "TCGA-ACC",
    "bladder urothelial carcinoma": "TCGA-BLCA",
    "brain lower grade glioma": "TCGA-LGG",
    "breast invasive carcinoma": "TCGA-BRCA",
    "cervical & endocervical cancer": "TCGA-CESC",
    "cervical squamous cell carcinoma and endocervical adenocarcinoma": "TCGA-CESC",
    "cholangiocarcinoma": "TCGA-CHOL",
    "colon adenocarcinoma": "TCGA-COAD",
    "diffuse large b-cell lymphoma": "TCGA-DLBC",
    "esophageal carcinoma": "TCGA-ESCA",
    "glioblastoma multiforme": "TCGA-GBM",
    "head & neck squamous cell carcinoma": "TCGA-HNSC",
    "head and neck squamous cell carcinoma": "TCGA-HNSC",
    "kidney chromophobe": "TCGA-KICH",
    "kidney clear cell carcinoma": "TCGA-KIRC",
    "kidney renal clear cell carcinoma": "TCGA-KIRC",
    "kidney papillary cell carcinoma": "TCGA-KIRP",
    "kidney renal papillary cell carcinoma": "TCGA-KIRP",
    "liver hepatocellular carcinoma": "TCGA-LIHC",
    "lung adenocarcinoma": "TCGA-LUAD",
    "lung squamous cell carcinoma": "TCGA-LUSC",
    "lymphoid neoplasm diffuse large b-cell lymphoma": "TCGA-DLBC",
    "mesothelioma": "TCGA-MESO",
    "ovarian serous cystadenocarcinoma": "TCGA-OV",
    "pancreatic adenocarcinoma": "TCGA-PAAD",
    "pheochromocytoma & paraganglioma": "TCGA-PCPG",
    "pheochromocytoma and paraganglioma": "TCGA-PCPG",
    "prostate adenocarcinoma": "TCGA-PRAD",
    "rectum adenocarcinoma": "TCGA-READ",
    "sarcoma": "TCGA-SARC",
    "skin cutaneous melanoma": "TCGA-SKCM",
    "stomach adenocarcinoma": "TCGA-STAD",
    "testicular germ cell tumor": "TCGA-TGCT",
    "testicular germ cell tumors": "TCGA-TGCT",
    "thymoma": "TCGA-THYM",
    "thyroid carcinoma": "TCGA-THCA",
    "uterine carcinosarcoma": "TCGA-UCS",
    "uterine corpus endometrioid carcinoma": "TCGA-UCEC",
    "uterine corpus endometrial carcinoma": "TCGA-UCEC",
    "uveal melanoma": "TCGA-UVM",
}


def _slugify(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", str(text).strip()).strip("_")
    return cleaned or "Unknown"


def _download_streaming(urls: tuple[str, ...] | list[str], dest: Path, timeout: float = 120.0) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Using existing file: {dest} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        return dest

    last_err: Exception | None = None
    for url in urls:
        part_path = dest.with_suffix(dest.suffix + ".part")
        try:
            print(f"Downloading {url} -> {dest}", flush=True)
            t0 = time.perf_counter()
            total_bytes = 0
            last_report = t0
            with httpx.Client(timeout=timeout, follow_redirects=True, headers={"User-Agent": "DetectAI-Stage2/0.1"}) as client:
                with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    with part_path.open("wb") as handle:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                            handle.write(chunk)
                            total_bytes += len(chunk)
                            now = time.perf_counter()
                            if now - last_report >= 10.0:
                                mb = total_bytes / (1024.0 * 1024.0)
                                print(f"  ... {mb:.1f} MB downloaded ({now - t0:.1f}s)", flush=True)
                                last_report = now
            part_path.replace(dest)
            elapsed = time.perf_counter() - t0
            print(f"Finished {dest.name}: {total_bytes / (1024.0 * 1024.0):.1f} MB in {elapsed:.1f}s", flush=True)
            return dest
        except Exception as exc:
            last_err = exc
            if part_path.exists():
                part_path.unlink()
            print(f"Download failed from {url}: {exc}", flush=True)

    raise RuntimeError(f"Failed to download {dest.name} from all candidate URLs: {last_err}")


def load_probemap(probemap_path: Path) -> dict[str, str]:
    """Load GENCODE probeMap mapping unversioned Ensembl ID -> HGNC symbol."""
    mapping: dict[str, str] = {}
    opener = gzip.open if probemap_path.suffix == ".gz" else open
    with opener(probemap_path, "rt", encoding="utf-8", errors="replace") as handle:
        header = handle.readline().rstrip("\r\n").split("\t")
        id_col = 0
        gene_col = 1
        for idx, name in enumerate(header):
            low = name.strip().lower()
            if low == "id":
                id_col = idx
            elif low == "gene":
                gene_col = idx
        for line in handle:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) <= max(id_col, gene_col):
                continue
            ens = strip_ensembl_version(parts[id_col])
            sym = parts[gene_col].strip()
            if ens.startswith("ENSG") and sym:
                mapping[ens] = sym
    return mapping


def load_target_ensembl_ids(gene_list_path: Path | None, tmp_dir: Path) -> list[str]:
    """Load BulkRNABert's exact ordered 19,062 unversioned Ensembl gene IDs."""
    if gene_list_path is not None:
        path = Path(gene_list_path)
        if path.suffix.lower() == ".json":
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and "ensembl_ids" in raw:
                raw = raw["ensembl_ids"]
            return [strip_ensembl_version(g) for g in raw]
        if path.suffix.lower() == ".csv":
            with path.open("rt", encoding="utf-8") as handle:
                cols = handle.readline().strip().split(",")
            return [strip_ensembl_version(c) for c in cols if c and c.strip().lower() != "identifier"]
        lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return [strip_ensembl_version(g) for g in lines]

    from huggingface_hub import hf_hub_download

    csv_path = None
    for local_only in (True, False):
        try:
            csv_path = hf_hub_download(
                repo_id=BULKRNABERT_REPO_ID,
                filename="data/tcga_sample.csv",
                repo_type="model",
                cache_dir=str(tmp_dir / "hf_cache"),
                local_files_only=local_only,
            )
            break
        except OSError:
            if not local_only:
                raise
    if csv_path is None:
        raise RuntimeError("Could not retrieve BulkRNABert gene schema from Hugging Face.")
    with open(csv_path, "rt", encoding="utf-8") as handle:
        cols = handle.readline().strip().split(",")
    return [strip_ensembl_version(c) for c in cols if c and c.strip().lower() != "identifier"]


def _normalize_gender(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "unknown"
    text = str(val).strip().lower()
    if text in ("male", "m"):
        return "male"
    if text in ("female", "f"):
        return "female"
    return "unknown"


def _derive_cohort_label(study: str, disease: str, primary_site: str, detailed: str) -> str:
    study_up = study.strip().upper()
    disease_low = disease.strip().lower()
    if study_up == "TCGA":
        if disease_low in TCGA_DISEASE_TO_CODE:
            return TCGA_DISEASE_TO_CODE[disease_low]
        return f"TCGA-{_slugify(disease or detailed or primary_site).upper()}"
    if study_up == "GTEX":
        label = primary_site or disease or detailed
        return f"GTEX-{_slugify(label)}"
    if study_up == "TARGET":
        label = disease or detailed or primary_site
        return f"TARGET-{_slugify(label).upper()}"
    return f"{study_up or 'OTHER'}-{_slugify(disease or primary_site or detailed)}"


def parse_toil_phenotype(phenotype_path: Path) -> pd.DataFrame:
    """Parse UCSC Xena Toil phenotype table (Latin-1 encoded) into harmonized metadata."""
    df = pd.read_csv(
        phenotype_path,
        sep="\t",
        encoding="latin-1",
        low_memory=False,
    )
    col_lookup = {col.strip().lower(): col for col in df.columns}

    def _get_col(*candidates: str) -> pd.Series:
        for cand in candidates:
            if cand.lower() in col_lookup:
                return df[col_lookup[cand.lower()]].fillna("").astype(str).str.strip()
        return pd.Series([""] * len(df), index=df.index, dtype=str)

    sample_ids = _get_col("sample", "_sample_id", "sample_id")
    study = _get_col("_study", "study").str.upper()
    primary_site = _get_col("_primary_site", "primary_site")
    disease = _get_col("primary disease or tissue", "primary_disease", "disease")
    detailed = _get_col("detailed_category", "detailed")
    sample_type = _get_col("_sample_type", "sample_type")
    raw_gender = _get_col("_gender", "gender", "sex")

    gender = raw_gender.map(_normalize_gender)
    st_low = sample_type.str.lower()
    is_tcga_solid_normal = (study == "TCGA") & st_low.str.contains("normal", na=False)
    is_tumor = ((study == "TCGA") | (study == "TARGET")) & ~st_low.str.contains("normal", na=False)

    cohort_labels = [
        _derive_cohort_label(st, dis, site, det)
        for st, dis, site, det in zip(study, disease, primary_site, detailed)
    ]

    out = pd.DataFrame({
        "sample_id": sample_ids,
        "study": study,
        "primary_site": primary_site,
        "detailed_category": detailed,
        "primary_disease": disease,
        "sample_type": sample_type,
        "gender": gender,
        "is_tumor": is_tumor.astype(bool),
        "is_tcga_solid_normal": is_tcga_solid_normal.astype(bool),
        "cohort_label": cohort_labels,
    })
    out = out[out["sample_id"] != ""].drop_duplicates(subset=["sample_id"], keep="first").reset_index(drop=True)
    return out


def _parse_numeric_row(raw_values: str, n_expected: int) -> np.ndarray:
    arr = np.fromstring(raw_values, sep="\t", dtype=np.float32)
    if arr.size == n_expected:
        return arr
    parts = raw_values.split("\t")
    parsed = np.empty(n_expected, dtype=np.float32)
    default_val = np.float32(np.log2(0.001))
    for i in range(n_expected):
        if i >= len(parts):
            parsed[i] = default_val
            continue
        tok = parts[i].strip()
        if not tok or tok in ("NA", "NaN", "nan", "null", "NULL"):
            parsed[i] = default_val
        else:
            parsed[i] = np.float32(tok)
    return parsed


def stream_toil_tpm_gz(
    tpm_gz_path: Path,
    target_ensembl_ids: list[str],
    valid_sample_ids: set[str] | None = None,
) -> tuple[np.ndarray, list[str], dict[str, int]]:
    """Stream gzipped UCSC Toil gene TPM matrix directly into a float32 array."""
    gene_to_idx: dict[str, int] = {
        strip_ensembl_version(ens): idx for idx, ens in enumerate(target_ensembl_ids)
    }
    n_genes = len(target_ensembl_ids)
    default_log2 = np.float32(np.log2(0.001))

    opener = gzip.open if tpm_gz_path.suffix == ".gz" else open
    with opener(tpm_gz_path, "rt", encoding="utf-8", errors="replace") as handle:
        header_line = handle.readline().rstrip("\r\n")
        if not header_line:
            raise ValueError(f"Empty Toil matrix file: {tpm_gz_path}")
        header_parts = header_line.split("\t")
        all_samples = [s.strip() for s in header_parts[1:]]
        n_total_samples = len(all_samples)

        if valid_sample_ids is not None:
            keep_indices = np.asarray(
                [i for i, sid in enumerate(all_samples) if sid in valid_sample_ids],
                dtype=np.int64,
            )
            sample_ids = [all_samples[int(i)] for i in keep_indices]
        else:
            keep_indices = None
            sample_ids = all_samples

        if not sample_ids:
            raise ValueError("No matching sample IDs between Toil matrix header and phenotype table.")

        matrix = np.full((len(sample_ids), n_genes), default_log2, dtype=np.float32)
        rows_scanned = 0
        rows_matched = 0
        seen_genes: set[int] = set()
        t0 = time.perf_counter()

        for line in handle:
            rows_scanned += 1
            tab_pos = line.find("\t")
            if tab_pos == -1:
                continue
            raw_gene = line[:tab_pos].strip()
            ens_base = strip_ensembl_version(raw_gene)
            target_idx = gene_to_idx.get(ens_base)
            if target_idx is None or target_idx in seen_genes:
                continue

            rest = line[tab_pos + 1 :].rstrip("\r\n")
            row_vals = _parse_numeric_row(rest, n_total_samples)
            if keep_indices is not None:
                row_vals = row_vals[keep_indices]
            matrix[:, target_idx] = row_vals
            seen_genes.add(target_idx)
            rows_matched += 1

            if rows_scanned % 10000 == 0:
                print(
                    f"  ... scanned {rows_scanned} rows, matched {rows_matched}/{n_genes} ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    stats = {
        "rows_scanned": rows_scanned,
        "rows_matched": rows_matched,
        "target_genes": n_genes,
        "missing_genes": n_genes - rows_matched,
        "n_samples": len(sample_ids),
    }
    return matrix, sample_ids, stats


def prepare_toil_dataset(
    output_dir: Path,
    tmp_dir: Path,
    *,
    tpm_gz_path: Path | None = None,
    phenotype_path: Path | None = None,
    probemap_path: Path | None = None,
    gene_list_path: Path | None = None,
    keep_raw: bool = False,
) -> dict[str, Any]:
    """Run full memory-safe UCSC Toil harmonization and emit compact numpy/csv/json outputs."""
    output_dir = Path(output_dir)
    tmp_dir = Path(tmp_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    downloaded_tpm = False
    if phenotype_path is None:
        phenotype_path = _download_streaming((TOIL_PHENOTYPE_URL,), tmp_dir / "TcgaTargetGTEX_phenotype.txt.gz")
    if probemap_path is None:
        probemap_path = _download_streaming((TOIL_PROBEMAP_URL,), tmp_dir / "gencode.v23.annotation.gene.probemap")
    if tpm_gz_path is None:
        tpm_gz_path = _download_streaming(TOIL_TPM_URLS, tmp_dir / "TcgaTargetGtex_rsem_gene_tpm.gz", timeout=300.0)
        downloaded_tpm = True

    target_ensembl_ids = load_target_ensembl_ids(gene_list_path, tmp_dir)
    probemap = load_probemap(Path(probemap_path))
    hgnc_symbols = [probemap.get(ens, ens) for ens in target_ensembl_ids]

    meta_df = parse_toil_phenotype(Path(phenotype_path))
    valid_ids = set(meta_df["sample_id"].tolist())

    X_log2, sample_ids, stats = stream_toil_tpm_gz(
        Path(tpm_gz_path),
        target_ensembl_ids,
        valid_sample_ids=valid_ids,
    )

    meta_aligned = meta_df.set_index("sample_id").loc[sample_ids].reset_index()

    sex_marker_indices: dict[str, int | None] = {}
    ens_to_idx = {ens: idx for idx, ens in enumerate(target_ensembl_ids)}
    sym_to_idx: dict[str, int] = {}
    for idx, sym in enumerate(hgnc_symbols):
        up = sym.strip().upper()
        if up not in sym_to_idx:
            sym_to_idx[up] = idx
    for sym, ens in SEX_MARKER_ENSEMBL.items():
        if ens in ens_to_idx:
            sex_marker_indices[sym] = ens_to_idx[ens]
        elif sym in sym_to_idx:
            sex_marker_indices[sym] = sym_to_idx[sym]
        else:
            sex_marker_indices[sym] = None

    npz_path = output_dir / "toil_harmonized.npz"
    np.savez(
        npz_path,
        X_log2=X_log2,
        sample_ids=np.asarray(sample_ids, dtype=str),
        ensembl_ids=np.asarray(target_ensembl_ids, dtype=str),
        hgnc_symbols=np.asarray(hgnc_symbols, dtype=str),
    )

    meta_path = output_dir / "toil_metadata.csv"
    meta_aligned.to_csv(meta_path, index=False)

    gene_map = {
        "ensembl_ids": target_ensembl_ids,
        "hgnc_symbols": hgnc_symbols,
        "sex_marker_indices": sex_marker_indices,
        "coverage_stats": stats,
        "study_counts": meta_aligned["study"].value_counts().to_dict(),
        "cohort_count": int(meta_aligned["cohort_label"].nunique()),
        "tcga_solid_normal_count": int(meta_aligned["is_tcga_solid_normal"].sum()),
    }
    gene_map_path = output_dir / "toil_gene_map.json"
    gene_map_path.write_text(json.dumps(gene_map, indent=2), encoding="utf-8")

    raw_deleted = False
    if downloaded_tpm and not keep_raw and Path(tpm_gz_path).exists():
        Path(tpm_gz_path).unlink()
        raw_deleted = True

    summary = {
        "toil_npz": str(npz_path),
        "toil_npz_mb": round(npz_path.stat().st_size / (1024.0 * 1024.0), 2),
        "toil_metadata_csv": str(meta_path),
        "toil_gene_map_json": str(gene_map_path),
        "raw_archive_deleted": raw_deleted,
        **stats,
        "study_counts": gene_map["study_counts"],
        "cohort_count": gene_map["cohort_count"],
        "tcga_solid_normal_count": gene_map["tcga_solid_normal_count"],
        "sex_marker_indices": sex_marker_indices,
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Stream UCSC Xena Toil into compact BulkRNABert-aligned NPZ cache.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/spike"))
    parser.add_argument("--tmp-dir", type=Path, default=Path("/tmp/detectai_stage2"))
    parser.add_argument("--tpm-gz", type=Path, default=None)
    parser.add_argument("--phenotype", type=Path, default=None)
    parser.add_argument("--probemap", type=Path, default=None)
    parser.add_argument("--gene-list", type=Path, default=None)
    parser.add_argument("--keep-raw", action="store_true")
    args = parser.parse_args()

    prepare_toil_dataset(
        output_dir=args.output_dir,
        tmp_dir=args.tmp_dir,
        tpm_gz_path=args.tpm_gz,
        phenotype_path=args.phenotype,
        probemap_path=args.probemap,
        gene_list_path=args.gene_list,
        keep_raw=args.keep_raw,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
