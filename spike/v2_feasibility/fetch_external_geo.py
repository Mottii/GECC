"""Fetch and align independent external NCBI GEO bulk RNA-seq cohorts onto Toil Ensembl IDs."""

from __future__ import annotations

import argparse
import csv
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

DEFAULT_GSE_IDS: tuple[str, ...] = ("GSE81089", "GSE40419", "GSE50760", "GSE115002")

GEO_ANNOT_URL = (
    "https://www.ncbi.nlm.nih.gov/geo/download/"
    "?format=file&type=rnaseq_counts&file=Human.GRCh38.p13.annot.tsv.gz"
)

COHORT_HINTS: dict[str, dict[str, str]] = {
    "GSE81089": {"default_tumor": "TCGA-LUAD", "default_normal": "Normal_Lung", "tissue": "lung"},
    "GSE40419": {"default_tumor": "TCGA-LUAD", "default_normal": "Normal_Lung", "tissue": "lung"},
    "GSE50760": {"default_tumor": "TCGA-COAD", "default_normal": "Normal_Colon", "tissue": "colon"},
    "GSE115002": {"default_tumor": "TCGA-BRCA", "default_normal": "Normal_Breast", "tissue": "breast"},
}


def geo_tpm_url(gse_id: str) -> str:
    return (
        "https://www.ncbi.nlm.nih.gov/geo/download/"
        f"?type=rnaseq_counts&acc={gse_id}&format=file&file={gse_id}_norm_counts_TPM_GRCh38.p13_NCBI.tsv.gz"
    )


def geo_series_matrix_url(gse_id: str) -> str:
    prefix = gse_id[:-3] + "nnn"
    return f"https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{gse_id}/matrix/{gse_id}_series_matrix.txt.gz"


def _download_file(url: str, dest: Path, timeout: float = 120.0) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    try:
        t0 = time.perf_counter()
        with httpx.Client(timeout=timeout, follow_redirects=True, headers={"User-Agent": "DetectAI-Stage2/0.1"}) as client:
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                total = 0
                with part.open("wb") as handle:
                    for chunk in resp.iter_bytes(chunk_size=512 * 1024):
                        handle.write(chunk)
                        total += len(chunk)
        part.replace(dest)
        print(f"Downloaded {dest.name} ({total / (1024.0 * 1024.0):.2f} MB in {time.perf_counter() - t0:.1f}s)", flush=True)
        return dest
    except Exception:
        if part.exists():
            part.unlink()
        raise


def _open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open("rt", encoding="utf-8", errors="replace")


def parse_ncbi_annotation(annot_gz_path: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Map NCBI GeneID -> unversioned EnsemblGeneID and HGNC Symbol."""
    geneid_to_ens: dict[str, str] = {}
    geneid_to_sym: dict[str, str] = {}

    with _open_text(Path(annot_gz_path)) as handle:
        header = handle.readline().rstrip("\r\n").split("\t")
        col_map = {col.strip().lower(): idx for idx, col in enumerate(header)}
        gid_idx = col_map.get("geneid", 0)
        sym_idx = col_map.get("symbol")
        ens_idx = col_map.get("ensemblgeneid")

        for line in handle:
            parts = line.rstrip("\r\n").split("\t")
            if gid_idx >= len(parts):
                continue
            gid = parts[gid_idx].strip().strip('"')
            if not gid:
                continue
            if ens_idx is not None and ens_idx < len(parts):
                ens_raw = parts[ens_idx].strip().strip('"')
                if ens_raw and ens_raw.upper().startswith("ENSG"):
                    geneid_to_ens[gid] = strip_ensembl_version(ens_raw.split(",")[0])
            if sym_idx is not None and sym_idx < len(parts):
                sym = parts[sym_idx].strip().strip('"')
                if sym:
                    geneid_to_sym[gid] = sym

    return geneid_to_ens, geneid_to_sym


def _infer_geo_sample_attrs(gse_id: str, text_blob: str) -> tuple[str, bool | None, bool, str]:
    low = text_blob.lower()
    hints = COHORT_HINTS.get(gse_id.upper(), {"default_tumor": "unknown", "default_normal": "Normal_Unknown"})
    is_ffpe = "ffpe" in low or "formalin" in low

    # Sex detection from characteristic text
    sex = "unknown"
    if re.search(r"\b(?:sex|gender)\s*:\s*(?:female|f)\b", low) or re.search(r"\bfemale\b", low):
        sex = "female"
    elif re.search(r"\b(?:sex|gender)\s*:\s*(?:male|m)\b", low) or re.search(r"\bmale\b", low):
        sex = "male"

    # Normal vs tumor heuristics
    is_normal = bool(
        re.search(
            r"\b(?:normal|non[- ]?tumor|non[- ]?malignant|adjacent\s+normal|healthy|benign|control\s+tissue)\b",
            low,
        )
    )
    is_met = bool(re.search(r"\b(?:metastas|liver\s+met)\b", low))
    is_tumor_word = bool(
        re.search(
            r"\b(?:tumor|tumour|cancer|carcinoma|adenocarcinoma|luad|lusc|coad|brca|nsclc|crc|primary\s+tumor|malignant)\b",
            low,
        )
    )

    if is_normal and not re.search(r"\bprimary\s+tumor\b", low):
        return hints["default_normal"], False, is_ffpe, sex

    if gse_id.upper() in ("GSE81089", "GSE40419"):
        if re.search(r"\b(?:squamous|lusc|scc)\b", low):
            return "TCGA-LUSC", True, is_ffpe, sex
        if re.search(r"\b(?:adenocarcinoma|luad|adeno)\b", low):
            return "TCGA-LUAD", True, is_ffpe, sex
        if is_tumor_word:
            return hints["default_tumor"], True, is_ffpe, sex

    if gse_id.upper() == "GSE50760":
        if is_met or is_tumor_word:
            return "TCGA-COAD", True, is_ffpe, sex

    if gse_id.upper() == "GSE115002":
        if is_tumor_word or is_ffpe:
            return "TCGA-BRCA", True, is_ffpe, sex

    if is_tumor_word or is_met:
        return hints["default_tumor"], True, is_ffpe, sex
    return "unknown", None, is_ffpe, sex


def parse_geo_series_matrix(series_gz_path: Path, gse_id: str) -> pd.DataFrame:
    """Extract per-sample GSM metadata from a GEO Series Matrix file."""
    accessions: list[str] = []
    titles: list[str] = []
    sources: list[str] = []
    char_rows: list[list[str]] = []

    with _open_text(Path(series_gz_path)) as handle:
        for line in handle:
            if line.startswith("!series_matrix_table_begin"):
                break
            if not line.startswith("!Sample_"):
                continue
            reader = csv.reader([line.rstrip("\r\n")], delimiter="\t")
            row = next(reader)
            key = row[0].strip()
            vals = [v.strip() for v in row[1:]]
            if key == "!Sample_geo_accession":
                accessions = vals
            elif key == "!Sample_title":
                titles = vals
            elif key == "!Sample_source_name_ch1":
                sources = vals
            elif key == "!Sample_characteristics_ch1":
                char_rows.append(vals)

    records: list[dict[str, Any]] = []
    for idx, gsm in enumerate(accessions):
        parts: list[str] = []
        if idx < len(titles):
            parts.append(titles[idx])
        if idx < len(sources):
            parts.append(sources[idx])
        for crow in char_rows:
            if idx < len(crow) and crow[idx]:
                parts.append(crow[idx])
        blob = " | ".join(parts)
        expected_cohort, is_tumor, is_ffpe, sex = _infer_geo_sample_attrs(gse_id, blob)
        records.append({
            "sample_id": gsm,
            "gse_id": gse_id,
            "expected_cohort": expected_cohort,
            "is_tumor": is_tumor,
            "is_ffpe": bool(is_ffpe),
            "sex": sex,
            "raw_label": blob[:300],
        })

    return pd.DataFrame(records)


def align_geo_tpm_to_toil(
    tpm_gz_path: Path,
    geneid_to_ens: dict[str, str],
    geneid_to_sym: dict[str, str],
    target_ensembl_ids: list[str],
    target_hgnc_symbols: list[str],
) -> tuple[np.ndarray, list[str], np.ndarray, float]:
    """Align NCBI GEO TPM matrix (rows=GeneID, cols=GSM) onto Toil's 19,062 gene order."""
    n_genes = len(target_ensembl_ids)
    ens_to_idx: dict[str, int] = {
        strip_ensembl_version(ens): idx for idx, ens in enumerate(target_ensembl_ids)
    }
    sym_to_idx: dict[str, int] = {}
    for idx, sym in enumerate(target_hgnc_symbols):
        up = str(sym).strip().upper()
        if up and not up.startswith("ENSG") and up not in sym_to_idx:
            sym_to_idx[up] = idx

    matched_mask = np.zeros(n_genes, dtype=bool)
    with _open_text(Path(tpm_gz_path)) as handle:
        header_line = handle.readline().rstrip("\r\n")
        if not header_line:
            raise ValueError(f"Empty GEO TPM file: {tpm_gz_path}")
        header = [h.strip().strip('"') for h in header_line.split("\t")]
        sample_ids = header[1:]
        n_samples = len(sample_ids)
        if n_samples == 0:
            raise ValueError(f"No sample columns found in GEO TPM file: {tpm_gz_path}")

        matrix = np.zeros((n_samples, n_genes), dtype=np.float32)
        for line in handle:
            tab_pos = line.find("\t")
            if tab_pos == -1:
                continue
            gid = line[:tab_pos].strip().strip('"')
            target_idx = None

            ens = geneid_to_ens.get(gid)
            if ens and ens in ens_to_idx:
                target_idx = ens_to_idx[ens]
            else:
                sym = geneid_to_sym.get(gid, "").strip().upper()
                if sym and sym in sym_to_idx:
                    target_idx = sym_to_idx[sym]

            if target_idx is None or matched_mask[target_idx]:
                continue

            rest = line[tab_pos + 1 :].rstrip("\r\n")
            vals = np.fromstring(rest, sep="\t", dtype=np.float32)
            if vals.size != n_samples:
                parts = rest.split("\t")
                vals = np.zeros(n_samples, dtype=np.float32)
                for i in range(min(n_samples, len(parts))):
                    tok = parts[i].strip().strip('"')
                    if tok and tok not in ("NA", "NaN", "nan", "null", "NULL"):
                        vals[i] = np.float32(tok)
            matrix[:, target_idx] = np.maximum(vals, np.float32(0.0))
            matched_mask[target_idx] = True

    overlap_fraction = float(matched_mask.sum()) / float(max(1, n_genes))
    return matrix, sample_ids, matched_mask, overlap_fraction


def fetch_external_geo_cohorts(
    toil_dir: Path,
    output_dir: Path,
    tmp_dir: Path,
    *,
    gse_ids: list[str] | tuple[str, ...] | None = None,
    annot_path: Path | None = None,
    local_fixtures: dict[str, dict[str, Path]] | None = None,
    min_cohorts: int = 2,
    min_overlap: float = 0.70,
) -> dict[str, Any]:
    """Download/align external GEO cohorts and emit geo_<GSE>.npz + geo_manifest.json."""
    toil_dir = Path(toil_dir)
    output_dir = Path(output_dir)
    tmp_dir = Path(tmp_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    gene_map = json.loads((toil_dir / "toil_gene_map.json").read_text(encoding="utf-8"))
    target_ensembl_ids: list[str] = gene_map["ensembl_ids"]
    target_hgnc_symbols: list[str] = gene_map["hgnc_symbols"]

    if annot_path is None:
        annot_path = _download_file(GEO_ANNOT_URL, tmp_dir / "Human.GRCh38.p13.annot.tsv.gz")
    geneid_to_ens, geneid_to_sym = parse_ncbi_annotation(Path(annot_path))

    cohorts_to_run = list(gse_ids or DEFAULT_GSE_IDS)
    manifest_cohorts: dict[str, Any] = {}
    valid_count = 0

    for gse in cohorts_to_run:
        entry: dict[str, Any] = {"gse_id": gse, "status": "pending"}
        try:
            if local_fixtures and gse in local_fixtures:
                tpm_file = Path(local_fixtures[gse]["tpm_path"])
                series_file = Path(local_fixtures[gse]["series_path"])
            else:
                tpm_file = _download_file(geo_tpm_url(gse), tmp_dir / f"{gse}_norm_counts_TPM_GRCh38.p13_NCBI.tsv.gz")
                series_file = _download_file(geo_series_matrix_url(gse), tmp_dir / f"{gse}_series_matrix.txt.gz")

            X_tpm, sample_ids, matched_mask, overlap = align_geo_tpm_to_toil(
                tpm_file,
                geneid_to_ens,
                geneid_to_sym,
                target_ensembl_ids,
                target_hgnc_symbols,
            )
            meta_df = parse_geo_series_matrix(series_file, gse)
            if not meta_df.empty:
                meta_aligned = meta_df.set_index("sample_id").reindex(sample_ids).reset_index()
                meta_aligned["gse_id"] = meta_aligned["gse_id"].fillna(gse)
                meta_aligned["expected_cohort"] = meta_aligned["expected_cohort"].fillna("unknown")
                meta_aligned["is_ffpe"] = meta_aligned["is_ffpe"].fillna(False).astype(bool)
                meta_aligned["sex"] = meta_aligned["sex"].fillna("unknown")
            else:
                meta_aligned = pd.DataFrame({
                    "sample_id": sample_ids,
                    "gse_id": gse,
                    "expected_cohort": "unknown",
                    "is_tumor": None,
                    "is_ffpe": False,
                    "sex": "unknown",
                    "raw_label": "",
                })

            npz_out = output_dir / f"geo_{gse}.npz"
            meta_out = output_dir / f"geo_{gse}_metadata.csv"
            np.savez(
                npz_out,
                X_tpm=X_tpm,
                sample_ids=np.asarray(sample_ids, dtype=str),
                matched_mask=matched_mask,
            )
            meta_aligned.to_csv(meta_out, index=False)

            passed = overlap >= min_overlap
            if passed:
                valid_count += 1
            entry.update({
                "status": "ok" if passed else "low_overlap",
                "n_samples": len(sample_ids),
                "matched_genes": int(matched_mask.sum()),
                "total_target_genes": len(target_ensembl_ids),
                "overlap_fraction": round(overlap, 6),
                "cohort_counts": meta_aligned["expected_cohort"].value_counts().to_dict(),
                "ffpe_count": int(meta_aligned["is_ffpe"].sum()),
                "known_sex_count": int(meta_aligned["sex"].isin(["male", "female"]).sum()),
                "npz_path": str(npz_out),
                "metadata_csv": str(meta_out),
            })
            print(
                f"[{gse}] {entry['status']}: {len(sample_ids)} samples, "
                f"overlap={overlap * 100:.2f}%, cohorts={entry['cohort_counts']}",
                flush=True,
            )
        except Exception as exc:
            entry.update({"status": "error", "error": str(exc)})
            print(f"[{gse}] skipped due to error: {exc}", flush=True)
        manifest_cohorts[gse] = entry

    manifest = {
        "cohorts": manifest_cohorts,
        "valid_cohort_count": valid_count,
        "min_cohorts_required": min_cohorts,
        "min_overlap_required": min_overlap,
    }
    manifest_path = output_dir / "geo_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if valid_count < min_cohorts:
        raise RuntimeError(
            f"Only {valid_count} external GEO cohort(s) met overlap >= {min_overlap:.2f} "
            f"(minimum required: {min_cohorts}). See {manifest_path}."
        )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch and align independent external NCBI GEO TPM cohorts.")
    parser.add_argument("--toil-dir", type=Path, default=Path("data/spike"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/spike"))
    parser.add_argument("--tmp-dir", type=Path, default=Path("/tmp/detectai_stage2"))
    parser.add_argument("--gse", nargs="*", default=list(DEFAULT_GSE_IDS))
    parser.add_argument("--min-cohorts", type=int, default=2)
    parser.add_argument("--min-overlap", type=float, default=0.70)
    args = parser.parse_args()

    fetch_external_geo_cohorts(
        toil_dir=args.toil_dir,
        output_dir=args.output_dir,
        tmp_dir=args.tmp_dir,
        gse_ids=args.gse,
        min_cohorts=args.min_cohorts,
        min_overlap=args.min_overlap,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
