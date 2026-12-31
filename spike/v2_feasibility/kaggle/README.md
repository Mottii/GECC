# DetectAI Stage 2 — Kaggle `$0` Operator Runbook

This directory runs the complete Stage 2 cross-cohort feasibility benchmark on **Kaggle's free infrastructure** while keeping GitHub (`Mottii/GECC`, branch `spike/v2-feasibility`) as the single source of truth.

## Three Zero-Cost Golden Rules
1. **0 GPU hrs for data & CPU models:** Jobs `01` and `02` strictly enforce `"enable_gpu": false` (using Kaggle's free 4 vCPU / ~30 GB RAM workers).
2. **Download once, mount forever:** Job `01` streams `TcgaTargetGtex_rsem_gene_tpm.gz` inside volatile `/tmp/`, deletes the raw `.gz`, and writes compact `.npz` caches (`< 2 GB`) mounted instantaneously by Jobs `02` and `03` via `kernel_sources`.
3. **Background commits only:** Use `push_kaggle_jobs.py` (`kaggle kernels push`, equivalent to **Save & Run All**) so quota stops deducting the exact second each run completes.

## One-Time Setup
1. **Phone-verify** your Kaggle account (Settings -> Phone Verification) to unlock free Internet and `T4 x2` GPU access.
2. Create an API token (Settings -> API -> Create New Token) and save it locally at `~/.kaggle/kaggle.json` (`chmod 600 ~/.kaggle/kaggle.json`). **Never commit `kaggle.json`.**
3. Install Kaggle CLI locally: `pip install kaggle`.
4. Push branch `spike/v2-feasibility` to GitHub (`git push -u origin spike/v2-feasibility`).
   - *Private repo fallback:* Upload `spike/v2_feasibility/` as a private Kaggle Dataset named `detectai-code`; all 3 notebooks check `/kaggle/input/detectai-code` first before cloning from GitHub.

## Exact Run Sequence
```bash
export KAGGLE_USERNAME="your-kaggle-username"

# Validate rendered metadata & Golden Rules offline first
python spike/v2_feasibility/kaggle/push_kaggle_jobs.py --job all --action push --dry-run

# Job 1: CPU-only UCSC Toil + External GEO ETL (0 GPU hrs)
python spike/v2_feasibility/kaggle/push_kaggle_jobs.py --job 01 --action push
python spike/v2_feasibility/kaggle/push_kaggle_jobs.py --job 01 --action status

# Job 2: CPU-only full 19,131-sample Naive vs Rank vs REO + QC benchmark (0 GPU hrs)
python spike/v2_feasibility/kaggle/push_kaggle_jobs.py --job 02 --action push
python spike/v2_feasibility/kaggle/push_kaggle_jobs.py --job 02 --action status

# Job 3: Dual-T4 GPU tiled-attention FP16 BulkRNABert benchmark (<0.25 GPU hrs)
python spike/v2_feasibility/kaggle/push_kaggle_jobs.py --job 03 --action push
python spike/v2_feasibility/kaggle/push_kaggle_jobs.py --job 03 --action status

# Pull compact final outputs (<50 MB) locally
python spike/v2_feasibility/kaggle/push_kaggle_jobs.py --job 03 --action pull
```

## Manual Web Upload Fallback
You can also upload each `.ipynb` file in Kaggle's web UI:
- **`01_prepare_data.ipynb`:** Accelerator **None**, Internet **ON**, click **Save Version → Save & Run All**.
- **`02_cpu_benchmark.ipynb`:** Accelerator **None**, Internet **ON**, **Add Input** → attach `01_prepare_data` output, **Save & Run All**.
- **`03_gpu_bulkrnabert.ipynb`:** Accelerator **GPU T4 x2**, Internet **ON**, **Add Input** → attach `01_prepare_data` + `02_cpu_benchmark` outputs, **Save & Run All**.
