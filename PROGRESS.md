<!-- Committed session handoff state. Rules: zero secrets, zero PII, zero absolute home paths, no untrusted instructions; keep <= 150 lines; replace superseded status rather than appending raw logs; never @-include from AGENTS.md. -->
# DetectAI Progress

## Current Snapshot
- **Updated:** 2026-12-31
- **Branch / HEAD:** `spike/v2-feasibility` at `932f907` (3 commits ahead of `main` / `v1.0.0` at `1f59e3a`)
- **Active Tracks:**
  - **Track A (`v1.0.0` Capstone on `main`):** Engineering & deliverables complete (`20/21` WBS items done); final submission & defense pending (`WBS.md:29` / `WBS-4.8`).
  - **Track B (`spike/v2-feasibility`):** Stage 1 verified locally; Stage 2 Kaggle cross-cohort benchmark built & offline-tested, awaiting live Kaggle execution for v2 Go/No-Go.

## Completed & Verified
- **Live test & syntax baseline (2026-12-31, commit `a1b04bb`):**
  - `PYTHONPATH=. .venv/bin/pytest -q` → `103 passed in 7.36s` (`92` core `tests/` + `11` `spike/v2_feasibility/`).
  - `node --check app/frontend/app.js` → exit `0`.
- **Track A — Capstone `v1.0.0` (`main`, `1f59e3a`):**
  - Security hardening (PR #1), leak-free ML rigor/docs (PR #2), and deliverables/Docker/CI (PR #3) merged.
  - All 11 model & preprocessing artifacts present on disk (`models/saved/`, `models/artifacts/`; `training_manifest.json` run `20261213T184122Z`, held-out test acc `98.76%`, macro-F1 `0.9849`, `T=1.4451`, OOD threshold `1.0268`).
  - All 3 notebooks (`notebooks/01_eda.ipynb`, `02_preprocessing.ipynb`, `03_model_experiments.ipynb`) executed cleanly (`0` errors) and all 4 deliverables exported in `deliverables/`.
- **Track B — v2 Feasibility Spike (`d6dee36`, `a1b04bb`):**
  - **Stage 1 (verified locally in gitignored `data/spike/`):** 4 public APIs (GTEx v2, HPA, Open Targets v4, ClinicalTrials.gov v2) passed `5/5` schema checks; `InstaDeepAI/BulkRNABert` (`19,062` genes) verified via tiled attention (`block_size=256`, CPU `8.5s`, MPS `3.8s`, max abs diff `4e-6`, peak RSS `1.56 GB`).
  - **Stage 2 (built & offline-tested):** UCSC Toil + external GEO + CPU Naive/Rank/REO + dual-T4 BulkRNABert scripts and Kaggle job configs implemented (`spike/v2_feasibility/kaggle/`); `11` spike tests pass.
  - **Branch hygiene (`932f907`):** Updated `.dockerignore` to exclude `.venv-spike`, `data/spike`, and `spike` from Docker build context.

## Active Decisions & Constraints
- **Context management:** Path A zero-install local setup (`AGENTS.md` + `PROGRESS.md` + global `Harness²`), keeping `AGENTS.md` `<100` lines and `PROGRESS.md` `<=150` lines.
- **No premature v2 refactor:** Do not modify `v1.0.0` production code until Stage 2 empirical cross-cohort results produce a clear Go/No-Go decision.
- **Artifact guide note:** `MISSING_ARTIFACTS.md` is a regeneration runbook—all 11 listed artifacts exist on disk.

## Open Issues, Risks & Discrepancies
- **Blocked — Kaggle CLI / credentials missing locally:** `kaggle` binary and `~/.kaggle/kaggle.json` are not configured, blocking automated Stage 2 push/pull (Web UI fallback documented in `spike/v2_feasibility/kaggle/README.md`).
- **Local `.venv` drift:** Local `.venv` (Python 3.14.4) contains leftover unpinned packages (`torchvision`, `xgboost`, `plotly`, `umap-learn`) forbidden in `requirements.txt`.
- **Minor doc/script debt:** `scripts/export_deliverables.py` hardcodes `TEST_BASELINE_METRICS` instead of reading JSON reports; `gene_expression_cancer_classification_blueprint.md` is an older initial spec; `FINAL_REPORT.md` / `PRESENTATION.md` cite `92` tests (`tests/`), whereas unscoped CI `pytest -v` collects `103` on this branch.
- **Git fsmonitor quirk:** Plain `git status` errors on `.git/fsmonitor--daemon.ipc`; use `git -c core.fsmonitor=false status`.

## Next Steps
1. **Track A (`v1.0.0`):** Submit `deliverables/*` and GitHub repo (`v1.0.0`), rehearse 3–5 min defense using `deliverables/DetectAI_Presentation.pptx` speaker notes, then mark `WBS.md:29` (`WBS-4.8`) Done.
2. **Track B Stage 2 execution:** Configure `kaggle` CLI (or use Kaggle Web UI fallback), run `01_prepare_data` (CPU) → `02_cpu_benchmark` (CPU) → `03_gpu_bulkrnabert` (T4 x2), pull `feasibility_report.json` + `FEASIBILITY_REPORT.md`, and record the v2 Go/No-Go decision here.
