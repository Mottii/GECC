# Work Breakdown Structure — DetectAI

## Week 1: Setup & Data
- [x] Define problem and select track
- [x] Find and download TCGA-PANCAN dataset
- [x] Set up project structure (src/, app/, tests/)
- [x] Implement data download & preprocessing pipeline

## Week 2: Baseline & EDA
- [x] Implement EDA (distributions, class balance, PCA visualization)
- [x] Train baseline models (LR, RF, SVM, HistGradientBoosting)
- [x] Build cross-validation pipeline
- [x] Document baseline performance

## Week 3: Main Solution
- [x] Implement DNN architecture (4 hidden layers, BatchNorm, Dropout)
- [x] Implement training loop (AdamW, CosineAnnealingLR, early stopping)
- [x] Hyperparameter tuning (random search)
- [x] Evaluate final model (classification report, confusion matrix, ROC curves)

## Week 4: API, Frontend, Hardening & Deliverables
- [x] Build FastAPI REST API (`predict`, `health`, `metadata`, `reload`, `demo_profiles`, AI endpoints)
- [x] Build interactive frontend (PCA scatter, attribution charts, AI chat assistant, file upload)
- [x] Security hardening (SSRF/credential isolation, DOM XSS remediation, `sessionStorage` keys, CORS & headers)
- [x] ML rigor fixes (leak-free CV/tuning/imputation, unconstrained $\log(T)$ calibration, single-pass attributions)
- [x] Write and pass automated test suite (API, inference, ML pipeline, security, edge cases)
- [x] Harden Docker configuration (`.dockerignore`, non-root user, CPU PyTorch wheels, `/health` check) and GitHub Actions CI
- [x] Execute Jupyter notebooks with embedded outputs and export Capstone deliverables (`deliverables/`)
- [ ] Submit deliverables
