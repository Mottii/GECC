# Presentation Outline — DetectAI

## Slide 1: Title
- DetectAI: Gene Expression Cancer Classifier
- Author: Almaz
- Track: Deep Learning (with Classic ML Benchmarking)

## Slide 2: Problem & User
- Problem: Identifying primary cancer origin from high-dimensional RNA-Seq expression profiles (`20,531` features) is complex and error-prone when relying on raw uncalibrated scores
- User: Bioinformaticians and clinical researchers exploring transcriptomic tumor classification
- Solution: Leak-free ML/DNN classifier + calibrated uncertainty + OOD gating + interactive web UI & offline-capable clinical assistant

## Slide 3: Data
- Source: UCI TCGA-PANCAN-HiSeq (`801` samples, `20,531` anonymized `gene_XXXX` features)
- 5 cancer classes (3.85:1 imbalance): `BRCA` (300), `KIRC` (146), `LUAD` (141), `PRAD` (136), `COAD` (78)
- Leak-free preprocessing: stratified 80/20 split (`640/161`) strictly *before* median imputation, top-2,000 variance selection, `StandardScaler`, and PCA

## Slide 4: Approach
- Baselines (leak-free 5-fold CV): Logistic Regression, Random Forest, SVM (RBF), HistGradientBoosting
- Main model: 4-layer PyTorch DNN (`1024→512→256→128`, BatchNorm, Dropout 0.4, AdamW, early stopping at epoch 11)
- Why compare honestly? Occam's Razor—in $p \gg n$ RNA-Seq data, linear models are strong baselines; DNN adds differentiable Input × Gradient attributions and latent space

## Slide 5: Results (Verified 5-Fold CV & Held-Out Test)
- **5-Fold Leak-Free CV:** Logistic Regression & DNN tie at **99.88% ± 0.25%** acc (**0.9989** Macro-F1); HistGradientBoosting & SVM **99.63%**; Random Forest **99.50%**
- **Held-Out Test (`N=161`):** Logistic Regression **99.38%** (1 error); Default DNN **98.76%** (2 errors, Macro-F1 **0.9849**); 12-trial tuned DNN refit **99.38%**
- **Calibration (`T = 1.4451`):** Test NLL improved **`0.0423 → 0.0357`**, ECE **`0.0097 → 0.0091`**
- **OOD Autoencoder:** **0 / 161** test false positives while catching zero-vectors & synthetic uniform noise

## Slide 6: Error Analysis
- 2 misclassifications on `X_test` (both `LUAD`):
  - `sample_129` (`LUAD → BRCA`): calibrated confidence drops `82.7% → 69.7%`, automatically flagged `< 0.75` for clinician review
  - `sample_507` (`LUAD → COAD`): calibrated confidence `89.2%` — proves why IHC/histopathology confirmation remains essential
- Curated UI demo profiles drawn strictly from held-out test split (`sample_329`, `sample_516`, `sample_129`)

## Slide 7: Limitations
- Small single-cohort dataset (`801` TCGA samples) — no external cohort validation yet
- 3.85:1 class imbalance (`BRCA` vs `COAD`)
- Anonymized UCI `gene_XXXX` IDs (external probe-to-HGNC mapping needed for named gene biology)
- Negative Input × Gradient means opposing class evidence, not necessarily down-regulated tumor suppressors

## Slide 8: What I Changed vs Standard Approach
- Fixed feature-selection, imputation, and hyperparameter-tuning data leakage
- Replaced naive uncalibrated softmax with validation-fitted $\log(T)$ temperature scaling (verified NLL/ECE gains)
- Added autoencoder OOD gating to catch blank/synthetic inputs
- Single-pass Input × Gradient attributions (supporting vs opposing features) + 2D PCA cohort map
- Hardened FastAPI + offline-capable pluggable AI assistant + 87 automated tests

## Slide 9: Conclusion & Future Work
- Honest, reproducible benchmark: Logistic Regression and DNN both reach 99.88% in 5-fold CV, while calibration + OOD + explainability make the prototype trustworthy
- Future work: external cohort validation (GEO/ICGC), HGNC gene mapping, biologically informed feature selection
- Code: https://github.com/Mottii/GECC
