# Final Report — DetectAI: Gene Expression Cancer Classifier

**Author:** Almaz

## 1. Introduction
Cancer type identification from RNA-Seq gene expression data is a core computational oncology problem, especially for cancers of unknown primary (CUP). DetectAI is an end-to-end research prototype that classifies five primary TCGA cancer cohorts from transcriptomic profiles and pairs the classifier with calibrated uncertainty scoring, autoencoder out-of-distribution (OOD) gating, Input × Gradient feature attributions, a hardened FastAPI REST API, an interactive web UI, and an offline-capable clinical interpretation assistant.

## 2. Data & Leak-Free Preprocessing
- **Source:** UCI TCGA-PANCAN-HiSeq (`801` patient samples × `20,531` anonymized `gene_XXXX` RNA-Seq features, $\log_2(\text{RSEM}+1)$ scale, 0 missing values).
- **Class Distribution (3.85:1 imbalance):** `BRCA` (300), `KIRC` (146), `LUAD` (141), `PRAD` (136), `COAD` (78). Because `BRCA` is nearly 4× larger than `COAD`, **Macro-F1** is tracked alongside accuracy.
- **Leak-Free Pipeline:** Stratified 80/20 train/test split (`640` train / `161` test, `seed=42`) occurs **before** any imputation, variance filtering, top-2,000 variance feature selection, `StandardScaler`, or 2D PCA fitting. In cross-validation and hyperparameter tuning, all preprocessing transformers are refit strictly inside each training fold/split.

## 3. Methods

### Baseline Models
Four classic scikit-learn classifiers evaluated under identical leak-free stratified 5-fold CV and on the held-out test split:
- Logistic Regression (`max_iter=2000`)
- Random Forest (`n_estimators=300`)
- SVM (RBF kernel)
- HistGradientBoostingClassifier (`max_iter=100`)

### Main Model: Deep Neural Network + Safety Layers
- **Architecture:** `Input(2000) → Linear(1024)→BN→ReLU→Dropout(0.4) → Linear(512)→BN→ReLU→Dropout(0.4) → Linear(256)→BN→ReLU→Dropout(0.4) → Linear(128)→BN→ReLU→Dropout(0.4) → Linear(5)` (~2.74M parameters).
- **Training:** `AdamW(lr=1e-3, weight_decay=1e-4)`, `CosineAnnealingLR(T_max=100)`, gradient clipping (`max_norm=1.0`), batch size 32, early stopping (`patience=10` on validation loss). Training early-stopped at **epoch 11** (`best_val_loss=0.0167`, `best_val_acc=0.9896`).
- **Post-Hoc Calibration:** Unconstrained $\log(T)$ LBFGS temperature scaling (Guo et al., 2017) fit on the held-out validation split (`15%` of train) with no artificial floor (`T = 1.4451`).
- **OOD Gating:** Symmetric autoencoder (`2000→512→128→512→2000`, trained 25 epochs on standardized `X_train`) using reconstruction MSE threshold `1.0268`.
- **Explainability:** Single-pass Input × Gradient ($x_i \cdot \partial z_{\text{pred}} / \partial x_i$) separating **supporting features (+)** from **opposing features (−)**.

## 4. Results

### 5-Fold Leak-Free Cross-Validation (`N = 801`) & Held-Out Test Split (`N = 161`)

| Model | 5-Fold CV Accuracy | 5-Fold CV Macro-F1 | Held-Out Test Accuracy | Held-Out Test Macro-F1 | Test Errors (`N=161`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **99.88% ± 0.25%** | **0.9989 ± 0.0021** | **99.38%** | **0.9947** | 1 |
| **PyTorch DNN (default config)** | **99.88% ± 0.25%** | **0.9989 ± 0.0021** | 98.76% | 0.9849 | 2 |
| **PyTorch DNN (12-trial tuned refit)** | — | — | **99.38%** | **0.9947** | 1 |
| **HistGradientBoosting** | 99.63% ± 0.50% | 0.9959 ± 0.0059 | 98.76% | 0.9893 | 2 |
| **SVM (RBF)** | 99.63% ± 0.50% | 0.9959 ± 0.0059 | 98.76% | 0.9848 | 2 |
| **Random Forest (300 trees)** | 99.50% ± 0.73% | 0.9958 ± 0.0061 | 98.76% | 0.9893 | 2 |

- **Occam's Razor Finding:** On high-dimensional $p \gg n$ RNA-Seq profiles (2,000 genes, 801 samples) where primary tumor tissues are nearly linearly separable, regularized **Logistic Regression ties the DNN across 5-fold CV (99.88%) and edges out the default-config DNN on the 80/20 split (99.38% vs 98.76%)** at a fraction of the parameter count and training time. The DNN matches Logistic Regression after leak-free hyperparameter tuning (`99.38%`, `dropout=0.3`, `weight_decay=1e-5`) and adds differentiable Input × Gradient attributions and learned latent representations.
- **One-vs-Rest ROC-AUC:** `1.000` (rounded to 3 decimals) across all five cohorts on `X_test`.
- **Calibration Impact (`X_test`, `N = 161`):**
  - Uncalibrated (`T = 1.0`): `NLL = 0.0423`, `ECE = 0.0097`
  - Calibrated (`T = 1.4451`): **`NLL = 0.0357`** (-15.7%), **`ECE = 0.0091`** (-6.1%)
- **Autoencoder OOD Gating (`threshold = 1.0268`):** Held-out test MSE mean `0.3371`, p99 `0.7321`, max `0.8123` → **0 / 161 false positives** on genuine TCGA samples, while cleanly flagging blank all-zero vectors and synthetic uniform noise.

## 5. Sample-Level Error Analysis
Across `161` held-out test samples, the default-config DNN makes **2 misclassifications** (both `LUAD` samples):
1. **`sample_129` (`test[46]`, True: `LUAD`, Predicted: `BRCA`):** Uncalibrated softmax confidence `82.74%` softens under validation-fitted temperature scaling (`T = 1.4451`) to **`69.72%`**—below the `75%` clinical review threshold—automatically triggering a low-confidence warning (OOD score `0.7264`, correctly recognized as in-distribution biological tissue).
2. **`sample_507` (`test[44]`, True: `LUAD`, Predicted: `COAD`):** Uncalibrated confidence `95.83%` softens to **`89.19%`**, remaining above the `75%` threshold. This demonstrates a critical safety boundary: post-hoc temperature scaling reduces overall NLL/ECE and flags borderline cases, but cannot catch every confident misclassification without orthogonal clinical evidence (histopathology / IHC).

## 6. Limitations
- **Small single-cohort dataset:** 801 TCGA samples across 5 cohorts do not guarantee generalization across sequencing platforms, batch effects, or unseen cancer types; external cohort validation (e.g., GEO / ICGC) is required before clinical use.
- **Class imbalance:** `BRCA` (300) vs `COAD` (78) is a 3.85:1 ratio.
- **Anonymized features & attribution semantics:** UCI `gene_XXXX` column names are anonymized identifiers, so biological pathway interpretation requires external probe-to-HGNC mapping. Negative Input × Gradient attributions represent features *opposing* the predicted class logit—not necessarily down-regulated tumor suppressors.
- **Unsupervised variance filtering:** Top-2,000 variance selection may omit lower-variance regulatory genes that are biologically informative.
- **Confident residual errors:** As shown by `sample_507` (`89.19%` calibrated confidence), high probability does not guarantee correctness; clinical confirmation (IHC/biopsy) remains mandatory.

## 7. Reproducibility & Security
- Global seeding (`seed=42`) across Python, NumPy, and PyTorch, with leak-free preprocessing inside splits/folds.
- Repo-relative `models/artifacts/training_manifest.json` recording run ID, SHA-256 feature hash, calibration metrics, and environment snapshot.
- Security-hardened FastAPI service (`weights_only=True` checkpoint loading, Tar Slip archive validation, SSRF & credential-isolation guards on external AI providers, DOM XSS-safe frontend with `sessionStorage` key scoping, and 92 passing `pytest` tests).

## 8. Conclusion
DetectAI delivers a rigorous, leak-free, calibrated, and honestly evaluated cancer-classification prototype. While Logistic Regression and the tuned DNN both achieve ~99.4%–99.9% accuracy on TCGA-PANCAN, combining calibrated probabilities, autoencoder OOD detection, transparent Input × Gradient attributions, and an offline-capable clinical assistant turns a high-accuracy benchmark into an auditable decision-support prototype. Future work should prioritize external multi-cohort validation, HGNC gene-symbol annotation, and biologically informed feature selection.
