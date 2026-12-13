# Action Plan — DetectAI: Gene Expression Cancer Classifier

**Project Title:** DetectAI — Gene Expression Cancer Classification
**Track:** Deep Learning (Track 2) / Classic ML (Track 1)
**Author:** Almaz

## Problem Statement
Classify cancer type from RNA-Seq gene expression profiles to assist biomedical researchers in rapidly identifying tumor origins from transcriptomic data.

## Target User
Bioinformaticians and clinical researchers who need an interactive tool to classify cancer samples, inspect feature attributions and calibration uncertainty, and explore gene expression patterns.

## Data
- **Source:** UCI TCGA-PANCAN-HiSeq dataset (801 samples, 20,531 anonymized gene features)
- **Classes:** 5 cancer types — BRCA (300), KIRC (146), LUAD (141), PRAD (136), COAD (78)
- **Split:** 80/20 stratified train/test (640 train, 161 test), split strictly before imputation, variance feature selection, and scaling

## Model Input
Vector of 2,000 standardized gene expression values (top-K variance features selected strictly on the training split), or a full 20,531-feature vector / feature dictionary mapped to the selected 2,000 features.

## Model Output
Predicted cancer class with post-hoc temperature-calibrated confidence score, per-class probabilities, Input × Gradient supporting/opposing feature attributions, autoencoder OOD anomaly score, and 2D PCA coordinates.

## Baseline
- Logistic Regression (`max_iter=2000`)
- Random Forest (`n_estimators=300`)
- SVM (RBF kernel)
- HistGradientBoostingClassifier (`max_iter=100`)

## Main Solution
Deep Neural Network (4 hidden layers: 1024→512→256→128) with BatchNorm, Dropout(0.4), AdamW optimizer, CosineAnnealingLR scheduler, early stopping (`patience=10`), post-hoc temperature scaling, and autoencoder OOD gating.

## Evaluation Metrics
- Primary: Accuracy, F1-macro (stratified 5-fold CV + held-out test set)
- Secondary: Per-class precision/recall/F1, confusion matrix, one-vs-rest ROC-AUC curves
- Calibration & safety: Negative Log-Likelihood (NLL), Expected Calibration Error (ECE), autoencoder OOD false-positive and synthetic-noise detection checks

## Success Criteria
- Honest stratified 5-fold CV and held-out test comparison against strong classic ML baselines (including Occam's Razor analysis)
- Working FastAPI REST API with interactive frontend and pluggable/offline clinical interpretation assistant
- Reproducible, leak-free pipeline with seeded randomness and training manifest
- Sample-level error analysis and documented limitations
