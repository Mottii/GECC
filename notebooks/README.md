# Notebooks

Pre-executed research and reproducibility notebooks (with embedded metrics and matplotlib outputs):

1. `01_eda.ipynb` — raw TCGA-PANCAN cohort distribution, expression dynamic range, 2D PCA separability, and top-variance genes.
2. `02_preprocessing.ipynb` — empirical proof of pre-split feature-selection data leakage (32 leaked-in / displaced genes out of 2,000) and leak-free preprocessing pipeline.
3. `03_model_experiments.ipynb` — Occam's Razor benchmark (Classic ML baselines vs PyTorch DNN), validation $\log(T)$ temperature scaling (`T = 1.4451`), borderline `sample_129` inspection, single-pass Input × Gradient attributions, and autoencoder OOD gating.

## Regenerating & Executing Locally

```bash
python scripts/generate_notebooks.py
MPLCONFIGDIR=/tmp/matplotlib jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=180 notebooks/01_eda.ipynb notebooks/02_preprocessing.ipynb notebooks/03_model_experiments.ipynb
```

All three notebooks are self-contained and compatible with Google Colab once the repository and dataset (`python -m src.data.download`) are present. The production training and API codebase lives in `src/`, `scripts/`, and `app/`.
