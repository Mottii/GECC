# DetectAI — Gene Expression Cancer Classifier

Full-stack ML application for classifying five TCGA pan-cancer cohorts (`BRCA`, `COAD`, `KIRC`, `LUAD`, `PRAD`) from RNA-Seq gene expression profiles. Includes a leak-free preprocessing pipeline, PyTorch DNN with post-hoc temperature scaling, autoencoder out-of-distribution (OOD) gating, single-pass Input × Gradient feature attributions, classic ML 5-fold cross-validation benchmarks, a hardened FastAPI inference & pluggable AI clinical assistant backend, vanilla JS/Chart.js frontend, tests, and Docker support.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Optional: for notebook execution and Capstone Office deliverable exports (.docx/.xlsx/.pptx)
pip install -r requirements-dev.txt
export PYTHONPATH=.
```

Copy `.env.example` to `.env` to configure optional CORS origins, `/reload` token protection, or external LLM providers (default is 100% local `OfflineBioAgentProvider` with zero API keys required).

## Data

Download the UCI RNA-Seq archive into `data/raw/`:

```bash
python -m src.data.download
```

Expected raw files:

- `data/raw/TCGA-PANCAN-HiSeq-801x20531/data.csv` (801 samples × 20,531 anonymized `gene_XXXX` features)
- `data/raw/TCGA-PANCAN-HiSeq-801x20531/labels.csv` (`BRCA: 300, KIRC: 146, LUAD: 141, PRAD: 136, COAD: 78`)

## Train, Cross-Validate & Tune

Run full deterministic training (`EPOCHS=100`, `EARLY_STOPPING=10`, post-hoc validation temperature scaling, autoencoder OOD training, and held-out test demo profile extraction):

```bash
python scripts/train.py --plots
```

Training writes:

- `models/saved/deep_net_best.pth` and `models/saved/autoencoder.pth`
- `models/artifacts/scaler.pkl`, `label_encoder.pkl`, `pca_reducer.pkl`
- `models/artifacts/feature_names.json`, `pca_reference_points.json`, `temperature.json`, `ood_threshold.json`, `demo_profiles.json`, `training_manifest.json`
- processed NumPy arrays in `data/processed/` and evaluation plots in `data/processed/reports/`

Evaluate the saved checkpoint with calibrated NLL and ECE metrics:

```bash
python scripts/evaluate.py --plots
```

Run leak-free stratified 5-fold cross-validation across Logistic Regression, Random Forest, SVM (RBF), HistGradientBoosting, and PyTorch DNN:

```bash
python scripts/cross_validate.py --folds 5 --dnn-epochs 25
```

Run leak-free DNN random-search hyperparameter tuning:

```bash
python scripts/tune_dnn.py --trials 12 --epochs 25
```

## Run The API & Frontend

```bash
uvicorn app.main:app --reload
```

Open:

- API docs: `http://127.0.0.1:8000/docs`
- Frontend: `http://127.0.0.1:8000/frontend/index.html`

Key endpoints:
- `GET /health`, `GET /metadata`, `GET /classes`, `GET /features`, `GET /pca_reference`, `GET /demo_profiles` (single source of truth served from `models/artifacts/demo_profiles.json`)
- `POST /predict` — accepts 2,000 selected features, 20,531 raw features, or a feature dictionary; returns calibrated class probabilities, supporting (`+`) and opposing (`-`) Input × Gradient attributions, 2D PCA coordinates, and autoencoder OOD score
- `GET /ai/providers`, `POST /chat/upload`, `POST /chat` — pluggable AI clinical assistant (offline bio-agent, Gemini, OpenAI, Anthropic, or OpenAI-compatible endpoints with SSRF and credential-isolation guards; see [AI_AGENT_PIPELINE.md](AI_AGENT_PIPELINE.md))
- `POST /reload` — reloads artifacts from disk (protected by `RELOAD_API_TOKEN` header `X-Reload-Token`, or loopback-only when unset)

## Predict From CLI

```bash
python scripts/predict.py --csv path/to/sample.csv
```

The CSV should contain one sample row with the selected feature count produced by preprocessing.

## Notebooks

Pre-executed research notebooks with embedded charts and metrics live in [notebooks/](notebooks/) (see [notebooks/README.md](notebooks/README.md)):

```bash
python scripts/generate_notebooks.py
MPLCONFIGDIR=/tmp/matplotlib jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=180 notebooks/*.ipynb
```

## Capstone Deliverables

Generate the formatted Word, Excel, and PowerPoint Capstone submission files (`Action Plan.docx`, `Work Breakdown Structure.xlsx`, `Final Report.docx`, `DetectAI_Presentation.pptx`) into `deliverables/` (requires `requirements-dev.txt`):

```bash
python scripts/export_deliverables.py
```

## Test

```bash
pytest -v
```

## Docker

```bash
docker compose up --build
```

The container runs as a non-root user with a `/health` healthcheck and excludes raw data/dev files via `.dockerignore`. The `data/` and `models/` folders are mounted so downloaded data and trained artifacts persist outside the container.
