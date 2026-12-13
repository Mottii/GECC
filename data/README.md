# Data

Run the downloader from the repository root:

```bash
python -m src.data.download
```

The default source is the UCI Gene Expression Cancer RNA-Seq archive (`TCGA-PANCAN-HiSeq-801x20531.tar.gz`). After extraction, the preprocessing pipeline expects:

- `data/raw/TCGA-PANCAN-HiSeq-801x20531/data.csv` (801 samples × 20,531 features)
- `data/raw/TCGA-PANCAN-HiSeq-801x20531/labels.csv` (`BRCA: 300`, `KIRC: 146`, `LUAD: 141`, `PRAD: 136`, `COAD: 78`)

Processed arrays (`X_train.npy`, `X_test.npy`, `y_train.npy`, `y_test.npy`) and evaluation reports are written to `data/processed/` by `python -m src.data.preprocess` and `python scripts/train.py --plots`.
