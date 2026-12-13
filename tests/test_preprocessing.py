import io
import json
import tarfile

import joblib
import numpy as np
import pandas as pd
import pytest

from src.data.download import extract_archive
from src.data.preprocess import preprocess


def test_preprocess_saves_arrays_and_artifacts(tmp_path):
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    artifacts_dir = tmp_path / "artifacts"
    raw_dir.mkdir()

    rows = []
    labels = []
    classes = ["BRCA", "KIRC", "LUAD"]
    for idx in range(18):
        cls_index = idx % len(classes)
        rows.append(
            {
                "sample_id": f"S{idx:03d}",
                "gene_a": idx + cls_index,
                "gene_b": idx * 2,
                "gene_c": 1,
                "gene_d": cls_index * 4 + idx / 10,
                "gene_e": idx % 5,
            }
        )
        labels.append({"sample_id": f"S{idx:03d}", "Class": classes[cls_index]})

    pd.DataFrame(rows).to_csv(raw_dir / "data.csv", index=False)
    pd.DataFrame(labels).to_csv(raw_dir / "labels.csv", index=False)

    X_train, X_test, y_train, y_test, scaler, encoder, feature_names = preprocess(
        save=True,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        artifacts_dir=artifacts_dir,
        top_k_features=3,
        test_size=0.33,
    )

    assert X_train.shape[1] == 3
    assert X_test.shape[1] == 3
    assert len(y_train) + len(y_test) == 18
    assert scaler is not None
    assert set(encoder.classes_) == set(classes)
    assert len(feature_names) == 3
    assert (processed_dir / "X_train.npy").exists()
    assert (processed_dir / "X_test.npy").exists()
    assert (artifacts_dir / "scaler.pkl").exists()
    assert (artifacts_dir / "label_encoder.pkl").exists()
    assert np.load(processed_dir / "y_test.npy").shape == y_test.shape
    assert joblib.load(artifacts_dir / "label_encoder.pkl").classes_.tolist() == sorted(classes)
    assert json.loads((artifacts_dir / "feature_names.json").read_text()) == feature_names


def test_extract_archive_rejects_path_traversal(tmp_path):
    extract_dir = tmp_path / "extract"
    extract_dir.mkdir()
    archive_path = tmp_path / "malicious.tar.gz"

    with tarfile.open(archive_path, "w:gz") as tf:
        payload = b"evil"
        info = tarfile.TarInfo("../escape.txt")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))

    with pytest.raises(ValueError):
        extract_archive(archive_path, output_dir=extract_dir)

    assert not (tmp_path / "escape.txt").exists()

    sym_archive = tmp_path / "malicious_sym.tar.gz"
    with tarfile.open(sym_archive, "w:gz") as tf:
        info = tarfile.TarInfo("link.txt")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)

    with pytest.raises(ValueError):
        extract_archive(sym_archive, output_dir=extract_dir)


def test_preprocess_imputes_nans_strictly_from_train_split(tmp_path, monkeypatch):
    from sklearn.model_selection import train_test_split

    monkeypatch.setattr("src.data.preprocess.NORMALIZE", False)

    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    artifacts_dir = tmp_path / "artifacts"
    raw_dir.mkdir()

    classes = ["BRCA", "KIRC"]
    y_labels = [classes[i % 2] for i in range(20)]
    y_encoded = [0 if c == "BRCA" else 1 for c in y_labels]
    idx_train, idx_test = train_test_split(
        list(range(20)), test_size=0.2, random_state=42, stratify=y_encoded
    )

    gene_a = [0.0] * 20
    for pos, i in enumerate(idx_train):
        gene_a[i] = 1.0 if pos < 8 else 2.0  # train-only median == 1.5
    gene_a[idx_test[0]] = np.nan
    for i in idx_test[1:]:
        gene_a[i] = 100.0  # shifts full-dataset median to 2.0

    rows = [
        {
            "sample_id": f"S{i:03d}",
            "gene_a": gene_a[i],
            "gene_b": float(i * 3),
            "gene_c": float((i % 2) * 10 + i),
        }
        for i in range(20)
    ]
    labels = [{"sample_id": f"S{i:03d}", "Class": y_labels[i]} for i in range(20)]

    pd.DataFrame(rows).to_csv(raw_dir / "data.csv", index=False)
    pd.DataFrame(labels).to_csv(raw_dir / "labels.csv", index=False)

    _, X_test, _, _, _, _, feature_names = preprocess(
        save=False,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        artifacts_dir=artifacts_dir,
        top_k_features=3,
        test_size=0.2,
        random_state=42,
    )
    col_a = feature_names.index("gene_a")
    imputed_val = float(X_test[0, col_a])
    assert imputed_val == pytest.approx(1.5, abs=1e-5), (
        f"Expected train-only median 1.5, got {imputed_val} (full-dataset median leakage gives 2.0)."
    )
