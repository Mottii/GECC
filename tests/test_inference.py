import json

import joblib
import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder, StandardScaler

from app.inference import CancerInferenceEngine
from src.models.deep_net import CancerClassifierDNN


def _create_temp_artifacts(tmp_path):
    features = ["gene_a", "gene_b", "gene_c", "gene_d"]
    classes = np.array(["BRCA", "KIRC", "LUAD"])

    scaler = StandardScaler().fit(np.array([[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5]], dtype=np.float32))
    encoder = LabelEncoder().fit(classes)
    model = CancerClassifierDNN(input_dim=len(features), hidden_layers=[6], num_classes=len(classes), dropout_rate=0.0)

    model_path = tmp_path / "model.pth"
    scaler_path = tmp_path / "scaler.pkl"
    encoder_path = tmp_path / "encoder.pkl"
    features_path = tmp_path / "features.json"
    torch.save(model.state_dict(), model_path)
    joblib.dump(scaler, scaler_path)
    joblib.dump(encoder, encoder_path)
    features_path.write_text(json.dumps(features), encoding="utf-8")

    return {
        "features": features,
        "classes": classes,
        "model_path": model_path,
        "scaler_path": scaler_path,
        "encoder_path": encoder_path,
        "features_path": features_path,
    }


def test_inference_engine_predicts_from_temp_artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr("app.inference.HIDDEN_LAYERS", [6])
    monkeypatch.setattr("app.inference.DROPOUT_RATE", 0.0)

    artifacts = _create_temp_artifacts(tmp_path)
    engine = CancerInferenceEngine(
        model_path=artifacts["model_path"],
        scaler_path=artifacts["scaler_path"],
        encoder_path=artifacts["encoder_path"],
        features_path=artifacts["features_path"],
        manifest_path=tmp_path / "manifest.json",
        pca_reducer_path=tmp_path / "pca_reducer.pkl",
        pca_reference_path=tmp_path / "pca_reference.json",
        device=torch.device("cpu"),
    )

    result = engine.predict([0.5, 1.5, 2.5, 3.5])

    assert engine.model_loaded is True
    assert result["predicted_class"] in artifacts["classes"]
    assert set(result["class_probabilities"]) == set(artifacts["classes"])
    assert len(result["top_features"]) == 4
    assert "low_confidence" in result
    assert "warning" in result
    assert result["model_version"].startswith("file-")


def test_inference_engine_loads_temperature_json_by_default(tmp_path, monkeypatch):
    monkeypatch.setattr("app.inference.HIDDEN_LAYERS", [6])
    monkeypatch.setattr("app.inference.DROPOUT_RATE", 0.0)

    artifacts = _create_temp_artifacts(tmp_path)
    temperature_path = tmp_path / "temperature.json"
    temperature_path.write_text(json.dumps({"temperature": 2.25}), encoding="utf-8")

    engine = CancerInferenceEngine(
        model_path=artifacts["model_path"],
        scaler_path=artifacts["scaler_path"],
        encoder_path=artifacts["encoder_path"],
        features_path=artifacts["features_path"],
        manifest_path=tmp_path / "manifest.json",
        pca_reducer_path=tmp_path / "pca_reducer.pkl",
        pca_reference_path=tmp_path / "pca_reference.json",
        autoencoder_path=tmp_path / "autoencoder.pth",
        temperature_path=temperature_path,
        device=torch.device("cpu"),
    )

    assert engine.model_loaded is True
    assert engine.temperature == 2.25
    assert engine.model.temperature == 2.25

    temperature_path.write_text(json.dumps({"temperature": 1.75}), encoding="utf-8")
    engine.reload()
    assert engine.temperature == 1.75
    assert engine.model.temperature == 1.75


def test_inference_engine_honors_explicit_temperature_override(tmp_path, monkeypatch):
    monkeypatch.setattr("app.inference.HIDDEN_LAYERS", [6])
    monkeypatch.setattr("app.inference.DROPOUT_RATE", 0.0)

    artifacts = _create_temp_artifacts(tmp_path)
    temperature_path = tmp_path / "temperature.json"
    temperature_path.write_text(json.dumps({"temperature": 2.25}), encoding="utf-8")

    engine = CancerInferenceEngine(
        model_path=artifacts["model_path"],
        scaler_path=artifacts["scaler_path"],
        encoder_path=artifacts["encoder_path"],
        features_path=artifacts["features_path"],
        manifest_path=tmp_path / "manifest.json",
        pca_reducer_path=tmp_path / "pca_reducer.pkl",
        pca_reference_path=tmp_path / "pca_reference.json",
        autoencoder_path=tmp_path / "autoencoder.pth",
        temperature_path=temperature_path,
        temperature=1.0,
        device=torch.device("cpu"),
    )

    assert engine.model_loaded is True
    assert engine.temperature == 1.0
    assert engine.model.temperature == 1.0
