import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import torch
from sklearn.metrics import classification_report

from src.models.deep_net import CancerClassifierDNN
from src.training.evaluate import compute_calibration_metrics, full_evaluation
from src.utils.config import (
    DEFAULT_TEMPERATURE,
    ENCODER_PATH,
    FEATURES_PATH,
    MODEL_PATH,
    PROCESSED_DIR,
    TEMPERATURE_PATH,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved DNN classifier.")
    parser.add_argument("--plots", action="store_true", help="Write confusion matrix, ROC, and PCA plots.")
    parser.add_argument("--show", action="store_true", help="Display plots interactively.")
    args = parser.parse_args()

    X_test = np.load(PROCESSED_DIR / "X_test.npy")
    y_test = np.load(PROCESSED_DIR / "y_test.npy")
    encoder = joblib.load(ENCODER_PATH)

    with FEATURES_PATH.open(encoding="utf-8") as handle:
        feature_names = json.load(handle)

    temperature = float(DEFAULT_TEMPERATURE)
    if TEMPERATURE_PATH.exists():
        with TEMPERATURE_PATH.open(encoding="utf-8") as handle:
            temperature = float(json.load(handle).get("temperature", temperature))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CancerClassifierDNN(
        input_dim=len(feature_names),
        num_classes=len(encoder.classes_),
        temperature=temperature,
    )
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.set_temperature(temperature)
    model.to(device)
    model.eval()

    if args.plots or args.show:
        _, proba, _ = full_evaluation(
            model,
            X_test,
            y_test,
            list(encoder.classes_),
            device,
            output_dir=PROCESSED_DIR / "reports" if args.plots else None,
            show=args.show,
        )
    else:
        with torch.no_grad():
            proba = model.predict_proba(torch.tensor(X_test, dtype=torch.float32).to(device)).cpu().numpy()
        y_pred = proba.argmax(axis=1)
        print(classification_report(y_test, y_pred, target_names=list(encoder.classes_)))

    metrics = compute_calibration_metrics(y_test, proba)
    print(
        f"Calibrated Metrics (T={temperature}) | Accuracy: {metrics['accuracy']:.4f} "
        f"| F1-Macro: {metrics['f1_macro']:.4f} | NLL: {metrics['nll']:.4f} | ECE: {metrics['ece']:.4f}"
    )


if __name__ == "__main__":
    main()
