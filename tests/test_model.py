import typing

import torch

from src.models.deep_net import CancerClassifierDNN


def test_dnn_forward_shape_and_probabilities():
    model = CancerClassifierDNN(input_dim=12, hidden_layers=[8, 4], num_classes=5, dropout_rate=0.0)
    model.eval()
    x = torch.randn(3, 12)

    logits = model(x)
    probabilities = model.predict_proba(x)

    assert logits.shape == (3, 5)
    assert probabilities.shape == (3, 5)
    assert torch.allclose(probabilities.sum(dim=1), torch.ones(3), atol=1e-6)


def test_calibrate_temperature_type_hints_resolve():
    hints = typing.get_type_hints(CancerClassifierDNN.calibrate_temperature)
    assert "val_targets" in hints


def test_calibrate_temperature_improves_or_matches_val_nll_without_floor():
    import torch.nn as nn
    from src.utils.config import DEFAULT_TEMPERATURE

    assert DEFAULT_TEMPERATURE == 1.0

    torch.manual_seed(0)
    model = CancerClassifierDNN(input_dim=8, hidden_layers=[8], num_classes=3, dropout_rate=0.0, use_batch_norm=False)
    # Create overconfident weights
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(5.0)
    model.eval()

    x_val = torch.randn(40, 8)
    with torch.no_grad():
        logits = model(x_val)
        y_val = logits.argmax(dim=1)
        # Flip 20% of labels so raw T=1.0 logits are severely overconfident
        y_val[:8] = (y_val[:8] + 1) % 3
        raw_nll = nn.CrossEntropyLoss()(logits, y_val).item()

    fitted_t = model.calibrate_temperature(x_val, y_val, device=torch.device("cpu"))
    with torch.no_grad():
        cal_nll = nn.CrossEntropyLoss()(logits / fitted_t, y_val).item()

    assert 0.1 <= fitted_t <= 10.0
    assert fitted_t > 1.0
    assert cal_nll <= raw_nll + 1e-6
