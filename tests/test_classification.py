import pytest
import torch

from vision_at_the_apex.classification.models import (
    ClassificationLoss,
    calculate_model_size_mb,
    model_factory,
)


@pytest.mark.parametrize("name", ["linear", "mlp", "mlp_deep", "mlp_deep_residual"])
def test_classification_models_train_step(name: str) -> None:
    model = model_factory[name](h=64, w=64, num_classes=6)
    loss_fn = ClassificationLoss()
    images = torch.randn(4, 3, 64, 64)
    targets = torch.randint(0, 6, (4,))

    logits = model(images)
    assert logits.shape == (4, 6)
    loss = loss_fn(logits, targets)
    assert torch.isfinite(loss)
    assert calculate_model_size_mb(model) < 20.0
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
