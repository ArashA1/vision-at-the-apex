import torch

from vision_at_the_apex.planning.metrics import PlannerMetric
from vision_at_the_apex.planning.models import (
    CNNPlanner,
    MLPPlanner,
    TransformerPlanner,
    calculate_model_size_mb,
)


def test_mlp_and_transformer_planners_forward_and_backward() -> None:
    track_left = torch.randn(4, 10, 2)
    track_right = torch.randn(4, 10, 2)

    for model in (MLPPlanner(), TransformerPlanner()):
        out = model(track_left=track_left, track_right=track_right)
        assert out.shape == (4, 3, 2)
        assert torch.isfinite(out).all()
        assert calculate_model_size_mb(model) < 20.0
        out.pow(2).mean().backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_cnn_planner_forward_and_backward() -> None:
    images = torch.rand(2, 3, 96, 128)
    model = CNNPlanner()
    out = model(image=images)
    assert out.shape == (2, 3, 2)
    assert torch.isfinite(out).all()
    assert calculate_model_size_mb(model) < 20.0
    out.pow(2).mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_planner_metric_masks_invalid_waypoints() -> None:
    metric = PlannerMetric()
    preds = torch.tensor([[[1.0, 2.0], [100.0, 100.0]]])
    labels = torch.tensor([[[0.0, 0.0], [0.0, 0.0]]])
    mask = torch.tensor([[True, False]])

    metric.add(preds, labels, mask)
    result = metric.compute()
    assert abs(result["longitudinal_error"] - 1.0) < 1e-6
    assert abs(result["lateral_error"] - 2.0) < 1e-6
    assert abs(result["l1_error"] - 3.0) < 1e-6
    assert result["num_samples"] == 1
