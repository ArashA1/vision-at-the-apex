import torch

from vision_at_the_apex.segmentation.metrics import AccuracyMetric, ConfusionMatrix, DetectionMetric
from vision_at_the_apex.segmentation.models import Classifier, Detector, calculate_model_size_mb


def test_classifier_forward_predict_and_backward() -> None:
    images = torch.rand(3, 3, 64, 64)
    model = Classifier()
    logits = model(images)
    preds = model.predict(images)

    assert logits.shape == (3, 6)
    assert preds.shape == (3,)
    assert calculate_model_size_mb(model) < 20.0
    logits.pow(2).mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_detector_handles_odd_spatial_dimensions() -> None:
    images = torch.rand(2, 3, 95, 127)
    model = Detector(in_channels=3, num_classes=3)
    logits, depth = model(images)
    seg, pred_depth = model.predict(images)

    assert logits.shape == (2, 3, 95, 127)
    assert depth.shape == (2, 95, 127)
    assert seg.shape == (2, 95, 127)
    assert pred_depth.shape == (2, 95, 127)
    assert (depth >= 0.0).all() and (depth <= 1.0).all()
    assert calculate_model_size_mb(model) < 20.0
    (logits.pow(2).mean() + depth.mean()).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_accuracy_confusion_matrix_and_detection_metric() -> None:
    acc = AccuracyMetric()
    acc.add(torch.tensor([0, 1, 2, 1]), torch.tensor([0, 1, 1, 1]))
    assert abs(acc.compute()["accuracy"] - 0.75) < 1e-4

    cm = ConfusionMatrix(num_classes=2)
    cm.add(torch.tensor([0, 0, 1, 1]), torch.tensor([0, 1, 1, 1]))
    res = cm.compute()
    assert abs(res["accuracy"] - 0.75) < 1e-4
    assert 0.5 < res["iou"] < 0.7

    det = DetectionMetric(num_classes=3)
    labels = torch.tensor([[[0, 1], [2, 1]]])
    preds = torch.tensor([[[0, 1], [2, 0]]])
    depth_true = torch.tensor([[[0.2, 0.4], [0.6, 0.8]]])
    depth_pred = torch.tensor([[[0.2, 0.5], [0.8, 0.2]]])
    det.add(preds, labels, depth_pred, depth_true)
    metrics = det.compute()
    assert abs(metrics["tp_depth_error"] - 0.15) < 1e-4
    assert abs(metrics["abs_depth_error"] - 0.225) < 1e-4
