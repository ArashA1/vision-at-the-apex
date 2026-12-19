# Vision at the Apex

[![CI](https://github.com/ArashA1/vision-at-the-apex/actions/workflows/ci.yml/badge.svg)](https://github.com/ArashA1/vision-at-the-apex/actions/workflows/ci.yml)

Four PyTorch computer vision and autonomous-planning implementations paired with logged validation runs.

## Source Modules

| Module | Implementation |
|---|---|
| [`src/vision_at_the_apex/planning/`](src/vision_at_the_apex/planning) | `MLPPlanner`, cross-attention `TransformerPlanner` (learned waypoint queries + lane-side/position embeddings), 5-stage `CNNPlanner`, masked Smooth-L1 training loop, and `PlannerMetric` (longitudinal & lateral L1 error). |
| [`src/vision_at_the_apex/segmentation/`](src/vision_at_the_apex/segmentation) | 4-stage CNN `Classifier`, U-Net `Detector` with skip connections and bilinear alignment for joint road segmentation + monocular depth estimation, `ConfusionMatrix` (mIoU), and `DetectionMetric`. |
| [`src/vision_at_the_apex/classification/`](src/vision_at_the_apex/classification) | `LinearClassifier`, `MLPClassifier`, `MLPClassifierDeep`, and `MLPClassifierDeepResidual` with cross-entropy training loop. |
| [`src/vision_at_the_apex/tensor_ops/`](src/vision_at_the_apex/tensor_ops) | TorchScript-compatible vectorized tensor operations, `NearestNeighborClassifier`, and `WeatherForecast`. |
| [`tests/`](tests) | CPU `pytest` suite covering forward/backward passes, odd-dimension U-Net shapes, metric accuracy, and TorchScript compilation. |

Datasets and pre-trained `.th` checkpoints are excluded from Git. The training scripts under `planning/`, `segmentation/`, and `classification/` accept standard dataset directories and an optional `tensorboard` logger.

## Setup and Verification

Requires Python 3.12 and `uv`. Dependencies use the CPU-only PyTorch wheel index for fast local and CI verification.

```sh
uv sync --locked
uv run --locked ruff check .
uv run --locked pytest -v
```

## Recorded Validation Results

The plots and CSV logs below come from saved validation runs (50-epoch classification runs and waypoint planner runs).

### Frame Classification

![Validation accuracy for four classifiers over 50 epochs](charts/classifier.png)

| Model | Validation accuracy at epoch 50 |
|---|---:|
| Linear | 74.1% |
| Shallow MLP | 81.1% |
| Deep MLP | 80.5% |
| Residual MLP | 76.9% |

Logged values: [`data/classifier.csv`](data/classifier.csv).

### Waypoint Prediction

![Lateral validation error for CNN, MLP, and Transformer waypoint planners](charts/planner.png)

The MLP and Transformer consumed lane-boundary coordinates; the CNN consumed RGB camera frames. Each curve reflects the longest recorded run for that architecture. Logged longitudinal and lateral errors: [`data/planner.csv`](data/planner.csv).
