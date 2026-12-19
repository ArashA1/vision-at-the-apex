"""Train the road segmentation and monocular depth model."""

import argparse

import torch
from torch import nn

from .datasets.road_dataset import load_data
from .metrics import DetectionMetric
from .models import Detector, save_model


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.inference_mode()
def evaluate(model: Detector, loader, device: torch.device) -> dict[str, float]:
    metric = DetectionMetric()
    model.eval()
    for batch in loader:
        image = batch["image"].to(device)
        track = batch["track"].to(device)
        depth = batch["depth"].to(device)
        prediction, prediction_depth = model.predict(image)
        metric.add(prediction, track, prediction_depth, depth)
    return metric.compute()


def train(args: argparse.Namespace):
    device = get_device()
    print(f"Training on {device}")
    train_loader = load_data(
        args.train_data,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=True,
    )
    val_loader = load_data(
        args.val_data,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
    )

    model = Detector().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    # The lane boundary pixels are rare, so give them a larger contribution to CE loss.
    segmentation_loss = nn.CrossEntropyLoss(weight=torch.tensor([0.1, 3.0, 3.0], device=device))
    depth_loss = nn.L1Loss()
    best_score = float("-inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            image = batch["image"].to(device)
            track = batch["track"].to(device)
            depth = batch["depth"].to(device)
            optimizer.zero_grad()
            logits, predicted_depth = model(image)
            loss = segmentation_loss(logits, track) + args.depth_weight * depth_loss(predicted_depth, depth)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        metrics = evaluate(model, val_loader, device)
        scheduler.step()
        average_loss = running_loss / len(train_loader)
        print(
            f"epoch {epoch:02d}/{args.epochs}  loss={average_loss:.4f}  "
            f"iou={metrics['iou']:.4f}  depth_mae={metrics['abs_depth_error']:.4f}"
        )
        # IoU should increase while depth error should decrease.
        score = metrics["iou"] - metrics["abs_depth_error"]
        if score > best_score:
            best_score = score
            output = save_model(model)
            print(f"saved best detector to {output}")

    print(f"best validation score: {best_score:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-data", default="drive_data/train")
    parser.add_argument("--val-data", default="drive_data/val")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--depth-weight", type=float, default=8.0)
    parser.add_argument("--num-workers", type=int, default=2)
    train(parser.parse_args())
