"""Train a waypoint planner.

Examples:
    python3 -m vision_at_the_apex.planning.train --model_name mlp_planner --num_epochs 50
    python3 -m vision_at_the_apex.planning.train --model_name cnn_planner --num_epochs 40
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from .datasets.road_dataset import load_data
from .metrics import PlannerMetric
from .models import MODEL_FACTORY, load_model, save_model


def get_device(device: str | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    return torch.device("cpu")


def masked_waypoint_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Smooth L1 loss averaged only over valid waypoint coordinates."""
    # Smooth L1 is quadratic near zero and less sensitive to large errors than MSE.
    coordinate_loss = F.smooth_l1_loss(
        prediction,
        target,
        reduction="none",
        beta=0.1,
    )
    coordinate_mask = mask[..., None].expand_as(coordinate_loss)
    return (coordinate_loss * coordinate_mask).sum() / coordinate_mask.sum().clamp_min(1)


def move_batch(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def predict(model: torch.nn.Module, model_name: str, batch: dict) -> torch.Tensor:
    if model_name == "cnn_planner":
        return model(image=batch["image"])
    return model(
        track_left=batch["track_left"],
        track_right=batch["track_right"],
    )


@torch.inference_mode()
def validate(
    model: torch.nn.Module,
    model_name: str,
    loader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    metric = PlannerMetric()
    losses = []

    for batch in loader:
        batch = move_batch(batch, device)
        prediction = predict(model, model_name, batch)
        loss = masked_waypoint_loss(
            prediction,
            batch["waypoints"],
            batch["waypoints_mask"],
        )
        losses.append(loss.item())
        metric.add(prediction, batch["waypoints"], batch["waypoints_mask"])

    result = metric.compute()
    result["loss"] = float(np.mean(losses))
    return result


def train(
    model_name: str = "mlp_planner",
    data_dir: str = "drive_data",
    transform_pipeline: str | None = None,
    num_workers: int = 2,
    lr: float = 1e-3,
    batch_size: int = 128,
    num_epoch: int = 50,
    weight_decay: float = 1e-4,
    patience: int = 12,
    seed: int = 2024,
    device: str | None = None,
    log_dir: str = "logs",
    resume: bool = False,
) -> dict[str, float]:
    """Train one planner, save its best validation checkpoint, and return metrics."""
    if model_name not in MODEL_FACTORY:
        raise ValueError(f"Unknown model_name {model_name!r}; choose from {sorted(MODEL_FACTORY)}")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    training_device = get_device(device)
    if transform_pipeline is None:
        train_transform = "aug" if model_name == "cnn_planner" else "state_only"
    else:
        train_transform = transform_pipeline
    val_transform = "default" if model_name == "cnn_planner" else "state_only"

    data_root = Path(data_dir)
    train_loader = load_data(
        data_root / "train",
        transform_pipeline=train_transform,
        num_workers=num_workers,
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = load_data(
        data_root / "val",
        transform_pipeline=val_transform,
        num_workers=num_workers,
        batch_size=batch_size,
        shuffle=False,
    )

    model = load_model(model_name, with_weights=resume).to(training_device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, num_epoch),
        eta_min=lr * 0.02,
    )
    writer = SummaryWriter(Path(log_dir) / model_name)

    best_metrics = validate(model, model_name, val_loader, training_device)
    best_error = best_metrics["l1_error"] if resume else float("inf")
    stale_epochs = 0

    print(
        f"Training {model_name} on {training_device} for up to {num_epoch} epochs "
        f"with {train_transform!r} inputs"
        + (f" (resuming from validation error {best_error:.4f})" if resume else "")
    )

    try:
        for epoch in range(1, num_epoch + 1):
            model.train()
            train_loss = 0.0

            for batch in train_loader:
                batch = move_batch(batch, training_device)
                optimizer.zero_grad(set_to_none=True)
                prediction = predict(model, model_name, batch)
                loss = masked_waypoint_loss(
                    prediction,
                    batch["waypoints"],
                    batch["waypoints_mask"],
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
                train_loss += loss.item()

            scheduler.step()
            train_loss /= max(1, len(train_loader))
            val_metrics = validate(model, model_name, val_loader, training_device)
            val_error = val_metrics["l1_error"]

            writer.add_scalar("loss/train", train_loss, epoch)
            writer.add_scalar("loss/val", val_metrics["loss"], epoch)
            writer.add_scalar(
                "error/longitudinal", val_metrics["longitudinal_error"], epoch
            )
            writer.add_scalar("error/lateral", val_metrics["lateral_error"], epoch)
            writer.add_scalar("learning_rate", optimizer.param_groups[0]["lr"], epoch)

            print(
                f"epoch {epoch:03d} | train {train_loss:.4f} | "
                f"val lon {val_metrics['longitudinal_error']:.4f} | "
                f"val lat {val_metrics['lateral_error']:.4f}"
            )

            if val_error < best_error:
                best_error = val_error
                best_metrics = val_metrics
                stale_epochs = 0
                save_model(model)
            else:
                stale_epochs += 1

            if patience > 0 and stale_epochs >= patience:
                print(f"Early stopping after {epoch} epochs")
                break
    finally:
        writer.close()

    print(
        f"Best {model_name}: longitudinal={best_metrics['longitudinal_error']:.4f}, "
        f"lateral={best_metrics['lateral_error']:.4f}"
    )
    return best_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name", choices=sorted(MODEL_FACTORY), required=True)
    parser.add_argument("--data_dir", default="drive_data")
    parser.add_argument("--transform_pipeline", default=None)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_epochs", "--num_epoch", dest="num_epoch", type=int, default=50)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--device", default=None)
    parser.add_argument("--log_dir", default="logs")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    train(**vars(args))


if __name__ == "__main__":
    main()
