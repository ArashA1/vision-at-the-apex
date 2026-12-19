"""Train the convolutional image classifier."""

import argparse
from pathlib import Path  # noqa: F401

import torch
from torch import nn

from .datasets.classification_dataset import load_data
from .metrics import AccuracyMetric
from .models import Classifier, save_model


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.inference_mode()
def evaluate(model: Classifier, loader, device: torch.device) -> float:
    metric = AccuracyMetric()
    model.eval()
    for image, label in loader:
        image = image.to(device)
        label = label.to(device)
        metric.add(model.predict(image), label)
    return metric.compute()["accuracy"]


def train(args: argparse.Namespace):
    device = get_device()
    print(f"Training on {device}")
    train_loader = load_data(
        args.train_data,
        transform_pipeline="aug",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=True,
    )
    val_loader = load_data(
        args.val_data,
        transform_pipeline="default",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
    )

    model = Classifier().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    best_accuracy = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for image, label in train_loader:
            image = image.to(device)
            label = label.to(device)
            optimizer.zero_grad()
            logits = model(image)
            loss = loss_fn(logits, label)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        accuracy = evaluate(model, val_loader, device)
        scheduler.step()
        average_loss = running_loss / len(train_loader)
        print(f"epoch {epoch:02d}/{args.epochs}  loss={average_loss:.4f}  val_acc={accuracy:.4f}")
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            output = save_model(model)
            print(f"saved best classifier to {output}")

    print(f"best validation accuracy: {best_accuracy:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-data", default="classification_data/train")
    parser.add_argument("--val-data", default="classification_data/val")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=2)
    train(parser.parse_args())
