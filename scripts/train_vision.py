from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models, transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import get_config_value, resolve_path
from src.utils.device import default_batch_size, select_torch_device
from src.utils.logging import get_logger


logger = get_logger(__name__)


def build_model(num_classes: int) -> nn.Module:
    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train lightweight bird image classifier")
    parser.add_argument("--data-dir", default=get_config_value("paths.bird_train_dir"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    data_dir = resolve_path(args.data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Training data not found: {data_dir}. Run scripts/prepare_data.py first.")

    device = select_torch_device()
    batch_size = args.batch_size or default_batch_size(device)
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    dataset = datasets.ImageFolder(str(data_dir), transform=transform)
    if len(dataset.classes) < 2:
        raise ValueError("Need at least two class folders to train the classifier")

    val_size = max(1, int(len(dataset) * 0.2))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_model(len(dataset.classes)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item())

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                preds = model(images).argmax(dim=1)
                correct += int((preds == labels).sum().item())
                total += int(labels.numel())
        logger.info(
            "epoch=%s train_loss=%.4f val_acc=%.3f",
            epoch + 1,
            train_loss / max(len(train_loader), 1),
            correct / max(total, 1),
        )

    output = resolve_path(get_config_value("paths.vision_classifier"))
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_state": model.state_dict(), "classes": dataset.classes, "architecture": "mobilenet_v3_small"},
        output,
    )
    logger.info("Saved classifier to %s", output)


if __name__ == "__main__":
    main()
