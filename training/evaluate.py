from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate cat vs dog classifier.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/split_v2"))
    parser.add_argument("--model-path", type=Path, default=Path("models/best_model.pth"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--metrics-out", type=Path, default=Path("outputs/metrics.json"))
    parser.add_argument(
        "--confusion-out", type=Path, default=Path("outputs/confusion_matrix.png")
    )
    return parser.parse_args()


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model(model_path: Path, device: torch.device) -> tuple[torch.nn.Module, dict]:
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    checkpoint = torch.load(model_path, map_location=device)
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint


def create_loader(
    data_dir: Path, checkpoint: dict, batch_size: int, num_workers: int
) -> tuple[DataLoader, List[str]]:
    test_dir = data_dir / "test"
    if not test_dir.exists():
        raise FileNotFoundError(f"Missing test directory: {test_dir}")

    image_size = int(checkpoint.get("image_size", 224))
    mean = checkpoint.get("mean", [0.485, 0.456, 0.406])
    std = checkpoint.get("std", [0.229, 0.224, 0.225])

    tfms = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    dataset = datasets.ImageFolder(test_dir, transform=tfms)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    labels_by_idx = [None] * len(dataset.class_to_idx)
    for label, idx in dataset.class_to_idx.items():
        labels_by_idx[idx] = label
    return loader, labels_by_idx


def save_confusion_matrix(cm: np.ndarray, labels: List[str], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    device = get_device()
    print(f"Using device: {device}")

    model, checkpoint = load_model(args.model_path, device)
    loader, labels_by_idx = create_loader(
        args.data_dir, checkpoint, args.batch_size, args.num_workers
    )

    all_true: list[int] = []
    all_pred: list[int] = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            logits = model(images)
            preds = logits.argmax(dim=1).cpu().numpy().tolist()
            all_pred.extend(preds)
            all_true.extend(labels.numpy().tolist())

    acc = accuracy_score(all_true, all_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_true, all_pred, average="binary", pos_label=labels_by_idx.index("dog")
    )
    cm = confusion_matrix(all_true, all_pred)

    metrics = {
        "accuracy": acc,
        "precision_dog": precision,
        "recall_dog": recall,
        "f1_dog": f1,
        "num_samples": len(all_true),
        "labels": labels_by_idx,
    }

    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_confusion_matrix(cm, labels_by_idx, args.confusion_out)

    print(json.dumps(metrics, indent=2))
    print(f"Saved metrics to {args.metrics_out}")
    print(f"Saved confusion matrix to {args.confusion_out}")


if __name__ == "__main__":
    main()
