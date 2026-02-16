from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import torch
from PIL import Image
from torchvision import models, transforms


class DogCatPredictor:
    def __init__(self, model_path: Path, device: torch.device | None = None) -> None:
        self.model_path = model_path
        self.device = device or (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
        self.model: torch.nn.Module | None = None
        self.class_names: List[str] = []
        self.transform: transforms.Compose | None = None
        self._load()

    def _load(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model file not found at {self.model_path}. Train first."
            )

        checkpoint = torch.load(self.model_path, map_location=self.device)
        class_to_idx = checkpoint.get("class_to_idx")
        if not class_to_idx:
            raise ValueError("Checkpoint is missing class_to_idx.")

        self.class_names = [None] * len(class_to_idx)
        for name, idx in class_to_idx.items():
            self.class_names[idx] = name

        image_size = int(checkpoint.get("image_size", 224))
        mean = checkpoint.get("mean", [0.485, 0.456, 0.406])
        std = checkpoint.get("std", [0.229, 0.224, 0.225])
        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )

        model = models.resnet18(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, len(self.class_names))
        model.load_state_dict(checkpoint["state_dict"])
        model.to(self.device)
        model.eval()
        self.model = model

    def predict(self, image: Image.Image) -> Dict[str, Any]:
        if self.model is None or self.transform is None:
            raise RuntimeError("Model is not loaded.")

        image = image.convert("RGB")
        tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()

        best_idx = int(torch.tensor(probs).argmax().item())
        best_label = self.class_names[best_idx]
        best_conf = probs[best_idx]

        scores = {self.class_names[i]: probs[i] for i in range(len(self.class_names))}
        return {
            "label": best_label,
            "confidence": best_conf,
            "scores": scores,
        }
