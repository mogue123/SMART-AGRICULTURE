"""
Inférence PyTorch pour modèles ResNet50 entraînés avec train_plant_lightning.py.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet50


def build_resnet50_classifier(num_classes: int) -> nn.Module:
    m = resnet50(weights=None)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


def load_plant_torch_model(path: Path | str) -> Tuple[nn.Module, List[str]]:
    path = Path(path)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    num_classes = int(ckpt["num_classes"])
    class_names: List[str] = list(ckpt.get("class_names", []))
    model = build_resnet50_classifier(num_classes)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, class_names


def imagenet_transform(size: Tuple[int, int] = (224, 224)) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


def predict_plant_torch(model: nn.Module, img: Image.Image, img_size=(224, 224)) -> np.ndarray:
    t = imagenet_transform(img_size)
    x = t(img.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
        prob = torch.softmax(logits, dim=1)
    return prob.numpy().astype(np.float32).flatten()
