"""
Entraînement classification maladies des plantes avec PyTorch Lightning.

Plus rapide que Keras pur sur GPU grâce à :
  - mixed precision (fp16) si CUDA
  - DataLoader (num_workers, pin_memory, prefetch)
  - optimisations PyTorch 2.x

Usage (depuis le dossier du projet) :
  pip install lightning torch torchvision
  "%USERPROFILE%\\sa_venv\\Scripts\\python.exe" train_plant_lightning.py

Variables d'environnement :
  SMARTAGRI_FULL=1     → plus d’images / époques (long sur CPU)
  PLANT_MAX_SAMPLES    → plafond d’images (défaut 20000 si FULL, 800 sinon)
  PLANT_EPOCHS         → époques max (défaut 25 si FULL, 5 sinon)

Sortie :
  plant_disease_resnet50_lightning.pt  (state_dict + class_names pour le front)
  lightning_plant/checkpoints/*.ckpt

Arrêt : **Ctrl+C** interrompt l’entraînement et enregistre quand même le `.pt` avec les poids
au moment de l’arrêt (utile pour récupérer le modèle sans attendre la fin des époques).

Cloud Lightning (https://lightning.ai) : lancez ce script dans un Studio GPU
ou uploadez le projet et exécutez la même commande dans un environnement avec GPU.
"""
from __future__ import annotations

import os
import random
import sys
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torchvision.models import ResNet50_Weights, resnet50

try:
    import lightning as L
    from lightning.pytorch import Trainer
    from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
except ImportError as e:
    print("Installez Lightning : pip install lightning torch torchvision", file=sys.stderr)
    raise SystemExit(1) from e

# --- Config
FULL = os.environ.get("SMARTAGRI_FULL", "").lower() in ("1", "true", "yes")
MAX_SAMPLES = int(os.environ.get("PLANT_MAX_SAMPLES", "20000" if FULL else "800"))
MAX_EPOCHS = int(os.environ.get("PLANT_EPOCHS", "25" if FULL else "5"))
BATCH_SIZE = int(os.environ.get("PLANT_BATCH_SIZE", "64" if torch.cuda.is_available() else "32"))
SEED = 42
LR = 1e-3

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

L.seed_everything(SEED, workers=True)


def resolve_train_dir() -> Path:
    base_dir = Path(r"C:\kagglehub_cache\New Plant Diseases Dataset(Augmented)")
    train_dir = (
        base_dir
        / "New Plant Diseases Dataset(Augmented)"
        / "New Plant Diseases Dataset(Augmented)"
        / "train"
    )
    if not train_dir.exists():
        matches = [p for p in base_dir.rglob("train") if p.is_dir()]
        if matches:
            train_dir = sorted(matches, key=lambda p: len(str(p)))[0]
    return train_dir


def subsample_indices(folder: ImageFolder, max_samples: int) -> List[int]:
    """Échantillon équilibré par classe (même idée que run_plant_classification)."""
    by_class: dict = {}
    for i, (_, y) in enumerate(folder.samples):
        by_class.setdefault(y, []).append(i)
    n_classes = len(by_class)
    if n_classes == 0:
        return []
    per = max(1, max_samples // n_classes)
    out: List[int] = []
    for _cls in sorted(by_class.keys()):
        idxs = by_class[_cls]
        if len(idxs) > per:
            idxs = random.sample(idxs, per)
        out.extend(idxs)
    return out


class ImageFolderSubset(Dataset):
    """Sous-ensemble d’indices + transform."""

    def __init__(self, folder: ImageFolder, indices: List[int], transform):
        self.folder = folder
        self.indices = indices
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        path, label = self.folder.samples[self.indices[i]]
        from torchvision.datasets.folder import default_loader

        img = default_loader(path)
        if self.transform is not None:
            img = self.transform(img)
        return img, label


class PlantResNet(L.LightningModule):
    def __init__(self, num_classes: int, lr: float = 1e-3):
        super().__init__()
        self.save_hyperparameters()
        w = ResNet50_Weights.IMAGENET1K_V1
        self.net = resnet50(weights=w)
        self.net.fc = nn.Linear(self.net.fc.in_features, num_classes)
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def training_step(self, batch, batch_idx: int):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)
        acc = (logits.argmax(dim=1) == y).float().mean()
        self.log("train_loss", loss, prog_bar=True, batch_size=x.size(0))
        self.log("train_acc", acc, prog_bar=True, batch_size=x.size(0))
        return loss

    def validation_step(self, batch, batch_idx: int):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)
        acc = (logits.argmax(dim=1) == y).float().mean()
        self.log("val_loss", loss, prog_bar=True, batch_size=x.size(0))
        self.log("val_acc", acc, prog_bar=True, batch_size=x.size(0))
        return loss

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="max", factor=0.4, patience=2, min_lr=1e-7
        )
        return {
            "optimizer": opt,
            "lr_scheduler": {"scheduler": sch, "monitor": "val_acc"},
        }


def export_plant_pt(
    lit: PlantResNet,
    out_pt: Path,
    num_classes: int,
    class_names: List[str],
) -> None:
    torch.save(
        {
            "state_dict": lit.net.state_dict(),
            "num_classes": num_classes,
            "class_names": class_names,
        },
        out_pt,
    )


def main() -> int:
    train_root = resolve_train_dir()
    if not train_root.exists():
        print("ERROR: dossier train introuvable:", train_root, file=sys.stderr)
        return 1

    print("Train root:", train_root)
    print(
        "MAX_SAMPLES:", MAX_SAMPLES,
        "| MAX_EPOCHS:", MAX_EPOCHS,
        "| BATCH:", BATCH_SIZE,
        "| CUDA:", torch.cuda.is_available(),
    )

    base_folder = ImageFolder(train_root, transform=None)
    all_idx = subsample_indices(base_folder, MAX_SAMPLES)
    if len(all_idx) < 10:
        print("ERROR: pas assez d’images.", file=sys.stderr)
        return 1

    labels = [base_folder.samples[i][1] for i in all_idx]
    strat = labels if min(np.bincount(labels)) >= 2 else None
    train_idx, val_idx = train_test_split(
        all_idx, test_size=0.2, random_state=SEED, stratify=strat
    )

    train_tf = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(0.12, 0.12, 0.12),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
        ]
    )

    train_ds = ImageFolderSubset(base_folder, train_idx, train_tf)
    val_ds = ImageFolderSubset(base_folder, val_idx, val_tf)
    num_classes = len(base_folder.classes)
    class_names: List[str] = list(base_folder.classes)

    nw = min(8, (os.cpu_count() or 4))
    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=nw,
        pin_memory=pin,
        persistent_workers=nw > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=nw,
        pin_memory=pin,
        persistent_workers=nw > 0,
    )

    model = PlantResNet(num_classes=num_classes, lr=LR)

    ckpt_dir = Path(__file__).resolve().parent / "lightning_plant" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_cb = ModelCheckpoint(
        dirpath=str(ckpt_dir),
        filename="plant-{epoch:02d}-{val_acc:.4f}",
        save_top_k=1,
        save_last=True,
        monitor="val_acc",
        mode="max",
    )
    early = EarlyStopping(monitor="val_acc", patience=6, mode="max")
    lr_mon = LearningRateMonitor(logging_interval="epoch")

    precision = "16-mixed" if torch.cuda.is_available() else "32-true"
    trainer = Trainer(
        max_epochs=MAX_EPOCHS,
        accelerator="auto",
        devices="auto",
        precision=precision,
        callbacks=[checkpoint_cb, early, lr_mon],
        log_every_n_steps=10,
        enable_progress_bar=True,
    )

    trainer.fit(model, train_loader, val_loader)

    # Export .pt pour le front Streamlit (sans dépendre du .ckpt Lightning)
    project_root = Path(__file__).resolve().parent
    out_pt = project_root / "plant_disease_resnet50_lightning.pt"

    best_ckpt = checkpoint_cb.best_model_path
    if best_ckpt:
        lit = PlantResNet.load_from_checkpoint(best_ckpt)
        sd = lit.net.state_dict()
    else:
        sd = model.net.state_dict()

    torch.save(
        {
            "state_dict": sd,
            "num_classes": num_classes,
            "class_names": class_names,
        },
        out_pt,
    )
    print("Modèle exporté pour le front:", out_pt)
    print("Meilleur checkpoint Lightning:", best_ckpt or "(n/a)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
