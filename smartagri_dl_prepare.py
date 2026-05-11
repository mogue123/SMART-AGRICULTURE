"""
Préparation du dataset + modèle pour la classification de maladies des plantes.
Utilisé par data.ipynb : une seule source de vérité (évite NameError si la cellule setup n'est pas exécutée).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, MutableMapping

import pandas as pd

try:
    import tensorflow as tf
except ImportError as e:
    raise RuntimeError(
        "TensorFlow failed to load. Select Jupyter kernel 'Python (smartagri TF)' "
        r"(C:\venv-smartagri\Scripts\python.exe). "
        "The Microsoft Store Python often has an incomplete TensorFlow install.\n"
        f"Current interpreter: {sys.executable}\nError: {e}"
    ) from e

from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50, VGG16
from tensorflow.keras.applications.resnet50 import preprocess_input as preprocess_resnet50
from tensorflow.keras.applications.vgg16 import preprocess_input as preprocess_vgg16
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.model_selection import train_test_split


def _resolve_train_dir() -> Path:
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


def _load_plant_dataset_default(train_dir: str) -> pd.DataFrame:
    train_path = Path(train_dir)
    image_paths = (
        list(train_path.rglob("*.JPG"))
        + list(train_path.rglob("*.jpg"))
        + list(train_path.rglob("*.png"))
    )
    data = pd.DataFrame({"image_path": [str(p) for p in image_paths]})
    data["label"] = [p.parent.name for p in image_paths]
    return data


def build_model(model_name: str, num_classes: int, img_size=(224, 224)):
    input_shape = (img_size[0], img_size[1], 3)

    if model_name.lower() == "resnet50":
        base = ResNet50(weights="imagenet", include_top=False, input_shape=input_shape)
    elif model_name.lower() == "vgg16":
        base = VGG16(weights="imagenet", include_top=False, input_shape=input_shape)
    else:
        raise ValueError("MODEL_NAME must be 'resnet50' or 'vgg16'")

    base.trainable = False

    model = models.Sequential(
        [
            base,
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.3),
            layers.Dense(512, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base


def prepare_plant_model_env(ns: MutableMapping[str, Any] | None = None) -> Dict[str, Any]:
    """
    Construit train_ds, val_ds, model, base et les constantes (MODEL_NAME, EPOCHS_*, etc.).
    Met à jour `ns` (ex. globals() du notebook) si fourni.
    """
    g: MutableMapping[str, Any] = ns if ns is not None else {}

    tf.keras.utils.set_random_seed(42)
    print("TensorFlow:", tf.__version__)

    MODEL_NAME = g.get("MODEL_NAME", "resnet50")
    IMG_SIZE = g.get("IMG_SIZE", (224, 224))
    BATCH_SIZE = g.get("BATCH_SIZE", 32)
    EPOCHS_HEAD = g.get("EPOCHS_HEAD", 12)
    EPOCHS_FINETUNE = g.get("EPOCHS_FINETUNE", 8)
    MAX_SAMPLES = g.get("MAX_SAMPLES", 20000)
    SEED = g.get("SEED", 42)

    _loader = g.get("load_plant_dataset", _load_plant_dataset_default)

    if "df" not in g or getattr(g.get("df"), "empty", True):
        train_dir = _resolve_train_dir()
        if not train_dir.exists():
            raise FileNotFoundError(
                f"Dossier train introuvable: {train_dir}\n"
                "Exécute la section 1 (téléchargement Kaggle) ou vérifie C:\\kagglehub_cache."
            )
        df = _loader(str(train_dir))
        g["df"] = df
    else:
        df = g["df"]

    if df.empty:
        raise ValueError("Le DataFrame `df` est vide : aucune image trouvée sous le dossier train.")

    work_df = df.sample(n=min(MAX_SAMPLES, len(df)), random_state=SEED).reset_index(drop=True)
    _min = work_df["label"].value_counts().min()
    _strat = work_df["label"] if _min >= 2 else None
    if _strat is None:
        print("Note: stratify désactivé (au moins une classe a < 2 images dans l'échantillon).")

    train_df, val_df = train_test_split(
        work_df,
        test_size=0.2,
        random_state=SEED,
        stratify=_strat,
    )

    num_classes = train_df["label"].nunique()
    print(f"Using {len(work_df)} images | Train: {len(train_df)} | Val: {len(val_df)} | Classes: {num_classes}")

    _preprocess = preprocess_resnet50 if MODEL_NAME.lower() == "resnet50" else preprocess_vgg16

    train_gen = tf.keras.preprocessing.image.ImageDataGenerator(
        preprocessing_function=_preprocess,
        rotation_range=20,
        zoom_range=0.15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
    )

    val_gen = tf.keras.preprocessing.image.ImageDataGenerator(
        preprocessing_function=_preprocess,
    )

    train_ds = train_gen.flow_from_dataframe(
        dataframe=train_df,
        x_col="image_path",
        y_col="label",
        target_size=IMG_SIZE,
        class_mode="categorical",
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=SEED,
    )

    val_ds = val_gen.flow_from_dataframe(
        dataframe=val_df,
        x_col="image_path",
        y_col="label",
        target_size=IMG_SIZE,
        class_mode="categorical",
        batch_size=BATCH_SIZE,
        shuffle=False,
        seed=SEED,
    )

    idx_to_class = {v: k for k, v in train_ds.class_indices.items()}

    model, base = build_model(MODEL_NAME, num_classes=num_classes, img_size=IMG_SIZE)

    out = {
        "tf": tf,
        "MODEL_NAME": MODEL_NAME,
        "IMG_SIZE": IMG_SIZE,
        "BATCH_SIZE": BATCH_SIZE,
        "EPOCHS_HEAD": EPOCHS_HEAD,
        "EPOCHS_FINETUNE": EPOCHS_FINETUNE,
        "MAX_SAMPLES": MAX_SAMPLES,
        "SEED": SEED,
        "train_df": train_df,
        "val_df": val_df,
        "train_ds": train_ds,
        "val_ds": val_ds,
        "idx_to_class": idx_to_class,
        "_preprocess": _preprocess,
        "model": model,
        "base": base,
        "EarlyStopping": EarlyStopping,
        "ModelCheckpoint": ModelCheckpoint,
        "ReduceLROnPlateau": ReduceLROnPlateau,
        "num_classes": num_classes,
    }

    if ns is not None:
        ns.update(out)

    return out
