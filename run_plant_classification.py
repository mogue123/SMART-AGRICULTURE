"""
Exécute le pipeline classification maladies (ResNet50 / VGG16) hors notebook.
Utilise le même prétraitement et la même architecture que data.ipynb §4.

Usage:
  C:\\venv-smartagri\\Scripts\\python.exe run_plant_classification.py
  set SMARTAGRI_FULL=1   # MAX_SAMPLES=20000, plus d'époques (long sur CPU)
Sans SMARTAGRI_FULL : mode rapide (échantillon réduit, époques réduites).
"""
from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import pandas as pd

# --- Config (défaut = démo rapide ; SMARTAGRI_FULL=1 = paramètres notebook)
FULL = os.environ.get("SMARTAGRI_FULL", "").lower() in ("1", "true", "yes")
MODEL_NAME = os.environ.get("SMARTAGRI_MODEL", "resnet50").lower()
MAX_SAMPLES = 20000 if FULL else 800
# Phase 1 (tête) + phase 2 (fine-tune partiel) — plus d’époques si FULL
EPOCHS_HEAD = 12 if FULL else 3
EPOCHS_FINETUNE = 8 if FULL else 2
BATCH_SIZE = 32
IMG_SIZE = (224, 224)
SEED = 42

random.seed(SEED)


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


def load_plant_dataset_capped(train_dir: Path, max_samples: int) -> pd.DataFrame:
    """Échantillonne par classe (sans lister toutes les images du disque)."""
    class_dirs = sorted([d for d in train_dir.iterdir() if d.is_dir()])
    if not class_dirs:
        return pd.DataFrame(columns=["image_path", "label"])
    n_classes = len(class_dirs)
    per_class = max(1, max_samples // n_classes)
    rows: list[tuple[str, str]] = []
    for d in class_dirs:
        imgs = list(d.glob("*.JPG")) + list(d.glob("*.jpg")) + list(d.glob("*.png"))
        if not imgs:
            continue
        if len(imgs) > per_class:
            imgs = random.sample(imgs, per_class)
        for p in imgs:
            rows.append((str(p), d.name))
    return pd.DataFrame(rows, columns=["image_path", "label"])


def main() -> int:
    train_dir = resolve_train_dir()
    if not train_dir.exists():
        print("ERROR: dossier train introuvable:", train_dir, file=sys.stderr)
        return 1

    print("Train dir:", train_dir)
    print("Mode:", "FULL (notebook)" if FULL else "FAST (démo)")
    print(
        "MODEL_NAME:",
        MODEL_NAME,
        "| MAX_SAMPLES:",
        MAX_SAMPLES,
        "| EPOCHS head:",
        EPOCHS_HEAD,
        "| EPOCHS fine-tune:",
        EPOCHS_FINETUNE,
    )

    try:
        import tensorflow as tf
    except ImportError as e:
        print("ERROR: TensorFlow requis. Utilisez:", file=sys.stderr)
        print(r"  C:\venv-smartagri\Scripts\python.exe run_plant_classification.py", file=sys.stderr)
        print(e, file=sys.stderr)
        return 1

    from sklearn.model_selection import train_test_split
    from tensorflow.keras import layers, models
    from tensorflow.keras.applications import ResNet50, VGG16
    from tensorflow.keras.applications.resnet50 import preprocess_input as preprocess_resnet50
    from tensorflow.keras.applications.vgg16 import preprocess_input as preprocess_vgg16
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

    tf.keras.utils.set_random_seed(SEED)

    df = load_plant_dataset_capped(train_dir, MAX_SAMPLES)
    if df.empty:
        print("ERROR: aucune image trouvée sous", train_dir, file=sys.stderr)
        return 1

    print(f"Dataset chargé: {len(df)} images, {df['label'].nunique()} classes")

    work_df = df
    _min = work_df["label"].value_counts().min()
    _strat = work_df["label"] if _min >= 2 else None

    train_df, val_df = train_test_split(
        work_df,
        test_size=0.2,
        random_state=SEED,
        stratify=_strat,
    )
    num_classes = train_df["label"].nunique()
    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Classes: {num_classes}")

    _preprocess = preprocess_resnet50 if MODEL_NAME == "resnet50" else preprocess_vgg16

    # Pas de rescale 1/255 : preprocess_input ResNet/VGG attend des pixels RGB dans [0, 255]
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
    )

    idx_to_class = {v: k for k, v in train_ds.class_indices.items()}

    def build_model(model_name: str, n_cls: int, img_size=(224, 224), base_trainable: bool = False):
        input_shape = (img_size[0], img_size[1], 3)
        if model_name == "resnet50":
            base = ResNet50(weights="imagenet", include_top=False, input_shape=input_shape)
        elif model_name == "vgg16":
            base = VGG16(weights="imagenet", include_top=False, input_shape=input_shape)
        else:
            raise ValueError("MODEL_NAME must be resnet50 or vgg16")
        base.trainable = base_trainable
        if base_trainable and model_name == "resnet50":
            for layer in base.layers[:-38]:
                layer.trainable = False
        elif base_trainable and model_name == "vgg16":
            for layer in base.layers[:-8]:
                layer.trainable = False
        m = models.Sequential(
            [
                base,
                layers.GlobalAveragePooling2D(),
                layers.Dropout(0.3),
                layers.Dense(512, activation="relu"),
                layers.Dropout(0.25),
                layers.Dense(n_cls, activation="softmax"),
            ]
        )
        lr = 1e-5 if base_trainable else 1e-3
        m.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        return m, base

    model, base = build_model(MODEL_NAME, num_classes, img_size=IMG_SIZE, base_trainable=False)

    callbacks = [
        EarlyStopping(monitor="val_accuracy", patience=4, mode="max", restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.4, patience=2, min_lr=1e-7, verbose=1),
    ]
    steps_per_epoch = len(train_ds)
    validation_steps = len(val_ds)

    print("Phase 1 — tête de classification (backbone gelé)…")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_HEAD,
        steps_per_epoch=steps_per_epoch,
        validation_steps=validation_steps,
        callbacks=callbacks,
        verbose=1,
    )

    print("Phase 2 — fine-tune (derniers blocs du backbone, lr bas)…")
    base.trainable = True
    if MODEL_NAME == "resnet50":
        for layer in base.layers[:-38]:
            layer.trainable = False
    else:
        for layer in base.layers[:-8]:
            layer.trainable = False
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    ft_callbacks = [
        EarlyStopping(monitor="val_accuracy", patience=3, mode="max", restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-8, verbose=1),
    ]
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_FINETUNE,
        steps_per_epoch=steps_per_epoch,
        validation_steps=validation_steps,
        callbacks=ft_callbacks,
        verbose=1,
    )

    val_loss, val_acc = model.evaluate(val_ds, steps=validation_steps, verbose=1)
    print(f"Validation loss: {val_loss:.4f} | accuracy: {val_acc:.4f}")

    # Inférence test
    import numpy as np
    from tensorflow.keras.preprocessing import image as keras_image

    sample_path = val_df.iloc[0]["image_path"]
    img = keras_image.load_img(sample_path, target_size=IMG_SIZE)
    arr = keras_image.img_to_array(img)
    arr = np.expand_dims(arr, axis=0)
    arr = _preprocess(arr)
    pred = model.predict(arr, verbose=0)[0]
    pred_idx = int(np.argmax(pred))
    pred_label = idx_to_class[pred_idx]
    print(f"Exemple val: {sample_path}")
    print(f"  prédit: {pred_label} (conf {float(pred[pred_idx]):.3f})")

    project_root = Path(__file__).resolve().parent
    out = project_root / f"plant_disease_{MODEL_NAME}.keras"
    model.save(out)
    print("Modèle sauvegardé:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
