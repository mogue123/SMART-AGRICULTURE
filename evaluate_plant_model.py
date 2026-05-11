"""
Validation accuracy for the plant-disease classifier model.
Used from data.ipynb so the notebook cell cannot stay a stale 4-line copy.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split


def _notebook_ns():
    try:
        from IPython import get_ipython

        ip = get_ipython()
        if ip is not None:
            return ip.user_ns
    except Exception:
        pass
    return globals()


def _project_root_eval() -> Path:
    cwd = Path.cwd()
    for p in [cwd, *cwd.parents]:
        if (p / "smartagri_front.py").exists():
            return p
    return cwd


def _resolve_train_dir_eval(ns: dict) -> Path:
    td = ns.get("train_dir")
    if td is not None and Path(td).exists():
        return Path(td)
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


def _build_val_ds_eval():
    from tensorflow.keras.applications.resnet50 import preprocess_input as preprocess_resnet50
    from tensorflow.keras.applications.vgg16 import preprocess_input as preprocess_vgg16

    ns = _notebook_ns()
    model_name = ns.get("MODEL_NAME", "resnet50")
    img_size = ns.get("IMG_SIZE", (224, 224))
    batch_size = ns.get("BATCH_SIZE", 32)
    seed = ns.get("SEED", 42)
    max_samples = ns.get("MAX_SAMPLES", 20000)

    _preprocess = preprocess_resnet50 if str(model_name).lower() == "resnet50" else preprocess_vgg16
    train_path = _resolve_train_dir_eval(ns)
    if not train_path.exists():
        raise FileNotFoundError(
            f"Dossier train introuvable: {train_path}\n"
            "Exécutez la section téléchargement dataset ou vérifiez le chemin Kaggle."
        )
    image_paths = (
        list(train_path.rglob("*.JPG"))
        + list(train_path.rglob("*.jpg"))
        + list(train_path.rglob("*.png"))
    )
    df = pd.DataFrame({"image_path": [str(p) for p in image_paths]})
    df["label"] = [p.parent.name for p in image_paths]
    work_df = df.sample(n=min(max_samples, len(df)), random_state=seed).reset_index(drop=True)
    _min = work_df["label"].value_counts().min()
    _strat = work_df["label"] if _min >= 2 else None
    _, val_df = train_test_split(
        work_df, test_size=0.2, random_state=seed, stratify=_strat
    )
    val_gen = tf.keras.preprocessing.image.ImageDataGenerator(preprocessing_function=_preprocess)
    return val_gen.flow_from_dataframe(
        dataframe=val_df,
        x_col="image_path",
        y_col="label",
        target_size=img_size,
        class_mode="categorical",
        batch_size=batch_size,
        shuffle=False,
        seed=seed,
    )


def _load_model_eval():
    ns = _notebook_ns()
    m = ns.get("model")
    if m is not None and hasattr(m, "evaluate"):
        print("Modèle: session en mémoire (variable model).")
        return m
    model_name = ns.get("MODEL_NAME", "resnet50")
    root = _project_root_eval()
    name = str(model_name)
    candidates = [
        root / f"plant_disease_{name}.keras",
        root / "training_checkpoints" / f"phase2_ft_best_{name}.keras",
        root / "training_checkpoints" / f"phase1_head_{name}.keras",
    ]
    # Dossier de ce script (souvent SmartAgri-main/SmartAgri-main/ même si smartagri_front est ailleurs)
    _here = Path(__file__).resolve().parent
    for p in sorted(_here.glob("plant_disease_*.keras")):
        if p not in candidates:
            candidates.append(p)
    _tc = _here / "training_checkpoints"
    if _tc.is_dir():
        for p in sorted(_tc.glob("*.keras")):
            if p not in candidates:
                candidates.append(p)
    for p in sorted(root.glob("plant_disease_*.keras")):
        if p not in candidates:
            candidates.append(p)
    cwd = Path.cwd()
    if cwd.resolve() != root.resolve():
        for p in sorted(cwd.glob("plant_disease_*.keras")):
            if p not in candidates:
                candidates.append(p)
    for p in candidates:
        if p.is_file():
            print("Modèle chargé:", p.resolve())
            return tf.keras.models.load_model(p)
    raise FileNotFoundError(
        "Aucun fichier .keras trouvé. Chemins testés:\n  "
        + "\n  ".join(str(p.resolve()) for p in candidates[:8])
        + "\nEntraînez puis sauvegardez, ou placez plant_disease_resnet50.keras dans le projet."
    )


def run_evaluation() -> tuple[float, float]:
    ns = _notebook_ns()
    val_ds_eval = ns.get("val_ds")
    if val_ds_eval is None:
        print("val_ds absent — reconstruction du split validation.")
        val_ds_eval = _build_val_ds_eval()
    else:
        print("val_ds: réutilisation depuis une cellule déjà exécutée.")

    model_eval = _load_model_eval()
    val_steps = len(val_ds_eval)
    val_loss, val_acc = model_eval.evaluate(val_ds_eval, steps=val_steps, verbose=1)
    print(f"Validation loss: {val_loss:.4f}")
    print(f"Validation accuracy: {val_acc:.4f}")
    return float(val_loss), float(val_acc)


if __name__ == "__main__":
    run_evaluation()
