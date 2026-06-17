"""
SmartAgri — tableau de bord agriculture de précision (Streamlit).
"""
from __future__ import annotations

import sys
from datetime import timedelta
from io import StringIO
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import smartagri_services as svc
import smartagri_irrigation_sensor as irrigation_sensor
import smartagri_soil_sensor as soil_sensor
from geolocation_component import get_geolocation

_ROOT = Path(__file__).resolve().parent

STAGE_FR = {
    "seedling": "Semis / jeune plant",
    "vegetative": "Végétatif",
    "pre-flowering": "Avant floraison",
    "flowering": "Floraison",
    "fruiting": "Fructification",
    "mature": "Maturité",
}

STATUS_FR = {
    "low": "Bas",
    "optimal": "Optimal",
    "high": "Élevé",
    "acidic": "Acide",
    "alkaline": "Alcalin",
}

st.set_page_config(
    page_title="SmartAgri — Agriculture intelligente",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

_ENV_PATH = svc.find_and_load_dotenv(_ROOT)


def inject_styles() -> None:
    st.markdown(
        """
<style>
  .sa-hero {
    background: linear-gradient(125deg, #0d4a26 0%, #1b6e3f 42%, #2d8f5a 100%);
    color: #fff;
    padding: 1.75rem 2rem;
    border-radius: 14px;
    margin-bottom: 1.25rem;
    box-shadow: 0 8px 28px rgba(13, 74, 38, 0.22);
  }
  .sa-hero h1 {
    margin: 0;
    font-size: 1.85rem;
    font-weight: 700;
    letter-spacing: -0.02em;
  }
  .sa-hero p {
    margin: 0.45rem 0 0 0;
    opacity: 0.94;
    font-size: 1.05rem;
  }
  .sa-badge {
    display: inline-block;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    margin-right: 0.35rem;
    margin-bottom: 0.35rem;
  }
  .sa-foot {
    text-align: center;
    color: #5a6b5e;
    font-size: 0.85rem;
    margin-top: 2rem;
    padding-top: 1rem;
    border-top: 1px solid #dde8e0;
  }
  div[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 12px !important;
  }
</style>
        """,
        unsafe_allow_html=True,
    )


def hero_block() -> None:
    st.markdown(
        """
<div class="sa-hero">
  <h1>SmartAgri</h1>
  <p>Agriculture de précision — météo, sol, irrigation, données ouvertes et diagnostic des cultures par IA.</p>
</div>
        """,
        unsafe_allow_html=True,
    )


def sidebar_app() -> None:
    with st.sidebar:
        st.markdown("### SmartAgri")
        st.caption("Pilotage agricole & aide à la décision")
        st.divider()
        if _ENV_PATH:
            st.success("Fichier `.env` chargé")
            st.caption(str(_ENV_PATH))
        else:
            st.warning("Aucun `.env` — certaines APIs resteront indisponibles.")
        st.divider()
        st.markdown("**Raccourcis**")
        st.caption(
            "• Météo & parcelle : géolocalisation + Open-Meteo\n"
            "• Sol, eau & croissance : analyses et suivis\n"
            "• Diagnostic IA : modèle `.keras` ou export PyTorch `.pt`"
        )
        st.divider()
        st.markdown("**Interpréteur Python**")
        st.caption(sys.executable)
        _exe_l = sys.executable.lower().replace("\\", "/")
        if "sa_venv" not in _exe_l and "venv-smartagri" not in _exe_l:
            st.warning(
                "Pour **TensorFlow / Diagnostic IA**, utilisez le Python du dossier "
                "`%USERPROFILE%\\sa_venv` : fermez Streamlit, puis double-cliquez sur "
                "**`run_smartagri_front.bat`** (ou choisissez cet interpréteur dans Cursor : "
                "Paramètres → Python → `…\\\\sa_venv\\\\Scripts\\\\python.exe`)."
            )


@st.cache_resource
def load_diagnostic_model(model_path: str):
    """Charge un modèle Keras (`.keras`) ou PyTorch (`.pt` / `.pth`)."""
    p = Path(model_path)
    if not p.exists():
        return None
    suf = p.suffix.lower()
    if suf in (".pt", ".pth"):
        from smartagri_torch_infer import load_plant_torch_model

        model, class_names = load_plant_torch_model(p)
        return {"backend": "torch", "model": model, "class_names": class_names}
    import tensorflow as tf

    return {"backend": "keras", "model": tf.keras.models.load_model(p), "class_names": None}


def predict_diagnostic(
    bundle: dict,
    img: Image.Image,
    img_size=(224, 224),
    model_path: str = "",
) -> np.ndarray:
    if bundle is None:
        raise ValueError("Modèle non chargé")
    if bundle["backend"] == "torch":
        from smartagri_torch_infer import predict_plant_torch

        return predict_plant_torch(bundle["model"], img, img_size)

    import tensorflow as tf

    model = bundle["model"]
    image = img.convert("RGB").resize(img_size)
    # Aligné entraînement corrigé : preprocess ImageNet attend RGB en [0, 255], pas [0, 1]
    arr = np.asarray(image, dtype=np.float32)
    if float(arr.max()) <= 1.0:
        arr = arr * 255.0
    arr = np.expand_dims(arr, axis=0)
    if "vgg16" in str(model_path).lower():
        arr = tf.keras.applications.vgg16.preprocess_input(arr)
    else:
        arr = tf.keras.applications.resnet50.preprocess_input(arr)
    pred = model.predict(arr, verbose=0)[0]
    return pred


@st.cache_data
def get_keras_class_names(project_root: Path) -> List[str]:
    """
    Récupère les noms de classes à partir de la structure de dossier :
    <train>/<classe>/(images...)
    """
    train_dir = svc.find_train_directory(project_root)
    if train_dir is None:
        return []

    image_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}
    classes: List[str] = []
    try:
        for p in train_dir.iterdir():
            if not p.is_dir():
                continue
            # Filtre léger : au moins un fichier image directement dans le dossier classe.
            has_img = any((f.is_file() and f.suffix.lower() in image_suffixes) for f in p.iterdir())
            if has_img:
                classes.append(p.name)
    except Exception:
        return []

    # Correspond à l'ordre de label encoding (tri alphabétique).
    return sorted(classes)


def soil_status_html(report: Dict[str, Any]) -> str:
    parts: List[str] = []
    colors = {
        "low": "#c0392b",
        "optimal": "#1b6e3f",
        "high": "#d68910",
        "acidic": "#af601a",
        "alkaline": "#6c3483",
    }
    labels = {
        "soil_moisture_status": "Humidité sol",
        "nitrogen_status": "Azote (N)",
        "phosphorus_status": "Phosphore (P)",
        "potassium_status": "Potassium (K)",
        "ph_status": "pH",
    }
    for key, title in labels.items():
        v = report.get(key, "")
        fr = STATUS_FR.get(str(v), str(v))
        c = colors.get(str(v), "#5d6d7e")
        parts.append(
            f'<span class="sa-badge" style="background:{c}22;color:{c};border:1px solid {c}44">{title}: {fr}</span>'
        )
    return " ".join(parts)


def _render_action_cards(items: List[Dict[str, Any]], title: str) -> None:
    st.markdown(f"#### {title}")
    if not items:
        st.info("Aucune recommandation pour le moment.")
        return

    priority_styles = {
        "Élevée": ("#c0392b", "#fdecea"),
        "Moyenne": ("#d68910", "#fef5e7"),
        "Faible": ("#1b6e3f", "#e8f6ee"),
    }
    high_count = sum(1 for i in items if i.get("priority") == "Élevée")
    c1, c2 = st.columns(2)
    c1.metric("Actions proposées", len(items))
    c2.metric("Priorité élevée", high_count)

    for idx, item in enumerate(items, 1):
        priority = str(item.get("priority", "Moyenne"))
        color, bg = priority_styles.get(priority, ("#5d6d7e", "#f4f6f7"))
        with st.container(border=True):
            st.markdown(
                f"""
<div style="display:flex;align-items:center;gap:0.5rem;margin-bottom:0.35rem;">
  <span style="font-size:1.35rem;">{item.get('icon', '📋')}</span>
  <strong>{idx}. {item.get('title', 'Recommandation')}</strong>
  <span style="margin-left:auto;padding:0.15rem 0.55rem;border-radius:999px;
    font-size:0.75rem;font-weight:600;color:{color};background:{bg};border:1px solid {color}33;">
    Priorité {priority.lower()}
  </span>
</div>
<p style="margin:0.25rem 0 0.5rem 0;color:#1a241c;"><strong>Action :</strong> {item.get('action', '')}</p>
<p style="margin:0;color:#5a6b5e;font-size:0.92rem;"><em>{item.get('reason', '')}</em></p>
                """,
                unsafe_allow_html=True,
            )


def _format_reading_time(iso_ts: str) -> str:
    try:
        return pd.to_datetime(iso_ts, utc=True).strftime("%d/%m/%Y %H:%M:%S UTC")
    except Exception:
        return iso_ts


def _render_soil_analysis(reading: Dict[str, Any], sensor: Dict[str, Any]) -> None:
    crop_type = str(sensor.get("crop_type", "Tomate"))
    report = svc.analyze_soil(
        float(reading["soil_moisture_pct"]),
        float(reading["nitrogen_ppm"]),
        float(reading["phosphorus_ppm"]),
        float(reading["potassium_ppm"]),
        float(reading["ph"]),
    )
    plan = svc.fertilizer_recommendation(report, crop_type=crop_type)
    items = plan.get("items", [])

    st.markdown("#### Diagnostic sol (API)")
    st.markdown(soil_status_html(report), unsafe_allow_html=True)
    _render_action_cards(items, "Plan de nutrition — recommandations API")
    st.caption(f"Culture : {plan.get('crop_type', crop_type)}")


def _render_soil_sensor_reading(sensor_id: str, ingest: bool) -> None:
    soil_sensor.ensure_demo_sensor(sensor_id)
    if ingest:
        reading = soil_sensor.simulate_and_ingest(sensor_id)
    else:
        reading = soil_sensor.get_latest_reading(sensor_id)

    if not reading:
        st.warning("Aucun relevé en base — cliquez sur « Actualiser » pour simuler un envoi capteur.")
        return

    sensor = soil_sensor.get_sensor(sensor_id) or {}
    st.caption(
        f"Capteur `{sensor_id}` · {sensor.get('parcel_name', '—')} · "
        f"Dernier envoi : {_format_reading_time(str(reading.get('recorded_at', '')))}"
    )

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Humidité sol", f"{reading['soil_moisture_pct']:.1f} %")
    m2.metric("Azote N", f"{reading['nitrogen_ppm']:.1f} ppm")
    m3.metric("Phosphore P", f"{reading['phosphorus_ppm']:.1f} ppm")
    m4.metric("Potassium K", f"{reading['potassium_ppm']:.1f} ppm")
    m5.metric("pH", f"{reading['ph']:.2f}")
    temp = reading.get("temperature_c")
    m6.metric("Temp. sol", f"{temp:.1f} °C" if temp is not None else "—")

    b1, b2, b3 = st.columns(3)
    batt = reading.get("battery_pct")
    sig = reading.get("signal_strength")
    b1.metric("Batterie capteur", f"{batt:.0f} %" if batt is not None else "—")
    b2.metric("Signal radio", f"{sig} %" if sig is not None else "—")
    b3.metric("Source", str(reading.get("source", "simulated")))

    st.divider()
    _render_soil_analysis(reading, sensor)

    history = soil_sensor.get_reading_history(sensor_id, limit=20)
    if len(history) > 1:
        with st.expander("Historique capteur (base de données)", expanded=False):
            hist_df = pd.DataFrame(history)
            hist_df["recorded_at"] = pd.to_datetime(hist_df["recorded_at"], utc=True)
            chart_df = hist_df.sort_values("recorded_at").set_index("recorded_at")[
                ["soil_moisture_pct", "nitrogen_ppm", "phosphorus_ppm", "potassium_ppm"]
            ]
            st.line_chart(chart_df, use_container_width=True)
            display_cols = [
                "recorded_at",
                "soil_moisture_pct",
                "nitrogen_ppm",
                "phosphorus_ppm",
                "potassium_ppm",
                "ph",
                "temperature_c",
                "battery_pct",
            ]
            st.dataframe(
                hist_df[display_cols].sort_values("recorded_at", ascending=False),
                use_container_width=True,
                hide_index=True,
            )


@st.fragment(run_every=timedelta(seconds=15))
def _soil_sensor_auto_panel(sensor_id: str) -> None:
    _render_soil_sensor_reading(sensor_id, ingest=True)


def page_sol() -> None:
    st.subheader("Sol & plan de nutrition")
    st.caption(
        "Flux automatique capteur terrain → base SQLite → analyse NPK / pH / humidité "
        "et recommandations d’engrais."
    )

    soil_sensor.init_soil_db()
    soil_sensor.ensure_demo_sensor()
    if "sol_deficit_seeded" not in st.session_state:
        soil_sensor.seed_deficit_scenario(soil_sensor.DEFAULT_SENSOR_ID)
        st.session_state.sol_deficit_seeded = True

    sensors = soil_sensor.list_sensors()
    sensor_ids = [s["sensor_id"] for s in sensors] or [soil_sensor.DEFAULT_SENSOR_ID]

    sensor_id = st.selectbox(
        "Capteur sol",
        sensor_ids,
        format_func=lambda sid: next(
            (f"{s['sensor_id']} — {s['parcel_name']}" for s in sensors if s["sensor_id"] == sid),
            sid,
        ),
        key="sol_sensor_id",
    )

    c_ctrl1, c_ctrl2, c_ctrl3 = st.columns([2, 1, 2])
    with c_ctrl1:
        auto_refresh = st.toggle("Actualisation automatique (15 s)", value=True, key="sol_auto_refresh")
    with c_ctrl2:
        if st.button("Actualiser", type="primary", help="Simule un nouvel envoi capteur → base de données"):
            soil_sensor.simulate_and_ingest(sensor_id)
            st.rerun()
    with c_ctrl3:
        st.caption(f"Base dédiée : `{soil_sensor.DB_PATH}`")

    if auto_refresh:
        _soil_sensor_auto_panel(sensor_id)
    else:
        _render_soil_sensor_reading(sensor_id, ingest=False)


def page_accueil() -> None:
    st.subheader("Vue d’ensemble")
    st.write(
        "Centralisez la **météo**, l’**analyse de sol**, le **calcul d’irrigation**, le **suivi de croissance** "
        "et le **diagnostic des cultures par IA**. Le module **Diagnostic IA** s’appuie sur votre modèle "
        "TensorFlow / Keras (ou PyTorch)."
    )
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Modules métier", "6", help="Onglets fonctionnels")
    with c2:
        st.metric("APIs gratuites", "Open-Meteo + Nominatim", help="Sans clé")
    with c3:
        st.metric("Données terrain", "CSV + capteurs", help="Croissance & indicateurs")
    with c4:
        st.metric("IA embarquée", "Classification", help="Fichier .keras ou .pt")

    st.divider()
    with st.container(border=True):
        st.markdown("**Par où commencer ?**")
        st.markdown(
            "- **Météo & parcelle** : saisir un lieu pour obtenir conditions actuelles  \n"
            "- **Sol & nutrition** : flux capteur sol simulé → base de données → recommandations  \n"
            "- **Eau & irrigation** : capteurs IoT météo / pluie / sol → base dédiée → planning  \n"
            "- **Diagnostic IA** : charger une image de feuille ou de plante"
        )


def page_connectivite() -> None:
    st.subheader("Connectivité & services")
    st.caption("Vérifiez l’accès aux services utilisés par la plateforme.")
    c1, c2 = st.columns([2, 1])
    with c1:
        if st.button("Lancer le test Open-Meteo & Nominatim", type="primary", use_container_width=True):
            with st.spinner("Vérification en cours…"):
                try:
                    df = svc.check_free_apis()
                    st.dataframe(df, use_container_width=True, hide_index=True)
                    ok = (df["status"] == "OK").all() if len(df) else False
                    if ok:
                        st.success("Services accessibles.")
                    else:
                        st.warning("Au moins un service a renvoyé une erreur — voir le tableau.")
                except Exception as exc:
                    st.error(str(exc))
    with c2:
        with st.container(border=True):
            st.markdown("**AquaSpy**")
            st.json(svc.check_aquaspy_key())


def page_dataset() -> None:
    st.subheader("Explorateur de données images")
    st.caption("Inventaire du jeu d’images (chemins et répartition des classes).")
    if "sm_train_dir" not in st.session_state:
        found = svc.find_train_directory(_ROOT)
        st.session_state["sm_train_dir"] = str(found) if found else str(_ROOT / "data" / "train")

    c_dl, c_help = st.columns([1, 2])
    with c_dl:
        if st.button("Télécharger le dataset (Kaggle)", help="Même source que data.ipynb : new-plant-diseases-dataset", type="secondary"):
            with st.spinner("Téléchargement via kagglehub (première fois : long)…"):
                try:
                    path = svc.download_kaggle_plant_dataset()
                    st.session_state["sm_train_dir"] = path
                    st.toast("Dataset prêt — chemin mis à jour.", icon="✅")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))
    with c_help:
        st.caption(
            "Même flux que le notebook : paquet **kagglehub**, dataset "
            "**vipoooool/new-plant-diseases-dataset**. Cache par défaut : `%KAGGLEHUB_CACHE%` ou "
            "`C:\\kagglehub_cache`. Vous pouvez aussi fixer le chemin avec la variable d’environnement "
            "**SMARTAGRI_TRAIN_DIR**."
        )

    train_dir = st.text_input(
        "Dossier d’entraînement (dossier `train` avec un sous-dossier par classe)",
        key="sm_train_dir",
        help="Ex. …/train avec Apple___scab/, Tomato___healthy/, etc.",
    )
    st.caption(
        "Formats reconnus : JPG, JPEG, PNG, BMP, WEBP, TIF… — Si le champ est vide ou inexistant, "
        "utilisez le bouton de téléchargement ci-dessus ou indiquez un chemin absolu vers votre `train`."
    )
    top_n = st.slider("Nombre de classes affichées", 5, 30, 10)
    if st.button("Analyser le dossier", type="primary"):
        try:
            df = svc.load_plant_dataset(train_dir)
            if len(df) == 0:
                p = Path(train_dir).expanduser().resolve()
                st.warning(
                    f"**0 image** dans `{p}`.\n\n"
                    "- Le dépôt Git **n’inclut généralement pas** les milliers d’images (trop lourdes). "
                    "Téléchargez un jeu (ex. **PlantVillage** sur Kaggle) et décompressez-le, puis indiquez ici le "
                    "chemin vers le dossier **`train`** (structure : `train/nom_classe/*.jpg`).\n"
                    "- Sous Windows, un **chemin absolu** évite les ambiguïtés (ex. `D:\\datasets\\plantvillage\\train`).\n"
                    "- Vérifiez que les fichiers sont bien des images (extensions ci-dessus)."
                )
                return
            st.success(f"{len(df):,} images indexées.")
            c1, c2 = st.columns(2)
            with c1:
                st.dataframe(df.head(15), use_container_width=True, height=320)
            dist = svc.label_distribution(df, top_n=top_n)
            with c2:
                if not dist.empty:
                    st.bar_chart(dist.set_index("label")["count"], height=320)
            with st.expander("Détail des comptages"):
                st.dataframe(dist, use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error(str(exc))


def _resolve_meteo_place_from_coords(lat: float, lon: float) -> str:
    loc = svc.reverse_geocode(lat, lon)
    if loc and loc.get("name"):
        return str(loc["name"])
    return f"{lat:.4f}, {lon:.4f}"


def _init_meteo_geo_state() -> None:
    if "meteo_place" not in st.session_state:
        st.session_state.meteo_place = ""
    if "meteo_geo_status" not in st.session_state:
        st.session_state.meteo_geo_status = "pending"
    if "meteo_geo_attempt" not in st.session_state:
        st.session_state.meteo_geo_attempt = 0


def _auto_detect_meteo_place() -> None:
    _init_meteo_geo_state()
    if st.session_state.meteo_geo_status != "pending":
        return

    geo_key = f"meteo_geolocation_{st.session_state.meteo_geo_attempt}"
    geo = get_geolocation(component_key=geo_key)
    if geo is None:
        return

    if geo.get("error"):
        ip_loc = svc.get_ip_geolocation()
        if ip_loc:
            st.session_state.meteo_place = ip_loc["name"]
            st.session_state.meteo_geo_status = "ip"
        else:
            st.session_state.meteo_geo_status = "failed"
        return

    coords = geo.get("coords") or {}
    lat, lon = coords.get("latitude"), coords.get("longitude")
    if lat is None or lon is None:
        st.session_state.meteo_geo_status = "failed"
        return

    st.session_state.meteo_place = _resolve_meteo_place_from_coords(float(lat), float(lon))
    st.session_state.meteo_geo_status = "gps"
    accuracy = coords.get("accuracy")
    st.session_state.meteo_geo_accuracy = float(accuracy) if accuracy is not None else None


def _meteo_geo_status_caption() -> None:
    status = st.session_state.get("meteo_geo_status")
    if status == "pending":
        st.caption(
            "Détection automatique de votre position… "
            "(autorisez l’accès à la localisation si le navigateur le demande)"
        )
    elif status == "gps":
        acc = st.session_state.get("meteo_geo_accuracy")
        if acc:
            st.caption(f"Position détectée (précision ~{acc:.0f} m) — le champ ci-dessous reste modifiable.")
        else:
            st.caption("Position détectée — le champ ci-dessous reste modifiable.")
    elif status == "ip":
        st.caption("Position approximative (adresse IP) — précisez le lieu si besoin.")
    elif status == "failed":
        st.caption("Position non détectée — saisissez un lieu manuellement.")


def page_meteo() -> None:
    st.subheader("Météo & géolocalisation")
    st.caption("Géocodage (Nominatim) puis conditions actuelles (Open-Meteo).")
    st.markdown(
        """
<style>
  iframe[title*="geolocation"] {
    height: 0 !important;
    min-height: 0 !important;
    visibility: hidden;
    border: none !important;
  }
</style>
        """,
        unsafe_allow_html=True,
    )

    _auto_detect_meteo_place()
    _meteo_geo_status_caption()

    col_place, col_geo = st.columns([5, 1])
    with col_place:
        place = st.text_input("Lieu ou adresse", key="meteo_place", placeholder="Ville, région…")
    with col_geo:
        st.write("")
        if st.button("📍", help="Actualiser ma position"):
            st.session_state.meteo_geo_status = "pending"
            st.session_state.meteo_geo_attempt = int(st.session_state.meteo_geo_attempt) + 1
            st.rerun()

    if st.button("Obtenir la météo", type="primary"):
        if not (place or "").strip():
            st.warning("Indiquez un lieu ou attendez la détection automatique de votre position.")
            return
        try:
            loc = svc.geocode_place(place)
            if not loc:
                st.warning("Lieu introuvable — précisez la recherche.")
                return
            weather = svc.get_current_weather(loc["lat"], loc["lon"])
            reco = svc.irrigation_recommendation(weather)
            st.markdown(f"**{loc.get('name', place)}** — `{loc['lat']:.4f}`, `{loc['lon']:.4f}`")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Température", f"{weather.get('temperature_c', '—')} °C")
            m2.metric("Humidité air", f"{weather.get('humidity_pct', '—')} %")
            m3.metric("Précipitations", f"{weather.get('precipitation_mm', '—')} mm")
            m4.metric("Vent", f"{weather.get('wind_speed_kmh', '—')} km/h")
            with st.container(border=True):
                st.markdown("**Recommandation irrigation**")
                st.info(reco)
        except Exception as exc:
            st.error(str(exc))


# ——— UI par module ———
@st.fragment(run_every=timedelta(seconds=15))
def _irrigation_sensor_auto_panel(parcel_id: str) -> None:
    _render_irrigation_sensor_snapshot(parcel_id, ingest=True)


def _render_irrigation_sensor_snapshot(parcel_id: str, ingest: bool) -> None:
    irrigation_sensor.ensure_demo_parcel(parcel_id)
    if ingest:
        irrigation_sensor.simulate_and_ingest_all(parcel_id)

    snapshot = irrigation_sensor.get_parcel_snapshot(parcel_id)
    if not snapshot:
        st.warning("Aucun relevé capteur — cliquez sur « Actualiser ».")
        return

    settings = snapshot.get("settings") or {}
    weather = snapshot["weather"]
    rain = snapshot["rain"]
    soil = snapshot["soil"]
    crop_stage = str(settings.get("crop_stage", "fruiting"))
    irr_method = str(settings.get("irrigation_method", "drip"))
    stage_label = STAGE_FR.get(crop_stage, crop_stage)

    st.caption(
        f"Parcelle `{parcel_id}` · {settings.get('parcel_name', '—')} · "
        f"Dernier sync : {_format_reading_time(str(weather.get('recorded_at', '')))}"
    )

    st.markdown("##### Capteurs IoT — dernières mesures")
    s1, s2, s3 = st.columns(3)
    with s1:
        with st.container(border=True):
            st.markdown("**Station météo**")
            st.caption(f"`{weather.get('sensor_id', '—')}`")
            st.metric("Température", f"{weather['temperature_c']:.1f} °C")
            st.metric("Humidité air", f"{weather['humidity_pct']:.0f} %")
            st.metric("Vent", f"{weather['wind_kmh']:.1f} km/h")
    with s2:
        with st.container(border=True):
            st.markdown("**Pluviomètre**")
            st.caption(f"`{rain.get('sensor_id', '—')}`")
            st.metric("Pluie", f"{rain['rain_mm']:.1f} mm")
            st.metric("Batterie", f"{rain.get('battery_pct', 0):.0f} %")
            st.metric("Signal", f"{rain.get('signal_strength', '—')} %")
    with s3:
        with st.container(border=True):
            st.markdown("**Sonde sol**")
            st.caption(f"`{soil.get('sensor_id', '—')}`")
            st.metric("Humidité sol", f"{soil['soil_moisture_pct']:.1f} %")
            st.metric("Batterie", f"{soil.get('battery_pct', 0):.0f} %")
            st.metric("Signal", f"{soil.get('signal_strength', '—')} %")

    plan = svc.irrigation_recommendation_plan(
        temp_c=float(weather["temperature_c"]),
        humidity_pct=float(weather["humidity_pct"]),
        wind_kmh=float(weather["wind_kmh"]),
        rain_mm=float(rain["rain_mm"]),
        soil_moisture_pct=float(soil["soil_moisture_pct"]),
        crop_stage=crop_stage,
        irrigation_method=irr_method,
        irrigation_efficiency=float(settings.get("irrigation_efficiency", 0.9)),
        target_moisture_pct=float(settings.get("target_moisture_pct", 35.0)),
    )
    sched = plan["schedule"]

    st.divider()
    st.markdown("##### Analyse irrigation (API)")
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Besoin estimé", f"{plan['daily_need_l_m2']} L/m²·j")
    a2.metric("Volume conseillé", f"{sched['recommended_l_m2']} L/m²·j")
    a3.metric("Fréquence", sched["frequency"])
    a4.metric("Stade culture", stage_label)

    _render_action_cards(plan.get("items", []), "Recommandations irrigation & économie d'eau")

    history = irrigation_sensor.get_reading_history(parcel_id, limit=15)
    if any(history.values()):
        with st.expander("Historique capteurs (tables dédiées)", expanded=False):
            if history["weather"]:
                wdf = pd.DataFrame(history["weather"])
                wdf["recorded_at"] = pd.to_datetime(wdf["recorded_at"], utc=True)
                st.markdown("**Station météo** (`weather_readings`)")
                st.line_chart(
                    wdf.sort_values("recorded_at").set_index("recorded_at")[
                        ["temperature_c", "humidity_pct", "wind_kmh"]
                    ],
                    use_container_width=True,
                )
            if history["rain"]:
                rdf = pd.DataFrame(history["rain"])
                rdf["recorded_at"] = pd.to_datetime(rdf["recorded_at"], utc=True)
                st.markdown("**Pluviomètre** (`rain_readings`)")
                st.line_chart(
                    rdf.sort_values("recorded_at").set_index("recorded_at")[["rain_mm"]],
                    use_container_width=True,
                )
            if history["soil"]:
                sdf = pd.DataFrame(history["soil"])
                sdf["recorded_at"] = pd.to_datetime(sdf["recorded_at"], utc=True)
                st.markdown("**Humidité sol** (`soil_moisture_readings`)")
                st.line_chart(
                    sdf.sort_values("recorded_at").set_index("recorded_at")[["soil_moisture_pct"]],
                    use_container_width=True,
                )


def page_eau() -> None:
    st.subheader("Eau & irrigation")
    st.caption(
        "Flux IoT multi-capteurs (météo, pluie, sol) → tables SQLite dédiées → "
        "calcul du besoin en eau et recommandations."
    )

    irrigation_sensor.init_irrigation_db()
    irrigation_sensor.ensure_demo_parcel()
    if "eau_demo_seeded" not in st.session_state:
        irrigation_sensor.seed_demo_scenario()
        st.session_state.eau_demo_seeded = True

    parcels = irrigation_sensor.list_parcels()
    parcel_ids = [p["parcel_id"] for p in parcels] or [irrigation_sensor.DEFAULT_PARCEL_ID]
    parcel_id = st.selectbox(
        "Parcelle irriguée",
        parcel_ids,
        format_func=lambda pid: next(
            (f"{p['parcel_id']} — {p['parcel_name']}" for p in parcels if p["parcel_id"] == pid),
            pid,
        ),
        key="eau_parcel_id",
    )

    sensors = irrigation_sensor.list_sensors(parcel_id)
    if sensors:
        with st.expander("Capteurs IoT enregistrés", expanded=False):
            st.dataframe(
                pd.DataFrame(sensors)[["sensor_id", "sensor_type", "label"]],
                use_container_width=True,
                hide_index=True,
            )

    c_ctrl1, c_ctrl2, c_ctrl3 = st.columns([2, 1, 2])
    with c_ctrl1:
        auto_refresh = st.toggle("Actualisation automatique (15 s)", value=True, key="eau_auto_refresh")
    with c_ctrl2:
        if st.button("Actualiser", type="primary", key="eau_refresh", help="Simule l'envoi des 3 capteurs IoT"):
            irrigation_sensor.simulate_and_ingest_all(parcel_id)
            st.rerun()
    with c_ctrl3:
        st.caption(f"Base dédiée : `{irrigation_sensor.DB_PATH}`")

    if auto_refresh:
        _irrigation_sensor_auto_panel(parcel_id)
    else:
        _render_irrigation_sensor_snapshot(parcel_id, ingest=False)


def page_integrations() -> None:
    st.subheader("Intégrations & données partenaires")
    st.caption("Clés et URL dans le fichier `.env` à la racine du projet.")

    with st.expander("USDA FoodData Central — recherche alimentaire", expanded=True):
        q = st.text_input("Produit ou ingrédient", value="tomato", key="usda_q")
        if st.button("Rechercher", key="usda_btn"):
            out = svc.search_usda_food_nutrients(q)
            if "error" in out:
                st.warning(out["error"])
            else:
                st.metric("Résultats trouvés", f"{out.get('total_hits', 0):,}")
                st.dataframe(pd.DataFrame(out.get("foods", [])), use_container_width=True, hide_index=True)

    with st.expander("Agromonitoring — sol par polygone"):
        st.caption("Clé `AGROMONITORING_API_KEY` ; optionnel `AGROMONITORING_POLYID`.")
        ag_lat = st.number_input("Latitude", -90.0, 90.0, 36.8065, key="ag_lat")
        ag_lon = st.number_input("Longitude", -180.0, 180.0, 10.1815, key="ag_lon")
        if st.button("Interroger le sol", key="ag_btn"):
            out = svc.get_agromonitoring_soil(ag_lat, ag_lon)
            if out.get("error"):
                st.error(out["error"])
            else:
                if out.get("polyid"):
                    st.success(f"Polygone : `{out['polyid']}`")
                if out.get("hint"):
                    st.info(out["hint"])
                st.json(out.get("data", out))

    with st.expander("CropX — instantané terrain"):
        fid = st.text_input("Identifiant parcelle (field_id)", value="demo-field", key="cropx_fid")
        if st.button("Récupérer les données", key="cropx_btn"):
            st.json(svc.get_cropx_soil_snapshot(fid))

    with st.expander("FAO — échantillon climat / émissions (FAOSTAT)"):
        cc = st.text_input("Code pays FAO", value="TUN", max_chars=3)
        y0 = st.number_input("Année début", 1990, 2030, 2020)
        y1 = st.number_input("Année fin", 1990, 2030, 2024)
        if st.button("Interroger l’API FAO", key="fao_btn"):
            st.json(svc.get_fao_climate_data(country_code=cc, start_year=int(y0), end_year=int(y1)))

    with st.expander("AquaSpy — humidité (si clé configurée)"):
        afid = st.text_input("Identifiant terrain", value="field-1", key="aq_fid")
        if st.button("Interroger AquaSpy", key="aq_btn"):
            st.json(svc.get_aquaspy_soil_moisture(afid))


def page_croissance() -> None:
    st.subheader("Suivi de croissance")
    st.caption("Historique de hauteur (et optionnellement nombre de feuilles) ; estimation de stade.")
    sample = """date,height_cm,leaf_count
2024-01-01,5,4
2024-02-01,18,12
2024-03-01,35,28"""
    csv_text = st.text_area("Données CSV", value=sample, height=140)
    h_test = st.number_input("Hauteur pour estimer le stade (cm)", 0.0, 200.0, 25.0)
    if st.button("Analyser la série", type="primary"):
        try:
            gdf = pd.read_csv(StringIO(csv_text))
            tracked = svc.track_growth(gdf.to_dict("records"))
            if tracked.empty:
                st.warning("Aucune ligne valide.")
                return
            if "date" in tracked.columns and "height_cm" in tracked.columns:
                plot_df = tracked[["date", "height_cm"]].copy()
                plot_df["date"] = pd.to_datetime(plot_df["date"])
                st.line_chart(plot_df.set_index("date")["height_cm"])
            st.dataframe(tracked, use_container_width=True, hide_index=True)
            stade = svc.estimate_growth_stage(h_test)
            st.success(
                f"Stade estimé pour **{h_test} cm** : **{stade}** — {STAGE_FR.get(stade, stade)}"
            )
        except Exception as exc:
            st.error(str(exc))


def page_ia() -> None:
    st.subheader("Diagnostic sanitaire — vision par ordinateur")
    st.caption(
        "Modèle **Keras** (`.keras`) ou **PyTorch** (`.pt`) : classification multi-classes "
        "(maladies / santé des feuilles). Libellés : dossier `train/` pour Keras, fichier pour Lightning."
    )
    with st.expander("Configuration Windows / TensorFlow", expanded=True):
        st.markdown(
            "L’erreur **`No module named 'tensorflow.python'`** vient d’un TensorFlow **mal installé** "
            "(souvent avec le **Python du Microsoft Store** : chemins trop longs).\n\n"
            "1. **Fermez** cette fenêtre Streamlit.\n"
            "2. Depuis l’explorateur, ouvrez le dossier du projet et **double-cliquez** sur "
            "**`run_smartagri_front.bat`** (il utilise `%USERPROFILE%\\sa_venv\\Scripts\\python.exe`).\n"
            "3. Si `sa_venv` n’existe pas, dans **cmd** ou **PowerShell** :\n"
            "```\n"
            "python -m venv %USERPROFILE%\\sa_venv\n"
            "%USERPROFILE%\\sa_venv\\Scripts\\pip install tensorflow streamlit pandas numpy requests Pillow\n"
            "```\n"
            "4. Sous **Cursor / VS Code** : interpréteur Python = "
            "`${env:USERPROFILE}\\\\sa_venv\\\\Scripts\\\\python.exe` (déjà dans `.vscode/settings.json`)."
        )

    default_model = str(_ROOT / "plant_disease_resnet50.keras")
    model_path = st.text_input(
        "Chemin du fichier modèle (.keras ou .pt)",
        value=default_model,
        help="Keras : noms de classes déduits du dossier `train/` (voir dataset). PyTorch Lightning : libellés embarqués dans le `.pt`.",
    )
    uploaded_file = st.file_uploader("Image à analyser", type=["jpg", "jpeg", "png"])

    if st.button("Lancer le diagnostic", type="primary"):
        try:
            bundle = load_diagnostic_model(model_path)
            if bundle is None:
                st.error("Modèle introuvable — vérifiez le chemin.")
            elif uploaded_file is None:
                st.warning("Ajoutez une image.")
            else:
                img = Image.open(uploaded_file)
                cimg, cres = st.columns([1, 2])
                with cimg:
                    st.image(img, caption="Image analysée", use_container_width=True)
                pred = predict_diagnostic(bundle, img, model_path=model_path)
                pred_idx = int(np.argmax(pred))
                conf = float(pred[pred_idx])
                classes: List[str] = []
                if bundle.get("class_names"):
                    classes = list(bundle["class_names"])
                if not classes and bundle.get("backend") == "keras":
                    classes = get_keras_class_names(_ROOT)

                pred_label = classes[pred_idx] if pred_idx < len(classes) else f"classe_{pred_idx}"
                with cres:
                    st.metric("Classe prédite", pred_label, f"confiance {conf:.1%}")
                    st.progress(min(1.0, conf))
                    topk = np.argsort(pred)[-5:][::-1]
                    rows = []
                    for i in topk:
                        label = classes[i] if i < len(classes) else f"classe_{int(i)}"
                        rows.append({"Rang": len(rows) + 1, "Libellé": label, "Score": float(pred[i])})
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error(f"{exc}")
            mp = Path(model_path).suffix.lower()
            if mp in (".keras", ".h5"):
                st.info(
                    "**À faire :** arrêter Streamlit, puis relancer l’app uniquement via "
                    "**`run_smartagri_front.bat`** ou la commande :  \n"
                    r"`%USERPROFILE%\sa_venv\Scripts\python.exe -m streamlit run smartagri_front.py`"
                )
            elif mp in (".pt", ".pth"):
                st.info(
                    "Vérifiez que **torch** et **torchvision** sont installés :  \n"
                    r"`pip install torch torchvision`"
                )


# ——— App ———

inject_styles()
sidebar_app()
hero_block()

tabs = st.tabs(
    [
        "Accueil",
        "Météo & parcelle",
        "Sol & nutrition",
        "Eau & irrigation",
        "Croissance",
        "Diagnostic IA",
    ]
)

with tabs[0]:
    page_accueil()
with tabs[1]:
    page_meteo()
with tabs[2]:
    page_sol()
with tabs[3]:
    page_eau()
with tabs[4]:
    page_croissance()
with tabs[5]:
    page_ia()

st.markdown(
    '<p class="sa-foot">SmartAgri — Projet agriculture intelligente · Données à titre indicatif, valider sur le terrain.</p>',
    unsafe_allow_html=True,
)
