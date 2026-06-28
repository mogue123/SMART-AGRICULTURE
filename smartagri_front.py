"""
SmartAgri — tableau de bord agriculture de précision (Streamlit).
"""
from __future__ import annotations

import sys
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

import smartagri_auth as auth
import smartagri_network as network
import smartagri_services as svc
import smartagri_irrigation_sensor as irrigation_sensor
import smartagri_soil_sensor as soil_sensor
import smartagri_userware as userware
from geolocation_component import get_geolocation
from smartagri_userware import ConsentRequiredError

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

SIDEBAR_MENU: List[tuple[str, str]] = [
    ("dashboard", "Tableau de bord"),
    ("compose", "Composer mes services"),
    ("consult", "Mes services"),
    ("governance", "Gouvernance et droits"),
    ("network", "Mon réseau"),
]

PARTNER_SIDEBAR_MENU: List[tuple[str, str]] = [
    ("dashboard", "Tableau de bord"),
    ("network", "Mon réseau"),
]

SERVICE_LABELS: Dict[str, str] = {
    "meteo": "Méteo",
    "sol": "Recommandation Fertilisation",
    "eau": "Irrigation Optimisée",
    "ia": "Santé Cultures",
}

_COMPOSE_MODULE_IDS = ("meteo", "sol", "eau", "ia")

_COMPOSE_CARD_META: Dict[str, Dict[str, str]] = {
    "meteo": {
        "icon": "🌤️",
        "title": "Méteo",
        "subtitle": "Flux météorologique — temps, humidité et localisation parcelle",
    },
    "sol": {
        "icon": "🌿",
        "title": "Recommandation Fertilisation",
        "subtitle": "Analyse agronomique du sol — NPK, pH et conseils engrais",
    },
    "eau": {
        "icon": "💧",
        "title": "Irrigation Optimisée",
        "subtitle": "Gestion hydrique — capteurs pluie, sol et plan d'arrosage",
    },
    "ia": {
        "icon": "🔬",
        "title": "Santé Cultures",
        "subtitle": "Diagnostic des cultures — analyse photo locale (IA)",
    },
}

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
  .sa-ia-hero {
    background: #fafcfb;
    color: #1a241c;
    padding: 0.75rem 1rem;
    border-radius: 10px;
    margin-bottom: 0.65rem;
    border: 1px solid #e4ece7;
    border-left: 3px solid #1b6e3f;
  }
  .sa-ia-hero h3 {
    margin: 0;
    font-size: 1.1rem;
    font-weight: 600;
    color: #1a241c;
  }
  .sa-ia-hero p {
    margin: 0.25rem 0 0 0;
    font-size: 0.86rem;
    color: #5a6b5e;
  }
  .sa-ia-tip {
    padding: 0.85rem 1rem;
    border-radius: 12px;
    background: #f4faf6;
    border: 1px solid #d8ebe0;
    font-size: 0.88rem;
    color: #3d5245;
    height: 100%;
  }
  .sa-ia-empty {
    padding: 2.5rem 1.5rem;
    border-radius: 14px;
    border: 2px dashed #b8d4c4;
    background: #f8fcf9;
    text-align: center;
    color: #5a6b5e;
  }
  .sa-ia-score-row {
    margin: 0.35rem 0;
  }
  .sa-ia-score-label {
    font-size: 0.84rem;
    color: #2c3e34;
    margin-bottom: 0.15rem;
  }
  .sa-ia-score-bar {
    height: 8px;
    border-radius: 999px;
    background: #e8f0eb;
    overflow: hidden;
  }
  .sa-ia-score-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #1b6e3f, #3d9970);
  }
  /* ——— Authentification ——— */
  .stApp:has(.sa-auth-page-marker) {
    background: linear-gradient(165deg, #dcefe0 0%, #f4faf5 35%, #e8f3ea 100%) !important;
  }
  .stApp:has(.sa-auth-page-marker) section[data-testid="stSidebar"] {
    display: none !important;
  }
  .stApp:has(.sa-auth-page-marker) [data-testid="stAppViewContainer"] {
    margin-left: 0 !important;
    max-width: 100% !important;
  }
  .sa-auth-page-marker { display: none; }
  div[data-testid="stVerticalBlock"]:has(> div > .sa-auth-frame-marker),
  .stApp:has(.sa-auth-page-marker) div[data-testid="column"]:has(.sa-auth-frame-marker) {
    border: 3px solid #2d8f5a;
    border-radius: 28px;
    padding: 0 1.75rem 1.75rem 1.75rem;
    background: linear-gradient(180deg, #ffffff 0%, #f6fbf7 100%);
    box-shadow: 0 14px 42px rgba(13, 74, 38, 0.14);
    position: relative;
    overflow: hidden;
  }
  div[data-testid="stVerticalBlock"]:has(> div > .sa-auth-frame-marker)::before,
  .stApp:has(.sa-auth-page-marker) div[data-testid="column"]:has(.sa-auth-frame-marker)::before {
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 6px;
    background: linear-gradient(90deg, #0d4a26, #3d9970, #7cb342, #3d9970, #0d4a26);
    border-radius: 25px 25px 0 0;
  }
  .sa-auth-frame-marker { display: none; }
  .sa-auth-header-band {
    background: linear-gradient(125deg, #0d4a26 0%, #1b6e3f 55%, #2d8f5a 100%);
    margin: 0 -1.75rem 1.25rem -1.75rem;
    padding: 1.35rem 1.5rem 1.1rem 1.5rem;
    text-align: center;
    border-bottom: 2px solid #7cb342;
    border-radius: 25px 25px 0 0;
  }
  .sa-auth-brand {
    text-align: center;
    font-size: 2.5rem;
    font-weight: 800;
    color: #ffffff;
    letter-spacing: -0.03em;
    margin: 0;
    font-family: "Arial Black", Arial, sans-serif;
  }
  .sa-auth-brand-icon {
    font-size: 2.2rem;
    margin-right: 0.35rem;
    vertical-align: middle;
  }
  .sa-auth-tagline {
    text-align: center;
    color: #d4ecd9;
    font-size: 0.92rem;
    margin: 0.45rem 0 0 0;
  }
  .sa-auth-card-title {
    color: #1a331e;
    font-weight: 800;
    font-size: 1.05rem;
    margin: 0.75rem 0 1rem 0;
    font-family: "Arial Black", Arial, sans-serif;
  }
  .sa-auth-label {
    color: #1a331e;
    font-weight: 700;
    font-size: 0.82rem;
    margin: 0.65rem 0 0.25rem 0;
  }
  .stApp:has(.sa-auth-page-marker) div[data-testid="stTextInput"] input,
  .stApp:has(.sa-auth-page-marker) div[data-testid="stSelectbox"] > div > div {
    background-color: #1a1a1a !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 6px !important;
    min-height: 2.4rem;
  }
  .stApp:has(.sa-auth-page-marker) div[data-testid="stForm"] {
    border: none;
    padding: 0;
  }
  .stApp:has(.sa-auth-page-marker) button[kind="primary"],
  .stApp:has(.sa-auth-page-marker) button[kind="secondary"] {
    background-color: #2d8f5a !important;
    color: #fff !important;
    border: none !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
  }
  .stApp:has(.sa-auth-page-marker) .stTabs [data-baseweb="tab-list"] {
    display: flex !important;
    justify-content: space-between !important;
    width: 100% !important;
    gap: 0;
    border-bottom: 2px solid #b8dcc0;
    padding-bottom: 0;
  }
  .stApp:has(.sa-auth-page-marker) .stTabs [data-baseweb="tab"] {
    color: #3d6b45;
    font-weight: 600;
    padding-bottom: 0.55rem;
    flex: 0 0 auto !important;
  }
  .stApp:has(.sa-auth-page-marker) .stTabs [data-baseweb="tab"]:last-child {
    margin-left: auto;
  }
  .stApp:has(.sa-auth-page-marker) .stTabs [aria-selected="true"] {
    border-bottom: 3px solid #1b6e3f;
    color: #0d4a26;
  }
  .stApp:has(.sa-auth-page-marker) div[data-testid="stRadio"] > div {
    display: flex !important;
    justify-content: space-between !important;
    width: 100% !important;
    gap: 0.5rem;
    border-bottom: 2px solid #b8dcc0;
    padding-bottom: 0.55rem;
    margin-bottom: 0.25rem;
  }
  .stApp:has(.sa-auth-page-marker) div[data-testid="stRadio"] label {
    color: #3d6b45 !important;
    font-weight: 600 !important;
    background: transparent !important;
    border: none !important;
    padding: 0.25rem 0 !important;
  }
  .stApp:has(.sa-auth-page-marker) div[data-testid="stRadio"] label[data-checked="true"] {
    color: #0d4a26 !important;
    border-bottom: 3px solid #1b6e3f !important;
    border-radius: 0 !important;
  }
  .sa-auth-footer-note {
    text-align: center;
    color: #5a7a62;
    font-size: 0.78rem;
    margin-top: 1rem;
    padding-top: 0.75rem;
    border-top: 1px dashed #b8dcc0;
  }
  /* ——— Application agricole (hors auth) ——— */
  .stApp:not(:has(.sa-auth-page-marker)) {
    background: linear-gradient(180deg, #e4ece6 0%, #f2f6f2 45%, #eef3ee 100%) !important;
  }
  .stApp:not(:has(.sa-auth-page-marker)) section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #f3faf4 0%, #dfece2 100%) !important;
    border-right: 1px solid #b5cfba !important;
  }
  .stApp:not(:has(.sa-auth-page-marker)) section[data-testid="stSidebar"] h1,
  .stApp:not(:has(.sa-auth-page-marker)) section[data-testid="stSidebar"] h2,
  .stApp:not(:has(.sa-auth-page-marker)) section[data-testid="stSidebar"] h3 {
    color: #0d4a26 !important;
  }
  .stApp:not(:has(.sa-auth-page-marker)) .stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #1b6e3f, #2d8f5a) !important;
    border: none !important;
    color: #fff !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
  }
  .stApp:not(:has(.sa-auth-page-marker)) div[data-testid="stMetric"] {
    background: #ffffffcc;
    border: 1px solid #d4e5d8;
    border-radius: 12px;
    padding: 0.65rem 0.85rem;
    box-shadow: 0 2px 10px rgba(13, 74, 38, 0.06);
  }
  /* ——— Dashboard analytics ——— */
  .sa-dash-marker { display: none; }
  .sa-dash-report-header {
    background: linear-gradient(125deg, #142e1c 0%, #1b4d2e 55%, #236b40 100%);
    color: #fff;
    padding: 1rem 1.35rem;
    border-radius: 10px;
    margin-bottom: 1rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
    box-shadow: 0 6px 22px rgba(13, 74, 38, 0.22);
  }
  .sa-dash-report-header strong {
    font-size: 1.05rem;
    letter-spacing: 0.06em;
  }
  .sa-dash-report-meta {
    font-size: 0.82rem;
    opacity: 0.9;
  }
  .sa-dash-kpi {
    background: #fff;
    border-radius: 10px;
    padding: 0.85rem 1rem 0.35rem 1rem;
    border: 1px solid #dce9df;
    box-shadow: 0 4px 16px rgba(20, 46, 28, 0.08);
    min-height: 118px;
  }
  .sa-dash-kpi-label {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: #5a7a62;
    text-transform: uppercase;
  }
  .sa-dash-kpi-value {
    font-size: 1.65rem;
    font-weight: 800;
    color: #0d4a26;
    margin: 0.2rem 0;
    line-height: 1.1;
  }
  .sa-dash-kpi-trend {
    font-size: 0.75rem;
    font-weight: 600;
  }
  .sa-dash-kpi-trend.up { color: #1b6e3f; }
  .sa-dash-kpi-trend.down { color: #b85c38; }
  .sa-dash-kpi-trend.neutral { color: #7a8f7e; }
  .sa-dash-card {
    background: #fff;
    border: 1px solid #dce9df;
    border-radius: 12px;
    padding: 1rem 1.1rem 0.5rem 1.1rem;
    box-shadow: 0 4px 18px rgba(20, 46, 28, 0.07);
    margin-bottom: 0.75rem;
  }
  .sa-dash-card-title {
    font-size: 0.72rem;
    font-weight: 800;
    letter-spacing: 0.07em;
    color: #3d6b45;
    text-transform: uppercase;
    margin-bottom: 0.35rem;
  }
  .sa-dash-status {
    display: inline-block;
    padding: 0.2rem 0.55rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    margin-bottom: 0.65rem;
  }
  .sa-dash-status.live { background: #d4edda; color: #155724; }
  .sa-dash-status.hist { background: #fff3cd; color: #856404; }
  .sa-dash-status.off { background: #e9ecef; color: #495057; }
  /* ——— Composer mes services (spokes) ——— */
  .sa-compose-section-title {
    color: #1b5e3a;
    font-weight: 800;
    font-size: 1rem;
    letter-spacing: 0.05em;
    margin: 0.75rem 0 1rem 0;
    padding-bottom: 0.4rem;
    border-bottom: 3px solid #1b6e3f;
  }
  .sa-spoke-card {
    background: #fff;
    border: 1px solid #b8cfbc;
    border-radius: 10px;
    overflow: hidden;
    margin-bottom: 0.25rem;
    box-shadow: 0 6px 18px rgba(13, 74, 38, 0.1);
    min-height: 140px;
  }
  .sa-spoke-card-bar {
    height: 10px;
    background: linear-gradient(90deg, #142e1c 0%, #1b6e3f 100%);
  }
  .sa-spoke-card-body {
    padding: 0.85rem 1rem 0.65rem 1rem;
    text-align: center;
  }
  .sa-spoke-icon {
    font-size: 2.5rem;
    margin: 0.35rem 0 0.5rem 0;
    line-height: 1;
  }
  .sa-spoke-title {
    color: #1b5e3a;
    font-weight: 800;
    font-size: 0.92rem;
    margin-bottom: 0.3rem;
  }
  .sa-spoke-desc {
    color: #5a6b5e;
    font-size: 0.76rem;
    line-height: 1.35;
    min-height: 2.2rem;
  }
  div[data-testid="column"]:has(.sa-spoke-card-marker) {
    background: transparent;
  }
  div[data-testid="column"]:has(.sa-spoke-active-marker) {
    border: 2px solid #2d8f5a;
    border-radius: 14px;
    padding: 0.65rem 0.75rem 0.85rem 0.75rem;
    background: linear-gradient(180deg, #f6fbf7 0%, #ffffff 100%);
    box-shadow: 0 6px 20px rgba(13, 74, 38, 0.14);
  }
  .sa-spoke-active-marker { display: none; }
  /* ——— Mon réseau / messagerie ——— */
  .sa-net-thread {
    max-height: 420px;
    overflow-y: auto;
    padding: 0.75rem;
    background: #f8fbf9;
    border-radius: 12px;
    border: 1px solid #dde8e0;
    margin-bottom: 0.75rem;
  }
  .sa-net-bubble {
    max-width: 78%;
    padding: 0.55rem 0.85rem;
    border-radius: 14px;
    margin: 0.35rem 0;
    font-size: 0.92rem;
    line-height: 1.4;
  }
  .sa-net-bubble-sent {
    background: linear-gradient(135deg, #1b6e3f, #2d8f5a);
    color: #fff;
    margin-left: auto;
    border-bottom-right-radius: 4px;
  }
  .sa-net-bubble-received {
    background: #fff;
    color: #1a241c;
    border: 1px solid #dde8e0;
    border-bottom-left-radius: 4px;
  }
  .sa-net-bubble-meta {
    font-size: 0.72rem;
    opacity: 0.78;
    margin-top: 0.2rem;
  }
  .sa-net-presence {
    display: inline-block;
    padding: 0.12rem 0.5rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
  }
  .sa-net-call-banner {
    background: linear-gradient(90deg, #1b6e3f, #2d8f5a);
    color: #fff;
    padding: 0.85rem 1rem;
    border-radius: 12px;
    margin-bottom: 0.75rem;
    text-align: center;
  }
  .sa-nav-badge {
    display: inline-block;
    min-width: 1.15rem;
    padding: 0.05rem 0.4rem;
    margin-left: 0.35rem;
    border-radius: 999px;
    background: #d32f2f;
    color: #fff;
    font-size: 0.72rem;
    font-weight: 700;
    line-height: 1.2;
    vertical-align: middle;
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
  <p>Services agricoles composables, données souveraines</p>
</div>
        """,
        unsafe_allow_html=True,
    )


def _sidebar_menu_label(key: str, label: str, user: Optional[Dict[str, Any]]) -> str:
    if key == "network" and user:
        network.init_network_db()
        unread = network.count_unread_messages(int(user["id"]))
        if unread > 0:
            n = "9+" if unread > 9 else str(unread)
            return f"{label}  🔴 {n}"
    return label


def sidebar_app(user: Dict[str, Any] | None = None) -> None:
    with st.sidebar:
        st.markdown("### SmartAgri")
        if user:
            role_label = auth.ROLE_LABELS.get(user["role"], user["role"])
            st.caption(f"**{user['display_name']}** · {role_label}")
            if user.get("entity"):
                st.caption(str(user["entity"]))
            if st.button("Se déconnecter", key="auth_logout", use_container_width=True):
                if user.get("role") == "agriculteur":
                    userware.reset_compose_preferences()
                    _reset_consent_widget_state()
                st.session_state.auth_user = None
                st.rerun()
            st.divider()

        menu_items = (
            PARTNER_SIDEBAR_MENU
            if user and user.get("role") == "partenaire"
            else SIDEBAR_MENU
        )
        st.markdown("**Menu**")
        active = st.session_state.get("app_section", "compose")
        for key, label in menu_items:
            display_label = _sidebar_menu_label(key, label, user)
            if st.button(
                display_label,
                key=f"nav_{key}",
                use_container_width=True,
                type="primary" if active == key else "secondary",
            ):
                st.session_state.app_section = key
                st.rerun()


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


def _userware_blocked_banner(module_id: str) -> bool:
    ready, missing = userware.module_ready(module_id)
    if ready:
        return False
    module_label = userware.MODULES.get(module_id, {}).get("label", module_id)
    if missing == ["Service désactivé"]:
        st.warning(f"Le service **{module_label}** est désactivé.")
    else:
        st.warning(
            f"Le service **{module_label}** est limité. "
            f"Partages manquants : {' ; '.join(missing)}."
        )
    st.info(
        "Activez le service et autorisez les partages nécessaires dans "
        "**Composer mes services**."
    )
    return True


def _scope_badge_html(scope: str) -> str:
    colors = {
        "local": ("#1b5e20", "#e8f5e9"),
        "internet": ("#0d47a1", "#e3f2fd"),
        "partner": ("#4a148c", "#f3e5f5"),
    }
    color, bg = colors.get(scope, ("#37474f", "#eceff1"))
    label = userware.SCOPE_LABELS.get(scope, scope)
    return (
        f'<span style="display:inline-block;padding:0.1rem 0.45rem;border-radius:0.35rem;'
        f'font-size:0.72rem;font-weight:600;color:{color};background:{bg};'
        f'border:1px solid {color}33;">{label}</span>'
    )


def _render_consent_flow_row(flow: Dict[str, Any], *, disabled: bool = False) -> None:
    fid = str(flow["flow_id"])
    key = f"consent_{fid}"
    if key not in st.session_state:
        st.session_state[key] = userware.has_consent(fid)
    required = flow.get("required", False)
    req_badge = "Nécessaire" if required else "Optionnel"
    toggle_label = f"Partager : {flow.get('data_plain', flow.get('label', fid))}"
    col_toggle, col_meta = st.columns([1.2, 2.8])
    with col_toggle:
        granted = st.toggle(toggle_label, key=key, disabled=disabled)
        db_granted = userware.has_consent(fid)
        if not disabled and granted != db_granted:
            userware.set_consent(fid, granted)
            st.rerun()
    with col_meta:
        st.markdown(
            f"{_scope_badge_html(str(flow.get('scope', 'internet')))} "
            f"<span style='font-size:0.8rem;color:#5a6b5e;'>{req_badge}</span>",
            unsafe_allow_html=True,
        )
        st.caption(
            f"→ {flow.get('recipient_plain', '—')} · {flow.get('sharing_plain', '')}"
        )
        with st.expander("Détail technique & RGPD", expanded=False):
            st.markdown(
                f"- **Identifiant technique :** `{fid}`\n"
                f"- **Destinataire technique :** {flow.get('recipient', '—')}\n"
                f"- **Données :** {flow.get('data_fields', '—')}\n"
                f"- **Finalité :** {flow.get('purpose', '—')}\n"
                f"- **Base légale :** {flow.get('legal_basis', '—')}\n"
                f"- **Conservation :** {flow.get('retention', '—')}"
            )


def _render_compose_spoke_header(module_id: str) -> None:
    card = _COMPOSE_CARD_META[module_id]
    label = SERVICE_LABELS.get(module_id, card["title"])
    st.markdown(
        f"""
<div class="sa-spoke-card-marker"></div>
<div class="sa-spoke-card">
  <div class="sa-spoke-card-bar"></div>
  <div class="sa-spoke-card-body">
    <div class="sa-spoke-icon">{card["icon"]}</div>
    <div class="sa-spoke-title">{label}</div>
    <div class="sa-spoke-desc">{card["subtitle"]}</div>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )


def _render_compose_share_option(flow: Dict[str, Any], *, disabled: bool = False) -> None:
    fid = str(flow["flow_id"])
    key = f"consent_{fid}"
    if key not in st.session_state:
        st.session_state[key] = userware.has_consent(fid)
    label = str(flow.get("data_plain") or flow.get("label") or fid)
    checked = st.checkbox(label, key=key, disabled=disabled)
    db_granted = userware.has_consent(fid)
    if not disabled and checked != db_granted:
        userware.set_consent(fid, checked)
        st.rerun()
    st.caption(f"→ {flow.get('recipient_plain', '—')}")


def _render_compose_service_block(module_id: str) -> None:
    flows = userware.flows_grouped_by_module().get(module_id, [])
    enabled = userware.is_module_enabled(module_id)

    if enabled:
        st.markdown('<div class="sa-spoke-active-marker"></div>', unsafe_allow_html=True)

    _render_compose_spoke_header(module_id)

    use_service = st.checkbox(
        "Activer ce service",
        value=enabled,
        key=f"mod_{module_id}",
    )
    if use_service != enabled:
        userware.set_module_enabled(module_id, use_service)
        if not use_service:
            _reset_consent_widget_state(module_id)
        st.rerun()

    if use_service:
        st.markdown("**Données à partager :**")
        for flow in flows:
            _render_compose_share_option(flow, disabled=False)
        if st.button(
            "Tout autoriser",
            key=f"grant_module_{module_id}",
            use_container_width=True,
        ):
            userware.set_module_consents(module_id, True)
            _reset_consent_widget_state(module_id)
            st.rerun()


def _render_consent_service_section(module_id: str) -> None:
    meta = userware.MODULES[module_id]
    flows = userware.flows_grouped_by_module().get(module_id, [])
    enabled = userware.is_module_enabled(module_id)
    label = SERVICE_LABELS.get(module_id, meta["label"])

    with st.expander(label, expanded=False):
        st.markdown(f"**{meta['description']}**")
        use_service = st.toggle(
            "Utiliser ce service",
            value=enabled,
            key=f"mod_{module_id}",
        )
        if use_service != enabled:
            userware.set_module_enabled(module_id, use_service)
            if not use_service:
                _reset_consent_widget_state(module_id)
            st.rerun()

        ready, missing = userware.module_ready(module_id)
        if use_service and not ready:
            st.warning(f"Partages manquants : {' ; '.join(missing)}")

        st.markdown("**Quelles données partager pour ce service ?**")
        for flow in flows:
            _render_consent_flow_row(flow, disabled=not use_service)

        if st.button(
            f"Autoriser tout pour {label}",
            key=f"grant_module_{module_id}",
            disabled=not use_service,
        ):
            userware.set_module_consents(module_id, True)
            _reset_consent_widget_state(module_id)
            st.rerun()


def _render_consent_summary_bar(module_ids: Optional[tuple[str, ...]] = None) -> None:
    summary = userware.consent_summary(module_ids, only_effective=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Services actifs", f"{summary['active_modules']} / {summary['total_modules']}")
    c2.metric("Partages autorisés", summary["granted"])
    c3.metric("Partages refusés", summary["denied"])


def _render_data_overview() -> None:
    st.markdown("#### Mes données — qui y a accès ?")
    st.caption(
        "Vue par type de donnée : voyez quels services utilisent chaque information "
        "et si le partage est autorisé."
    )
    grouped = userware.flows_grouped_by_data_type()
    for dtype, flows in grouped.items():
        dtype_label = userware.DATA_TYPES.get(dtype, dtype)
        with st.container(border=True):
            st.markdown(f"**{dtype_label}**")
            for flow in flows:
                fid = str(flow["flow_id"])
                module_id = str(flow.get("module", ""))
                module_label = userware.MODULES.get(module_id, {}).get("label", module_id)
                granted = userware.has_consent(fid)
                status_icon = "✅" if granted else "⛔"
                st.markdown(
                    f"{status_icon} **{module_label}** — "
                    f"{flow.get('sharing_plain', flow.get('label', ''))} "
                    f"({flow.get('recipient_plain', '—')})"
                )
            st.caption(
                "Modifiez les partages dans les sections par service ci-dessus."
            )


def _render_mes_choix_tab() -> None:
    _render_consent_summary_bar(_COMPOSE_MODULE_IDS)
    bc1, bc2 = st.columns(2)
    with bc1:
        if st.button("Tout accorder", key="uw_grant_all", use_container_width=True):
            for mid in _COMPOSE_MODULE_IDS:
                userware.set_module_enabled(mid, True)
            _apply_all_consents(True)
            st.success("Tous les services activés et partages autorisés.")
            st.rerun()
    with bc2:
        if st.button("Tout refuser", key="uw_revoke_all", use_container_width=True):
            _apply_all_consents(False)
            st.success("Tous les partages sont refusés.")
            st.rerun()

    row1_col1, row1_col2 = st.columns(2)
    row2_col1, row2_col2 = st.columns(2)
    grid_cols = (row1_col1, row1_col2, row2_col1, row2_col2)
    for col, module_id in zip(grid_cols, _COMPOSE_MODULE_IDS):
        with col:
            _render_compose_service_block(module_id)


def _reset_consent_widget_state(module_id: Optional[str] = None) -> None:
    """Réinitialise les toggles Streamlit pour qu'ils reflètent la base après action groupée."""
    if module_id:
        flows = userware.flows_grouped_by_module().get(module_id, [])
    else:
        flows = userware.DATA_FLOW_CATALOG
    for flow in flows:
        st.session_state.pop(f"consent_{flow['flow_id']}", None)


def _apply_all_consents(granted: bool) -> None:
    userware.set_all_consents(granted)
    _reset_consent_widget_state()


def render_userware_wizard() -> None:
    userware.init_userware_db()
    if userware.is_wizard_done():
        return
    with st.container(border=True):
        st.markdown("### Userware — échanges en pleine conscience")
        st.write(
            "Avant d'utiliser SmartAgri, choisissez comment vos données (localisation, capteurs, services) "
            "peuvent être utilisées. Vous pourrez affiner **service par service** dans l'onglet Userware."
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            if st.button("Tout accepter (démo)", type="primary", key="uw_accept_all"):
                _apply_all_consents(True)
                userware.mark_wizard_done()
                st.rerun()
        with c2:
            if st.button("Tout refuser", key="uw_deny_all"):
                _apply_all_consents(False)
                userware.mark_wizard_done()
                st.rerun()
        with c3:
            if st.button("Configurer manuellement", key="uw_manual"):
                userware.mark_wizard_done()
                st.rerun()


def page_compose_services() -> None:
    st.subheader("Composer mes services")
    st.caption(
        "Composez votre plateforme en 4 blocs : activez un service et choisissez "
        "les données que vous acceptez de partager."
    )
    _render_mes_choix_tab()


def page_consult_services() -> None:
    st.subheader("Mes services")
    st.caption(
        f"{SERVICE_LABELS['meteo']}, {SERVICE_LABELS['sol'].lower()}, "
        f"{SERVICE_LABELS['eau'].lower()} et {SERVICE_LABELS['ia'].lower()}."
    )
    service_tabs = st.tabs(list(SERVICE_LABELS.values()))
    with service_tabs[0]:
        page_meteo()
    with service_tabs[1]:
        page_sol()
    with service_tabs[2]:
        page_eau()
    with service_tabs[3]:
        page_ia()


def page_governance() -> None:
    st.subheader("Gouvernance et droits")
    st.caption(
        "Transparence des flux, partage avec les partenaires, journal d'audit et droits RGPD."
    )
    gov_tabs = st.tabs(
        ["Partage partenaires", "Journal", "Droits RGPD"]
    )
    with gov_tabs[0]:
        user = st.session_state.get("auth_user")
        if user and user.get("role") == "agriculteur":
            _render_partner_share_section(int(user["id"]))
        else:
            st.warning("Réservé aux comptes agriculteur.")
    with gov_tabs[1]:
        st.markdown("#### Journal des échanges")
        mod_filter = st.selectbox(
            "Filtrer par module",
            ["Tous"] + list(userware.MODULES.keys()),
            key="audit_filter",
        )
        logs = userware.get_audit_log(
            limit=80,
            module=None if mod_filter == "Tous" else mod_filter,
        )
        if logs:
            df = pd.DataFrame(logs)[
                ["recorded_at", "flow_id", "module", "recipient", "status", "payload_summary"]
            ]
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("Aucun échange enregistré pour l'instant.")
    with gov_tabs[2]:
        st.markdown("#### Vos droits")
        st.download_button(
            "Exporter mon dossier (JSON — portabilité)",
            data=userware.export_rgpd_json(),
            file_name="smartagri_userware_export.json",
            mime="application/json",
        )
        if st.button("Révoquer tous les consentements", key="uw_withdraw"):
            userware.revoke_all_consents()
            _reset_consent_widget_state()
            st.success("Tous les consentements ont été révoqués.")
            st.rerun()
        if st.button("Effacer données locales (capteurs + journal)", key="uw_erase_gov"):
            results = userware.erase_local_user_data()
            for k, v in results.items():
                st.write(f"**{k}** : {v}")
            for key in ("meteo_place", "meteo_geo_status", "meteo_geo_attempt"):
                st.session_state.pop(key, None)
            st.success("Données locales effacées.")
        st.caption(f"Base Userware : `{userware.DB_PATH}`")


def page_dashboard() -> None:
    page_accueil()


def page_userware() -> None:
    userware.init_userware_db()
    st.subheader("Userware — Mes données")
    st.caption(
        "Assistant de gestion de diffusion : catalogue des flux, consentements, composition de service, "
        "journal d'audit et droits RGPD."
    )

    uw_tabs = st.tabs(
        ["Comprendre", "Mes choix", "Partage partenaires", "Journal", "Droits RGPD"]
    )

    with uw_tabs[0]:
        st.markdown("#### Pourquoi le Userware ?")
        st.write(
            "Les services numériques collectent souvent des données **sans implication directe** de l'utilisateur. "
            "Le Userware replace l'agriculteur au centre : **voir**, **choisir**, **composer** et **révoquer**."
        )
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Sans Userware**")
            st.markdown(
                "- GPS et IP sans choix explicite\n"
                "- Envoi automatique vers des services en ligne\n"
                "- Capteurs écrits en base sans traçabilité\n"
                "- Contrôle délégué au fournisseur"
            )
        with c2:
            st.markdown("**Avec Userware**")
            st.markdown(
                "- Choix **par service** et par donnée partagée\n"
                "- Activation ou désactivation de chaque service\n"
                "- **Journal** de chaque échange (autorisé / bloqué)\n"
                "- Export et effacement des données locales"
            )
        st.caption("Références : RGPD art. 5 (finalité, minimisation), art. 6-7 (consentement), art. 20 (portabilité).")

    with uw_tabs[1]:
        _render_mes_choix_tab()

    with uw_tabs[2]:
        user = st.session_state.get("auth_user")
        if user and user.get("role") == "agriculteur":
            _render_partner_share_section(int(user["id"]))
        else:
            st.warning("Réservé aux comptes agriculteur.")

    with uw_tabs[3]:
        st.markdown("#### Journal des échanges")
        mod_filter = st.selectbox(
            "Filtrer par module",
            ["Tous"] + list(userware.MODULES.keys()),
            key="audit_filter",
        )
        logs = userware.get_audit_log(
            limit=80,
            module=None if mod_filter == "Tous" else mod_filter,
        )
        if logs:
            df = pd.DataFrame(logs)[
                ["recorded_at", "flow_id", "module", "recipient", "status", "payload_summary"]
            ]
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("Aucun échange enregistré pour l'instant.")

    with uw_tabs[4]:
        st.markdown("#### Vos droits")
        st.download_button(
            "Exporter mon dossier (JSON — portabilité)",
            data=userware.export_rgpd_json(),
            file_name="smartagri_userware_export.json",
            mime="application/json",
        )
        if st.button("Révoquer tous les consentements", key="uw_withdraw"):
            userware.revoke_all_consents()
            _reset_consent_widget_state()
            st.success("Tous les consentements sont révoqués.")
            st.rerun()
        if st.button("Effacer données locales (capteurs + journal)", key="uw_erase"):
            results = userware.erase_local_user_data()
            for k, v in results.items():
                st.write(f"**{k}** : {v}")
            for key in ("meteo_place", "meteo_geo_status", "meteo_geo_attempt"):
                st.session_state.pop(key, None)
            st.success("Données locales effacées.")
        st.caption(f"Base Userware : `{userware.DB_PATH}`")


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
    if _userware_blocked_banner("sol"):
        return
    soil_sensor.ensure_demo_sensor(sensor_id)
    if ingest:
        if not userware.check_and_log("sensor_soil_local", "sol", f"sensor={sensor_id}"):
            st.warning("Ingestion capteur bloquée — consentement requis (Userware).")
            ingest = False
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
    if _userware_blocked_banner("sol"):
        return
    st.subheader(SERVICE_LABELS["sol"])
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


_DASHBOARD_MODULES = ("meteo", "sol", "eau", "ia")

_AGRI_CHART_COLORS = [
    "#1b6e3f",
    "#3d9970",
    "#7cb342",
    "#8d6e63",
    "#4a9b8e",
    "#c9a227",
    "#5d8f4a",
    "#a67c52",
]

_PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}


def _hex_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def _plotly_axes_style() -> Dict[str, Any]:
    return dict(
        gridcolor="#e4ede6",
        linecolor="#c8dcc8",
        zerolinecolor="#d8e8dc",
        tickfont=dict(color="#5a6b5e", size=11),
    )


def _plotly_base_layout(height: int = 300, title: str = "") -> Dict[str, Any]:
    layout: Dict[str, Any] = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Segoe UI, Arial, sans-serif", color="#2c3e34", size=12),
        margin=dict(l=12, r=12, t=36 if title else 12, b=12),
        height=height,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=_plotly_axes_style(),
        yaxis=_plotly_axes_style(),
    )
    if title:
        layout["title"] = dict(text=title, font=dict(size=13, color="#1a331e"), x=0)
    return layout


def _series_delta_pct(series: pd.Series) -> tuple[Optional[float], str]:
    if len(series) < 2:
        return None, "neutral"
    prev = float(series.iloc[-2])
    last = float(series.iloc[-1])
    if prev == 0:
        return None, "neutral"
    pct = ((last - prev) / abs(prev)) * 100.0
    trend = "up" if pct >= 0 else "down"
    return pct, trend


def _plotly_sparkline(series: pd.Series, color: str) -> go.Figure:
    y = series.astype(float).values
    x = list(range(len(y)))
    fig = go.Figure(
        go.Scatter(
            x=x,
            y=y,
            mode="lines",
            line=dict(color=color, width=2.5),
            fill="tozeroy",
            fillcolor=_hex_rgba(color, 0.22),
        )
    )
    layout = _plotly_base_layout(height=72)
    layout.update(
        showlegend=False,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        margin=dict(l=0, r=0, t=0, b=0),
    )
    fig.update_layout(**layout)
    return fig


def _plotly_line_chart(
    df: pd.DataFrame,
    colors: Optional[List[str]] = None,
    title: str = "",
    height: int = 280,
) -> go.Figure:
    palette = colors or _AGRI_CHART_COLORS
    fig = go.Figure()
    for i, col in enumerate(df.columns):
        color = palette[i % len(palette)]
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df[col],
                name=str(col),
                mode="lines",
                line=dict(color=color, width=2.5),
                fill="tozeroy" if i == 0 else None,
                fillcolor=_hex_rgba(color, 0.15) if i == 0 else None,
            )
        )
    fig.update_layout(**_plotly_base_layout(height=height, title=title))
    return fig


def _plotly_area_chart(
    df: pd.DataFrame,
    colors: Optional[List[str]] = None,
    title: str = "",
    height: int = 280,
) -> go.Figure:
    palette = colors or _AGRI_CHART_COLORS
    fig = go.Figure()
    for i, col in enumerate(df.columns):
        color = palette[i % len(palette)]
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df[col],
                name=str(col),
                mode="lines",
                stackgroup="one",
                line=dict(width=1.5, color=color),
                fillcolor=_hex_rgba(color, 0.55),
            )
        )
    fig.update_layout(**_plotly_base_layout(height=height, title=title))
    return fig


def _plotly_bar_chart(
    df: pd.DataFrame,
    title: str = "",
    height: int = 280,
    horizontal: bool = False,
) -> go.Figure:
    fig = go.Figure()
    for i, col in enumerate(df.columns):
        color = _AGRI_CHART_COLORS[i % len(_AGRI_CHART_COLORS)]
        if horizontal:
            fig.add_trace(
                go.Bar(
                    y=[str(x) for x in df.index],
                    x=df[col],
                    name=str(col),
                    marker=dict(color=color, line=dict(width=0)),
                    orientation="h",
                )
            )
        else:
            fig.add_trace(
                go.Bar(
                    x=df.index,
                    y=df[col],
                    name=str(col),
                    marker=dict(color=color, line=dict(width=0)),
                )
            )
    fig.update_layout(**_plotly_base_layout(height=height, title=title))
    return fig


def _plotly_donut(
    labels: List[str],
    values: List[float],
    title: str = "",
    height: int = 260,
) -> go.Figure:
    colors = _AGRI_CHART_COLORS[: len(labels)]
    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.58,
            marker=dict(colors=colors, line=dict(color="#fff", width=2)),
            textinfo="percent+label",
            textfont=dict(size=11, color="#2c3e34"),
        )
    )
    fig.update_layout(**_plotly_base_layout(height=height, title=title))
    return fig


def _dash_kpi_card_html(
    label: str,
    value: str,
    delta_pct: Optional[float],
    trend: str,
) -> str:
    if delta_pct is None:
        trend_html = '<div class="sa-dash-kpi-trend neutral">— pas assez de relevés</div>'
    else:
        arrow = "▲" if trend == "up" else "▼"
        trend_html = (
            f'<div class="sa-dash-kpi-trend {trend}">{arrow} {abs(delta_pct):.1f}% '
            f"vs relevé précédent</div>"
        )
    return f"""
<div class="sa-dash-kpi">
  <div class="sa-dash-kpi-label">{label}</div>
  <div class="sa-dash-kpi-value">{value}</div>
  {trend_html}
</div>
"""


def _dash_status_badge(live: bool, last_ts: Optional[str]) -> str:
    if live:
        return '<span class="sa-dash-status live">● Connecté</span>'
    if last_ts:
        return '<span class="sa-dash-status hist">● Historique</span>'
    return '<span class="sa-dash-status off">● En attente</span>'


def _plotly_chart(fig: go.Figure) -> None:
    st.plotly_chart(fig, use_container_width=True, config=_PLOTLY_CONFIG)


def _dashboard_composed_modules(shared_modules: Optional[Dict[str, bool]]) -> List[str]:
    """Services affichés : composés par l'agriculteur ou partagés avec le partenaire."""
    userware.init_userware_db()
    if shared_modules is not None:
        return [m for m in _DASHBOARD_MODULES if shared_modules.get(m)]
    return [m for m in _DASHBOARD_MODULES if userware.is_module_enabled(m)]


def _dashboard_module_live(module_id: str) -> bool:
    """IoT / flux autorisés et service prêt (consentements accordés)."""
    userware.init_userware_db()
    ready, _ = userware.module_ready(module_id)
    return ready


def _format_dashboard_ts(iso_ts: Optional[str]) -> str:
    if not iso_ts:
        return "—"
    try:
        return pd.to_datetime(iso_ts, utc=True).strftime("%d/%m/%Y %H:%M")
    except Exception:
        return str(iso_ts)


def _dashboard_latest_ts(*row_lists: List[Dict[str, Any]]) -> Optional[str]:
    times: List[str] = []
    for rows in row_lists:
        for row in rows or []:
            ts = row.get("recorded_at")
            if ts:
                times.append(str(ts))
    return max(times) if times else None


def _dashboard_history_df(
    rows: List[Dict[str, Any]], value_cols: List[str]
) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).copy()
    df["recorded_at"] = pd.to_datetime(df["recorded_at"], utc=True)
    df = df.sort_values("recorded_at").drop_duplicates(subset=["recorded_at"], keep="last")
    out = df.set_index("recorded_at")[value_cols]
    return out[~out.index.duplicated(keep="last")]


def _status_label_fr(status: str) -> str:
    return STATUS_FR.get(status, status.replace("_", " ").capitalize())


def _render_ecosystem_dashboard(
    *,
    heading: str = "Tableau de bord",
    caption: str,
    shared_modules: Optional[Dict[str, bool]] = None,
    farmer_name: Optional[str] = None,
    show_governance: bool = False,
) -> None:
    st.markdown('<div class="sa-dash-marker"></div>', unsafe_allow_html=True)

    userware.init_userware_db()
    soil_sensor.init_soil_db()
    irrigation_sensor.init_irrigation_db()

    composed = _dashboard_composed_modules(shared_modules)
    if not composed:
        st.markdown(
            f"""
<div class="sa-dash-report-header">
  <strong>🌾 RAPPORT ÉCOSYSTÈME</strong>
  <span class="sa-dash-report-meta">{heading}</span>
</div>
            """,
            unsafe_allow_html=True,
        )
        if shared_modules is not None:
            st.info("Aucune donnée partagée pour le moment.")
        else:
            st.info(
                "Aucun service composé. Activez vos services dans **Composer mes services** "
                "pour alimenter ce tableau de bord analytique."
            )
        return

    parcel_id = irrigation_sensor.DEFAULT_PARCEL_ID
    snap = irrigation_sensor.get_parcel_snapshot(parcel_id) or {}
    settings = snap.get("settings") or {}
    weather_live = snap.get("weather") or {}
    rain_live = snap.get("rain") or {}
    irr_soil_live = snap.get("soil") or {}
    soil_reading_live = soil_sensor.get_latest_reading(soil_sensor.DEFAULT_SENSOR_ID)
    soil_hist = soil_sensor.get_reading_history(soil_sensor.DEFAULT_SENSOR_ID, 24)
    irr_hist = irrigation_sensor.get_reading_history(parcel_id, 24)
    weather_rows = irr_hist.get("weather", [])
    rain_rows = irr_hist.get("rain", [])
    irr_soil_rows = irr_hist.get("soil", [])
    parcel_name = settings.get("parcel_name", "Parcelle principale")
    place = st.session_state.get("meteo_place") or "—"

    def _hist_row(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        return dict(rows[0]) if rows else {}

    meta = f"{farmer_name or '—'} · {parcel_name} · {place}"
    st.markdown(
        f"""
<div class="sa-dash-report-header">
  <strong>🌾 RAPPORT ÉCOSYSTÈME AGRICOLE</strong>
  <span class="sa-dash-report-meta">{meta}</span>
</div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(caption)

    # ——— KPI analytics (style rapport GA) ———
    kpi_items: List[Dict[str, Any]] = []
    if "meteo" in composed:
        wdf = _dashboard_history_df(weather_rows, ["temperature_c"])
        w = weather_live if _dashboard_module_live("meteo") else _hist_row(weather_rows)
        temp_val = f"{w.get('temperature_c', '—')} °C" if w else "—"
        delta, trend = _series_delta_pct(wdf["temperature_c"]) if not wdf.empty else (None, "neutral")
        kpi_items.append({
            "label": "Température air",
            "value": temp_val,
            "delta": delta,
            "trend": trend,
            "spark": wdf["temperature_c"] if not wdf.empty else None,
            "color": _AGRI_CHART_COLORS[0],
        })
    if "sol" in composed:
        sdf = _dashboard_history_df(soil_hist, ["soil_moisture_pct"])
        reading = soil_reading_live if _dashboard_module_live("sol") else _hist_row(soil_hist)
        moist = f"{reading.get('soil_moisture_pct', '—')} %" if reading else "—"
        delta, trend = _series_delta_pct(sdf["soil_moisture_pct"]) if not sdf.empty else (None, "neutral")
        kpi_items.append({
            "label": "Humidité sol",
            "value": moist,
            "delta": delta,
            "trend": trend,
            "spark": sdf["soil_moisture_pct"] if not sdf.empty else None,
            "color": _AGRI_CHART_COLORS[2],
        })
    if "eau" in composed:
        rdf = _dashboard_history_df(rain_rows, ["rain_mm"])
        rain = rain_live if _dashboard_module_live("eau") else _hist_row(rain_rows)
        rain_val = f"{rain.get('rain_mm', '—')} mm" if rain else "—"
        delta, trend = _series_delta_pct(rdf["rain_mm"]) if not rdf.empty else (None, "neutral")
        kpi_items.append({
            "label": "Pluie récente",
            "value": rain_val,
            "delta": delta,
            "trend": trend,
            "spark": rdf["rain_mm"] if not rdf.empty else None,
            "color": _AGRI_CHART_COLORS[4],
        })
    if "ia" in composed:
        last_ia = st.session_state.get("ia_last_result")
        conf = last_ia.get("conf", 0) if last_ia else 0
        ia_label = "—"
        if last_ia and last_ia.get("parsed"):
            ia_label = f"{conf:.0%}"
        kpi_items.append({
            "label": "Confiance diagnostic",
            "value": ia_label,
            "delta": None,
            "trend": "neutral",
            "spark": None,
            "color": _AGRI_CHART_COLORS[5],
        })

    kpi_cols = st.columns(min(len(kpi_items), 4) or 1)
    for i, item in enumerate(kpi_items[:4]):
        with kpi_cols[i]:
            st.markdown(
                _dash_kpi_card_html(item["label"], item["value"], item["delta"], item["trend"]),
                unsafe_allow_html=True,
            )
            if item["spark"] is not None and len(item["spark"]) > 1:
                _plotly_chart(_plotly_sparkline(item["spark"], item["color"]))

    # ——— Panneau principal : tendances ———
    st.markdown("")
    main_l, main_r = st.columns([1.35, 1])
    with main_l:
        if "meteo" in composed:
            live = _dashboard_module_live("meteo")
            last_ts = _dashboard_latest_ts(weather_rows, rain_rows)
            st.markdown(
                f'<div class="sa-dash-card"><div class="sa-dash-card-title">Tendances météo</div>'
                f"{_dash_status_badge(live, last_ts)}</div>",
                unsafe_allow_html=True,
            )
            wdf = _dashboard_history_df(weather_rows, ["temperature_c", "humidity_pct"])
            if wdf.empty:
                st.info("Aucune série météo enregistrée.")
            else:
                chart_df = wdf.rename(columns={
                    "temperature_c": "Température (°C)",
                    "humidity_pct": "Humidité air (%)",
                })
                _plotly_chart(_plotly_area_chart(chart_df, title="Température & humidité"))
        elif "eau" in composed:
            live = _dashboard_module_live("eau")
            last_ts = _dashboard_latest_ts(irr_soil_rows)
            st.markdown(
                f'<div class="sa-dash-card"><div class="sa-dash-card-title">Irrigation — humidité sol</div>'
                f"{_dash_status_badge(live, last_ts)}</div>",
                unsafe_allow_html=True,
            )
            moist_df = _dashboard_history_df(irr_soil_rows, ["soil_moisture_pct"])
            if moist_df.empty:
                st.info("Aucune série d'humidité.")
            else:
                _plotly_chart(
                    _plotly_line_chart(
                        moist_df.rename(columns={"soil_moisture_pct": "Humidité (%)"}),
                        colors=[_AGRI_CHART_COLORS[4]],
                        title="Suivi humidité parcelle",
                    )
                )

    with main_r:
        st.markdown(
            '<div class="sa-dash-card"><div class="sa-dash-card-title">Répartition des relevés</div>',
            unsafe_allow_html=True,
        )
        stack_parts: Dict[str, pd.Series] = {}
        if "meteo" in composed and weather_rows:
            wdf = _dashboard_history_df(weather_rows, ["temperature_c"])
            if not wdf.empty:
                stack_parts["Météo"] = wdf["temperature_c"]
        if "sol" in composed and soil_hist:
            sdf = _dashboard_history_df(soil_hist, ["soil_moisture_pct"])
            if not sdf.empty:
                stack_parts["Sol"] = sdf["soil_moisture_pct"]
        if "eau" in composed and rain_rows:
            rdf = _dashboard_history_df(rain_rows, ["rain_mm"])
            if not rdf.empty:
                stack_parts["Pluie"] = rdf["rain_mm"]
        if stack_parts:
            combined = pd.concat(stack_parts, axis=1, join="outer").fillna(0)
            _plotly_chart(_plotly_bar_chart(combined, title="Volumes par capteur"))
        else:
            st.info("Pas encore de données historiques.")
        st.markdown("</div>", unsafe_allow_html=True)

    # ——— Sections par service ———
    if "sol" in composed:
        live = _dashboard_module_live("sol")
        last_ts = _dashboard_latest_ts(soil_hist)
        st.markdown(
            f'<div class="sa-dash-card"><div class="sa-dash-card-title">{SERVICE_LABELS["sol"]}</div>'
            f"{_dash_status_badge(live, last_ts)}</div>",
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2)
        with c1:
            sdf = _dashboard_history_df(soil_hist, ["soil_moisture_pct", "ph"])
            if sdf.empty:
                st.info("Aucun relevé sol.")
            else:
                _plotly_chart(
                    _plotly_line_chart(
                        sdf.rename(columns={"soil_moisture_pct": "Humidité (%)", "ph": "pH"}),
                        title="Évolution sol",
                    )
                )
        with c2:
            reading = soil_reading_live if live else _hist_row(soil_hist)
            if reading:
                npk_labels = ["Azote (N)", "Phosphore (P)", "Potassium (K)"]
                npk_vals = [
                    float(reading.get("nitrogen_ppm", 0)),
                    float(reading.get("phosphorus_ppm", 0)),
                    float(reading.get("potassium_ppm", 0)),
                ]
                _plotly_chart(
                    _plotly_donut(npk_labels, npk_vals, title="Nutriments NPK (ppm)")
                )
                report = svc.analyze_soil(
                    float(reading.get("soil_moisture_pct", 0)),
                    float(reading.get("nitrogen_ppm", 0)),
                    float(reading.get("phosphorus_ppm", 0)),
                    float(reading.get("potassium_ppm", 0)),
                    float(reading.get("ph", 7)),
                )
                badges = " · ".join(
                    f"**{lbl}** {_status_label_fr(report[key])}"
                    for key, lbl in (
                        ("soil_moisture_status", "Humidité"),
                        ("nitrogen_status", "N"),
                        ("phosphorus_status", "P"),
                        ("potassium_status", "K"),
                        ("ph_status", "pH"),
                    )
                )
                st.caption(badges)

    if "eau" in composed:
        live = _dashboard_module_live("eau")
        last_ts = _dashboard_latest_ts(irr_soil_rows, rain_rows, weather_rows)
        st.markdown(
            f'<div class="sa-dash-card"><div class="sa-dash-card-title">{SERVICE_LABELS["eau"]}</div>'
            f"{_dash_status_badge(live, last_ts)}</div>",
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2)
        with c1:
            moist_df = _dashboard_history_df(irr_soil_rows, ["soil_moisture_pct"])
            rain_df = _dashboard_history_df(rain_rows, ["rain_mm"])
            if not moist_df.empty:
                _plotly_chart(
                    _plotly_line_chart(
                        moist_df.rename(columns={"soil_moisture_pct": "Humidité sol (%)"}),
                        colors=[_AGRI_CHART_COLORS[4]],
                        title="Humidité irrigation",
                    )
                )
            if not rain_df.empty:
                _plotly_chart(
                    _plotly_bar_chart(
                        rain_df.rename(columns={"rain_mm": "Pluie (mm)"}),
                        title="Précipitations",
                    )
                )
        with c2:
            target = settings.get("target_moisture_pct", 35)
            irr_soil = irr_soil_live if live else _hist_row(irr_soil_rows)
            current = irr_soil.get("soil_moisture_pct", "—") if irr_soil else "—"
            m1, m2 = st.columns(2)
            m1.metric("Objectif", f"{target} %")
            m2.metric("Mesuré" if live else "Dernier relevé", f"{current} %")
            weather = weather_live if live else _hist_row(weather_rows)
            if live and weather:
                st.success(svc.irrigation_recommendation(weather))
            elif last_ts:
                st.caption(
                    f"Recommandation indisponible — dernier relevé {_format_dashboard_ts(last_ts)}."
                )
            st.caption(
                f"Stade : {STAGE_FR.get(settings.get('crop_stage', ''), settings.get('crop_stage', '—'))} · "
                f"Méthode : {settings.get('irrigation_method', '—')}"
            )

    if "ia" in composed:
        live = _dashboard_module_live("ia")
        st.markdown(
            f'<div class="sa-dash-card"><div class="sa-dash-card-title">{SERVICE_LABELS["ia"]}</div>'
            f"{_dash_status_badge(live, None)}</div>",
            unsafe_allow_html=True,
        )
        last_ia = st.session_state.get("ia_last_result")
        if last_ia and last_ia.get("parsed"):
            p = last_ia["parsed"]
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"**{p.get('display', '—')}**")
                st.write(f"Confiance : **{last_ia.get('conf', 0):.0%}**")
                if p.get("health"):
                    st.write(f"État : **{p.get('health')}**")
            with c2:
                rows = last_ia.get("rows") or []
                if rows:
                    scores = pd.DataFrame(rows).set_index("Libellé")["Score"]
                    _plotly_chart(
                        _plotly_bar_chart(
                            scores.to_frame("Score"),
                            title="Scores diagnostic",
                            horizontal=True,
                        )
                    )
        elif live:
            st.info("Service actif — analysez une photo dans **Mes services → Santé Cultures**.")
        else:
            st.info("Autorisez le diagnostic local dans **Composer mes services**.")

    if show_governance:
        summary = userware.consent_summary(_COMPOSE_MODULE_IDS, only_effective=True)
        st.markdown(
            '<div class="sa-dash-card"><div class="sa-dash-card-title">Gouvernance & services composés</div>',
            unsafe_allow_html=True,
        )
        g1, g2, g3 = st.columns(3)
        g1.metric("Services actifs", f"{summary['active_modules']}/{summary['total_modules']}")
        g2.metric("Partages OK", summary["granted"])
        g3.metric("Refusés", summary["denied"])
        c1, c2 = st.columns(2)
        with c1:
            active = sum(1 for m in composed if userware.is_module_enabled(m))
            inactive = max(0, len(composed) - active)
            if composed:
                _plotly_chart(
                    _plotly_donut(
                        ["Actifs", "Inactifs"],
                        [active, inactive] if inactive else [active, 0.001],
                        title="Services composés",
                    )
                )
        with c2:
            logs = userware.get_audit_log(limit=40)
            if logs:
                adf = pd.DataFrame(logs)
                counts = adf["status"].value_counts()
                _plotly_chart(
                    _plotly_bar_chart(
                        counts.to_frame("Échanges"),
                        title="Journal des échanges",
                        horizontal=True,
                    )
                )
            else:
                st.info("Journal d'audit vide.")
        st.markdown("</div>", unsafe_allow_html=True)


def page_accueil() -> None:
    user = st.session_state.get("auth_user") or {}
    entity = user.get("entity") or user.get("display_name")
    _render_ecosystem_dashboard(
        heading="Tableau de bord",
        caption=(
            "Rapport analytique de votre écosystème — services composés, capteurs connectés "
            "ou historique des derniers relevés."
        ),
        farmer_name=entity,
        show_governance=True,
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
    if not userware.has_consent("geocoding_osm"):
        return f"{lat:.4f}, {lon:.4f}"
    try:
        loc = svc.reverse_geocode(lat, lon)
    except ConsentRequiredError:
        return f"{lat:.4f}, {lon:.4f}"
    if loc and loc.get("name"):
        return str(loc["name"])
    return f"{lat:.4f}, {lon:.4f}"


def _init_meteo_geo_state() -> None:
    if "meteo_place" not in st.session_state:
        st.session_state.meteo_place = ""
    if "meteo_lat" not in st.session_state:
        st.session_state.meteo_lat = None
    if "meteo_lon" not in st.session_state:
        st.session_state.meteo_lon = None
    if "meteo_geo_attempt" not in st.session_state:
        st.session_state.meteo_geo_attempt = 0
    if "meteo_geo_status" not in st.session_state:
        st.session_state.meteo_geo_status = (
            "pending"
            if userware.has_consent("location_gps") or userware.has_consent("location_ip")
            else "manual"
        )


def _sync_meteo_geo_mode() -> None:
    """Aligne le mode de localisation sur les consentements actuels."""
    _init_meteo_geo_state()
    auto_allowed = userware.has_consent("location_gps") or userware.has_consent("location_ip")
    status = st.session_state.meteo_geo_status
    if not auto_allowed and status in ("pending", "gps", "ip", "failed"):
        st.session_state.meteo_geo_status = "manual"
        st.session_state.meteo_lat = None
        st.session_state.meteo_lon = None
    elif auto_allowed and status == "manual" and not (st.session_state.meteo_place or "").strip():
        st.session_state.meteo_geo_status = "pending"


def _auto_detect_meteo_place() -> None:
    _sync_meteo_geo_mode()
    if st.session_state.meteo_geo_status in ("manual", "failed"):
        return
    if st.session_state.meteo_geo_status != "pending":
        return

    if not userware.has_consent("location_gps"):
        if userware.has_consent("location_ip"):
            ip_loc = svc.get_ip_geolocation()
            if ip_loc:
                st.session_state.meteo_place = ip_loc["name"]
                st.session_state.meteo_lat = ip_loc["lat"]
                st.session_state.meteo_lon = ip_loc["lon"]
                st.session_state.meteo_geo_status = "ip"
            else:
                st.session_state.meteo_geo_status = "failed"
        else:
            st.session_state.meteo_geo_status = "manual"
        return

    geo_key = f"meteo_geolocation_{st.session_state.meteo_geo_attempt}"
    geo = get_geolocation(component_key=geo_key)
    if geo is None:
        return

    if geo.get("error"):
        userware.log_audit("location_gps", "meteo", "", "blocked", str(geo.get("error")))
        if userware.has_consent("location_ip"):
            ip_loc = svc.get_ip_geolocation()
            if ip_loc:
                st.session_state.meteo_place = ip_loc["name"]
                st.session_state.meteo_lat = ip_loc["lat"]
                st.session_state.meteo_lon = ip_loc["lon"]
                st.session_state.meteo_geo_status = "ip"
            else:
                st.session_state.meteo_geo_status = "failed"
        else:
            st.session_state.meteo_geo_status = "failed"
        return

    coords = geo.get("coords") or {}
    lat, lon = coords.get("latitude"), coords.get("longitude")
    if lat is None or lon is None:
        st.session_state.meteo_geo_status = "failed"
        return

    userware.log_audit(
        "location_gps",
        "meteo",
        f"lat={float(lat):.4f}, lon={float(lon):.4f}, acc={coords.get('accuracy')}",
        "allowed",
    )
    st.session_state.meteo_lat = float(lat)
    st.session_state.meteo_lon = float(lon)
    st.session_state.meteo_place = _resolve_meteo_place_from_coords(float(lat), float(lon))
    st.session_state.meteo_geo_status = "gps"
    accuracy = coords.get("accuracy")
    st.session_state.meteo_geo_accuracy = float(accuracy) if accuracy is not None else None


def _meteo_geo_status_caption() -> None:
    status = st.session_state.get("meteo_geo_status")
    if status == "manual":
        if userware.has_consent("geocoding_osm"):
            st.caption(
                "Saisissez un lieu ou une adresse ci-dessous. "
                "La localisation GPS n'est pas autorisée."
            )
        else:
            st.caption(
                "Autorisez le partage de l'adresse saisie dans **Composer mes services** "
                "pour rechercher un lieu."
            )
    elif status == "pending":
        st.caption(
            "Détection automatique de votre position… "
            "(autorisez l’accès à la localisation si le navigateur le demande)"
        )
    elif status == "gps":
        acc = st.session_state.get("meteo_geo_accuracy")
        if acc:
            st.caption(f"Position GPS détectée (précision ~{acc:.0f} m) — le champ reste modifiable.")
        else:
            st.caption("Position GPS détectée — le champ ci-dessous reste modifiable.")
    elif status == "ip":
        st.caption("Position approximative (adresse IP) — précisez le lieu si besoin.")
    elif status == "failed":
        st.caption(
            "Position non détectée — saisissez un lieu manuellement "
            "ou autorisez GPS / position approximative dans **Composer mes services**."
        )


def _resolve_meteo_location(place: str) -> tuple[Optional[Dict[str, Any]], bool]:
    """Résout lat/lon ; le booléen indique si le lieu vient d'une adresse saisie."""
    place = (place or "").strip()
    if not place:
        return None, False

    status = st.session_state.get("meteo_geo_status")
    auto_place = (st.session_state.get("meteo_place") or "").strip()
    lat = st.session_state.get("meteo_lat")
    lon = st.session_state.get("meteo_lon")

    if (
        lat is not None
        and lon is not None
        and place == auto_place
        and status == "gps"
        and userware.has_consent("location_gps")
    ):
        return {"name": place, "lat": float(lat), "lon": float(lon)}, False

    if (
        lat is not None
        and lon is not None
        and place == auto_place
        and status == "ip"
        and userware.has_consent("location_ip")
    ):
        return {"name": place, "lat": float(lat), "lon": float(lon)}, False

    if not userware.has_consent("geocoding_osm"):
        return None, False
    return svc.geocode_place(place), True


def page_meteo() -> None:
    if _userware_blocked_banner("meteo"):
        return
    st.subheader(SERVICE_LABELS["meteo"])
    st.caption(
        "Saisissez une adresse ou utilisez la localisation automatique "
        "selon les partages autorisés dans **Composer mes services**."
    )
    if userware.has_consent("location_gps"):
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
        if userware.has_consent("location_gps"):
            if st.button("📍", help="Actualiser ma position GPS"):
                st.session_state.meteo_geo_status = "pending"
                st.session_state.meteo_geo_attempt = int(st.session_state.meteo_geo_attempt) + 1
                st.rerun()
        elif userware.has_consent("location_ip"):
            if st.button("📍", help="Actualiser ma position approximative (IP)"):
                st.session_state.meteo_geo_status = "pending"
                st.session_state.meteo_geo_attempt = int(st.session_state.meteo_geo_attempt) + 1
                st.rerun()

    if st.button("Obtenir la météo", type="primary"):
        if not (place or "").strip():
            if st.session_state.get("meteo_geo_status") == "manual":
                st.warning("Saisissez un lieu ou une adresse dans le champ ci-dessus.")
            else:
                st.warning("Indiquez un lieu ou attendez la détection automatique de votre position.")
            return
        loc, via_address = _resolve_meteo_location(place)
        if loc is None:
            status = st.session_state.get("meteo_geo_status")
            auto_place = (st.session_state.get("meteo_place") or "").strip()
            used_auto = place == auto_place and status in ("gps", "ip")
            if used_auto:
                st.warning("Coordonnées indisponibles — saisissez un lieu manuellement.")
            elif not userware.has_consent("geocoding_osm"):
                st.warning(
                    "Autorisez « L'adresse ou le nom de lieu que je saisis » "
                    "dans **Composer mes services** pour convertir votre lieu en coordonnées."
                )
            else:
                st.warning("Lieu introuvable — précisez la recherche.")
            return
        if not userware.has_meteo_weather_consent(via_address=via_address):
            st.warning(
                "Autorisez « Les coordonnées de ma parcelle » (service météo en ligne) "
                "dans **Composer mes services**."
            )
            return
        try:
            weather = svc.get_current_weather(loc["lat"], loc["lon"], via_address=via_address)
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
        except ConsentRequiredError as exc:
            st.error(f"Échange bloqué par Userware : {exc}")
            st.info("Accordez le flux concerné dans **Composer mes services**.")
        except Exception as exc:
            st.error(str(exc))


# ——— UI par module ———
@st.fragment(run_every=timedelta(seconds=15))
def _irrigation_sensor_auto_panel(parcel_id: str) -> None:
    _render_irrigation_sensor_snapshot(parcel_id, ingest=True)


def _render_irrigation_sensor_snapshot(parcel_id: str, ingest: bool) -> None:
    if _userware_blocked_banner("eau"):
        return
    irrigation_sensor.ensure_demo_parcel(parcel_id)
    if ingest:
        if not userware.check_and_log(
            "sensor_irrigation_local", "eau", f"parcel={parcel_id}"
        ):
            st.warning("Ingestion capteurs bloquée — consentement requis (Userware).")
            ingest = False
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
    if _userware_blocked_banner("eau"):
        return
    st.subheader(SERVICE_LABELS["eau"])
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


DISEASE_FR = {
    "healthy": "Sain",
    "Early_blight": "Mildiou précoce",
    "Late_blight": "Mildiou tardif",
    "Leaf_Mold": "Moisissure des feuilles",
    "Leaf_scorch": "Brûlure foliaire",
    "Septoria_leaf_spot": "Septoriose",
    "Spider_mites Two-spotted_spider_mite": "Acariens",
    "Target_Spot": "Taches ciblées",
    "Yellow_Leaf_Curl_Virus": "Virus enroulement jaune",
    "Mosaic_virus": "Virus de la mosaïque",
    "Bacterial_spot": "Tache bactérienne",
    "Black_rot": "Pourriture noire",
    "Cedar_apple_rust": "Rouille du cèdre-pommier",
    "Powdery_mildew": "Oïdium",
    "Common_rust": "Rouille commune",
    "Northern_Leaf_Blight": "Brûlure nordique",
    "Gray_leaf_spot": "Tache grise",
    "Haunglongbing_(Citrus_greening)": "Huanglongbing (greening)",
}

CROP_FR = {
    "Apple": "Pomme",
    "Blueberry": "Myrtille",
    "Cherry": "Cerise",
    "Corn": "Maïs",
    "Grape": "Raisin",
    "Orange": "Orange",
    "Peach": "Pêche",
    "Pepper": "Poivron",
    "Potato": "Pomme de terre",
    "Raspberry": "Framboise",
    "Soybean": "Soja",
    "Squash": "Courge",
    "Strawberry": "Fraise",
    "Tomato": "Tomate",
}


def _parse_plant_label(raw: str) -> Dict[str, str]:
    if "___" in raw:
        crop, condition = raw.split("___", 1)
    elif "__" in raw:
        parts = raw.split("__", 1)
        crop, condition = (parts[0], parts[1]) if len(parts) == 2 else (raw, "")
    else:
        crop, condition = raw, ""
    crop_fr = CROP_FR.get(crop, crop.replace("_", " "))
    cond_fr = DISEASE_FR.get(condition, condition.replace("_", " "))
    is_healthy = condition.lower() == "healthy" or "healthy" in raw.lower()
    display = f"{crop_fr} — {cond_fr}" if condition else crop_fr
    return {
        "crop": crop,
        "crop_fr": crop_fr,
        "condition": condition,
        "condition_fr": cond_fr,
        "display": display,
        "is_healthy": is_healthy,
    }


def _ia_confidence_style(conf: float) -> tuple[str, str, str]:
    if conf >= 0.8:
        return "#1b6e3f", "#e8f6ee", "Élevée"
    if conf >= 0.5:
        return "#d68910", "#fef5e7", "Modérée"
    return "#c0392b", "#fdecea", "Faible"


def _run_ia_diagnosis(model_path: str, img: Image.Image) -> Dict[str, Any]:
    if not userware.check_and_log("image_inference_local", "ia", "diagnostic image"):
        raise PermissionError("Diagnostic bloqué — consentement requis (Userware).")
    bundle = load_diagnostic_model(model_path)
    if bundle is None:
        raise FileNotFoundError("Modèle introuvable — vérifiez le chemin.")
    pred = predict_diagnostic(bundle, img, model_path=model_path)
    pred_idx = int(np.argmax(pred))
    conf = float(pred[pred_idx])
    classes: List[str] = []
    if bundle.get("class_names"):
        classes = list(bundle["class_names"])
    if not classes and bundle.get("backend") == "keras":
        classes = get_keras_class_names(_ROOT)
    pred_label = classes[pred_idx] if pred_idx < len(classes) else f"classe_{pred_idx}"
    parsed = _parse_plant_label(pred_label)
    topk = np.argsort(pred)[-5:][::-1]
    rows = []
    for i in topk:
        label = classes[i] if i < len(classes) else f"classe_{int(i)}"
        info = _parse_plant_label(label)
        rows.append(
            {
                "Libellé": info["display"],
                "Score": float(pred[i]),
                "Score %": f"{float(pred[i]):.1%}",
            }
        )
    return {
        "pred_label": pred_label,
        "parsed": parsed,
        "conf": conf,
        "backend": bundle.get("backend", "—"),
        "rows": rows,
        "chart_df": pd.DataFrame(rows).set_index("Libellé")["Score"],
    }


def _ia_page_header() -> None:
    st.markdown(
        f"""
<div class="sa-ia-hero">
  <h3>{SERVICE_LABELS["ia"]}</h3>
  <p>Photo de feuille ou de plante — analyse locale, sans envoi sur Internet.</p>
</div>
        """,
        unsafe_allow_html=True,
    )


def _render_ia_score_bars(rows: List[Dict[str, Any]]) -> None:
    for row in rows:
        score = float(row["Score"])
        pct = max(4, int(score * 100))
        st.markdown(
            f"""
<div class="sa-ia-score-row">
  <div class="sa-ia-score-label">{row['Libellé']} <span style="color:#1b6e3f;font-weight:600;">{row['Score %']}</span></div>
  <div class="sa-ia-score-bar"><div class="sa-ia-score-fill" style="width:{pct}%;"></div></div>
</div>
            """,
            unsafe_allow_html=True,
        )


def _render_ia_result_panel(result: Dict[str, Any]) -> None:
    parsed = result["parsed"]
    conf = result["conf"]
    color, bg, conf_label = _ia_confidence_style(conf)
    icon = "✅" if parsed["is_healthy"] else "⚠️"
    status_text = "Plante saine" if parsed["is_healthy"] else "Anomalie possible"
    st.markdown(
        f"""
<div style="padding:1.15rem 1.25rem;border-radius:14px;background:{bg};border:1px solid {color}44;margin-bottom:1rem;">
  <div style="font-size:0.78rem;font-weight:700;letter-spacing:0.04em;text-transform:uppercase;color:{color};">Résultat</div>
  <div style="font-size:1.55rem;margin:0.35rem 0;">{icon} {status_text}</div>
  <div style="font-size:1.2rem;font-weight:700;color:#1a241c;">{parsed['display']}</div>
  <div style="margin-top:0.45rem;color:{color};font-weight:600;">Confiance {conf_label} — {conf:.1%}</div>
</div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(min(1.0, conf))
    m1, m2 = st.columns(2)
    m1.metric("Culture", parsed["crop_fr"])
    m2.metric("État détecté", parsed["condition_fr"])

    st.markdown("##### Hypothèses du modèle")
    _render_ia_score_bars(result["rows"])

    with st.container(border=True):
        st.markdown("##### Conseils")
        if parsed["is_healthy"]:
            st.success(
                "Aucune maladie majeure détectée. Surveillez la parcelle et refaites un diagnostic "
                "si de nouveaux symptômes apparaissent."
            )
        else:
            st.warning(
                f"**{parsed['condition_fr']}** possible sur **{parsed['crop_fr']}**. "
                "Isolez la plante si besoin, évitez l'arrosage foliaire et confirmez avec un professionnel."
            )
        if conf < 0.5:
            st.info("Photo peu concluante : lumière naturelle, une feuille nette, sans flou.")


def page_ia() -> None:
    if _userware_blocked_banner("ia"):
        return

    _ia_page_header()

    tip1, tip2, tip3 = st.columns(3)
    with tip1:
        st.markdown('<div class="sa-ia-tip"><strong>1.</strong> Cadrez une feuille au centre</div>', unsafe_allow_html=True)
    with tip2:
        st.markdown('<div class="sa-ia-tip"><strong>2.</strong> Privilégiez la lumière du jour</div>', unsafe_allow_html=True)
    with tip3:
        st.markdown('<div class="sa-ia-tip"><strong>3.</strong> Lancez l\'analyse locale</div>', unsafe_allow_html=True)

    model_path = str(_ROOT / "plant_disease_resnet50.keras")
    uploaded_file = st.file_uploader(
        "Choisir une image",
        type=["jpg", "jpeg", "png", "webp"],
        key="ia_upload",
        label_visibility="collapsed",
    )
    auto_analyze = st.toggle("Analyser automatiquement après l'envoi", value=True, key="ia_auto_analyze")

    col_photo, col_result = st.columns([1, 1], gap="large")

    with col_photo:
        st.markdown("##### Votre photo")
        if uploaded_file is None:
            st.markdown(
                """
<div class="sa-ia-empty">
  <div style="font-size:2rem;margin-bottom:0.5rem;">🌿</div>
  <strong>Aucune image pour l'instant</strong><br>
  Utilisez le sélecteur ci-dessus pour ajouter une photo JPG ou PNG.
</div>
                """,
                unsafe_allow_html=True,
            )
        else:
            img = Image.open(uploaded_file)
            st.image(img, use_container_width=True)
            run = auto_analyze
            if not auto_analyze:
                run = st.button("Analyser cette photo", type="primary", use_container_width=True)
            if run:
                try:
                    with st.spinner("Analyse en cours…"):
                        result = _run_ia_diagnosis(model_path, img)
                    st.session_state.ia_last_result = result
                    st.session_state.ia_last_upload = uploaded_file.name
                except PermissionError as exc:
                    st.error(str(exc))
                except FileNotFoundError:
                    st.error("Modèle introuvable. Placez `plant_disease_resnet50.keras` à la racine du projet.")
                except Exception as exc:
                    st.error(f"{exc}")
                    st.caption(
                        "Problème TensorFlow ? Relancez via **`run_smartagri_front.bat`** "
                        "(`%USERPROFILE%\\sa_venv`)."
                    )

    with col_result:
        st.markdown("##### Diagnostic")
        has_result = (
            uploaded_file is not None
            and st.session_state.get("ia_last_result")
            and st.session_state.get("ia_last_upload") == uploaded_file.name
        )
        if has_result:
            _render_ia_result_panel(st.session_state.ia_last_result)
        elif uploaded_file is not None:
            st.markdown(
                """
<div class="sa-ia-empty" style="padding:2rem 1rem;">
  <div style="font-size:1.75rem;margin-bottom:0.4rem;">🔍</div>
  <strong>Prêt à analyser</strong><br>
  Cliquez sur le bouton ou activez l'analyse automatique.
</div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
<div class="sa-ia-empty" style="padding:2rem 1rem;">
  <div style="font-size:1.75rem;margin-bottom:0.4rem;">📋</div>
  <strong>Le résultat s'affichera ici</strong><br>
  Culture détectée, état de santé et conseils pratiques.
</div>
                """,
                unsafe_allow_html=True,
            )


def _init_auth_session() -> None:
    if "auth_user" not in st.session_state:
        st.session_state.auth_user = None
    if "auth_view" not in st.session_state:
        st.session_state.auth_view = "login"
    if "login_email" not in st.session_state:
        st.session_state.login_email = ""
    if "app_section" not in st.session_state:
        st.session_state.app_section = "compose"


def _auth_field_label(text: str) -> None:
    st.markdown(f'<p class="sa-auth-label">{text}</p>', unsafe_allow_html=True)


def render_auth_page() -> None:
    st.markdown('<div class="sa-auth-page-marker"></div>', unsafe_allow_html=True)
    if st.session_state.pop("auth_switch_to_login", False):
        st.session_state.auth_view = "login"
    _, col, _ = st.columns([1, 1.35, 1])
    with col:
        st.markdown('<div class="sa-auth-frame-marker"></div>', unsafe_allow_html=True)
        st.markdown(
            """
<div class="sa-auth-header-band">
  <div class="sa-auth-brand">
    <span class="sa-auth-brand-icon">🌾</span>SmartAgri
  </div>
  <div class="sa-auth-tagline">Services agricoles composables, données souveraines</div>
</div>
            """,
            unsafe_allow_html=True,
        )
        view = st.radio(
            "Navigation authentification",
            options=["login", "register"],
            format_func=lambda v: "🔐 Se connecter" if v == "login" else "📝 Créer un compte",
            horizontal=True,
            label_visibility="collapsed",
            key="auth_view",
        )

        if view == "login":
            flash = st.session_state.pop("auth_register_flash", None)
            if flash:
                st.success(flash)
            st.markdown(
                '<p class="sa-auth-card-title">Authentification sécurisée IAM</p>',
                unsafe_allow_html=True,
            )
            with st.form("auth_login_form", clear_on_submit=False):
                _auth_field_label("E-mail")
                email = st.text_input(
                    "E-mail",
                    placeholder="vous@exemple.fr",
                    label_visibility="collapsed",
                    key="login_email",
                    autocomplete="username",
                )
                _auth_field_label("Mot de passe")
                password = st.text_input(
                    "Mot de passe",
                    type="password",
                    label_visibility="collapsed",
                    key="login_password",
                    autocomplete="current-password",
                )
                bc1, bc2 = st.columns(2)
                with bc1:
                    submitted = st.form_submit_button("Connexion", use_container_width=True)
                with bc2:
                    forgot = st.form_submit_button("Mot de passe oublié ?", use_container_width=True)
            st.caption(
                "Votre navigateur peut proposer d'enregistrer votre mot de passe "
                "pour les prochaines connexions."
            )
            if forgot:
                st.info("Contactez l'administrateur pour réinitialiser votre mot de passe.")
            if submitted:
                user = auth.authenticate(email, password)
                if user:
                    st.session_state.auth_user = user
                    if user.get("role") == "agriculteur":
                        userware.reset_compose_preferences()
                        _reset_consent_widget_state()
                    st.session_state.app_section = (
                        "dashboard" if user.get("role") == "partenaire" else "compose"
                    )
                    st.rerun()
                st.error("Identifiants incorrects.")

        else:
            st.markdown(
                '<p class="sa-auth-card-title">Inscription au Réseau SmartAgri</p>',
                unsafe_allow_html=True,
            )
            _auth_field_label("Nom complet")
            r_name = st.text_input(
                "Nom complet",
                placeholder="Jean Dupont",
                label_visibility="collapsed",
                key="reg_name",
                autocomplete="name",
            )
            _auth_field_label("Rôle")
            reg_role = st.selectbox(
                "Rôle",
                options=list(auth.ROLES),
                format_func=lambda r: auth.ROLE_LABELS[r],
                label_visibility="collapsed",
                key="reg_role",
            )
            is_partner_reg = reg_role == "partenaire"

            with st.form("auth_register_form"):
                r_entity = ""
                r_siret = ""
                r_contact_phone = ""
                r_contact_email = ""
                r_contact_address = ""
                if is_partner_reg:
                    _auth_field_label("Entité")
                    r_entity = st.text_input(
                        "Entité",
                        placeholder="AgriConseil SARL",
                        label_visibility="collapsed",
                        key="reg_entity",
                        autocomplete="organization",
                    )
                    _auth_field_label("SIRET")
                    r_siret = st.text_input(
                        "SIRET",
                        placeholder="12345678901234",
                        label_visibility="collapsed",
                        key="reg_siret",
                    )
                    st.markdown(
                        '<p class="sa-auth-label" style="margin-top:0.5rem;">Contact</p>',
                        unsafe_allow_html=True,
                    )
                    _auth_field_label("Téléphone")
                    r_contact_phone = st.text_input(
                        "Téléphone",
                        placeholder="+33 6 12 34 56 78",
                        label_visibility="collapsed",
                        key="reg_contact_phone",
                        autocomplete="tel",
                    )
                    _auth_field_label("E-mail de contact")
                    r_contact_email = st.text_input(
                        "E-mail de contact",
                        placeholder="contact@entreprise.fr",
                        label_visibility="collapsed",
                        key="reg_contact_email",
                        autocomplete="email",
                    )
                    _auth_field_label("Adresse du siège")
                    r_contact_address = st.text_input(
                        "Adresse du siège",
                        placeholder="12 rue des Champs, 75001 Paris",
                        label_visibility="collapsed",
                        key="reg_contact_address",
                        autocomplete="street-address",
                    )
                _auth_field_label("E-mail")
                r_email = st.text_input(
                    "E-mail",
                    placeholder="vous@exemple.fr",
                    label_visibility="collapsed",
                    key="reg_email",
                    autocomplete="email",
                )
                _auth_field_label("Mot de passe")
                r_password = st.text_input(
                    "Mot de passe",
                    type="password",
                    label_visibility="collapsed",
                    key="reg_pw",
                    autocomplete="new-password",
                )
                _auth_field_label("Confirmation du mot de passe")
                r_password2 = st.text_input(
                    "Confirmation du mot de passe",
                    type="password",
                    label_visibility="collapsed",
                    key="reg_pw2",
                    autocomplete="new-password",
                )
                reg_submit = st.form_submit_button("Créer mon compte", use_container_width=True)
            if reg_submit:
                if r_password != r_password2:
                    st.error("Les mots de passe ne correspondent pas.")
                else:
                    ok, msg = auth.register_user(
                        r_email,
                        r_password,
                        reg_role,
                        r_name,
                        entity=r_entity if is_partner_reg else "",
                        siret=r_siret if is_partner_reg else "",
                        contact_phone=r_contact_phone if is_partner_reg else "",
                        contact_email=r_contact_email if is_partner_reg else "",
                        contact_address=r_contact_address if is_partner_reg else "",
                    )
                    if ok:
                        st.session_state.auth_switch_to_login = True
                        st.session_state.login_email = r_email.strip().lower()
                        st.session_state.auth_register_flash = (
                            "Compte créé avec succès. Connectez-vous avec votre e-mail et mot de passe."
                        )
                        for key in (
                            "reg_name",
                            "reg_entity",
                            "reg_siret",
                            "reg_contact_phone",
                            "reg_contact_email",
                            "reg_contact_address",
                            "reg_email",
                            "reg_pw",
                            "reg_pw2",
                        ):
                            st.session_state.pop(key, None)
                        st.rerun()
                    else:
                        st.error(msg)
            st.caption(
                "**Agriculteur** : consulte les services et contrôle ses données.  \n"
                "**Partenaire** : tableau de bord limité aux données partagées."
            )

        st.markdown(
            '<p class="sa-auth-footer-note">'
            "🌱 Agriculture de précision — météo, sol, irrigation & diagnostic des cultures"
            "</p>",
            unsafe_allow_html=True,
        )


def _render_partner_share_section(farmer_id: int) -> None:
    st.markdown("#### Visibilité de votre profil")
    st.caption(
        "Choisissez si les partenaires peuvent savoir que vous utilisez SmartAgri. "
        "En mode privé, vous restez totalement invisible."
    )
    current_visibility = auth.get_farmer_profile_visibility(farmer_id)
    visibility = st.radio(
        "Profil auprès des partenaires",
        options=("private", "public"),
        format_func=lambda v: (
            "Privé — les partenaires ne savent pas que j'utilise l'application"
            if v == "private"
            else "Public — les partenaires peuvent m'identifier sur le réseau"
        ),
        index=0 if current_visibility == "private" else 1,
        key=f"farmer_profile_vis_{farmer_id}",
    )
    if visibility != current_visibility:
        auth.set_farmer_profile_visibility(farmer_id, visibility)
        if visibility == "private":
            auth.revoke_all_shares_for_farmer(farmer_id)
            for key in list(st.session_state.keys()):
                if key.startswith(f"share_{farmer_id}_"):
                    st.session_state.pop(key, None)
        st.rerun()

    if current_visibility == "private":
        st.info(
            "Votre profil est **privé** : aucun partenaire ne peut voir que vous utilisez SmartAgri. "
            "Passez en profil public pour choisir éventuellement de partager vos données."
        )
        return

    st.markdown("#### Partage de vos données")
    st.caption(
        "Votre profil est **public** : les partenaires peuvent vous identifier. "
        "Activez ou non le partage service par service — sans votre accord, aucune donnée n'est visible."
    )
    partners = auth.list_partner_shares_for_farmer(farmer_id)
    if not partners:
        st.info("Aucun compte partenaire enregistré pour l'instant.")
        return
    for partner in partners:
        pid = partner["id"]
        with st.expander(f"{partner['display_name']} ({partner['email']})", expanded=False):
            for module_id, label in auth.SHARABLE_MODULES.items():
                key = f"share_{farmer_id}_{pid}_{module_id}"
                current = partner["shares"].get(module_id, False)
                if key not in st.session_state:
                    st.session_state[key] = current
                enabled = st.toggle(
                    f"Partager : {label}",
                    key=key,
                )
                if enabled != current:
                    auth.set_module_share(farmer_id, pid, module_id, enabled)
                    userware.log_audit(
                        f"share_{module_id}",
                        "userware",
                        f"partner={partner['email']}",
                        "allowed" if enabled else "blocked",
                        "partner_share",
                    )
                    st.rerun()


def _network_presence_badge(presence: Dict[str, str]) -> str:
    status = presence.get("status", "offline")
    label = presence.get("label", "Hors ligne")
    color = network.PRESENCE_COLORS.get(status, "#9e9e9e")
    return (
        f'<span class="sa-net-presence" style="background:{color}22;color:{color};'
        f'border:1px solid {color}55;">● {label}</span>'
    )


def _network_format_time(iso_ts: str) -> str:
    try:
        return pd.to_datetime(iso_ts, utc=True).strftime("%d/%m %H:%M")
    except Exception:
        return iso_ts


def _network_preview(last_msg: Optional[Dict[str, Any]], user_id: int) -> str:
    if not last_msg:
        return "Aucun message"
    prefix = "Vous : " if int(last_msg["sender_id"]) == user_id else ""
    body = str(last_msg.get("body") or "").strip()
    if not body and last_msg.get("attachment_name"):
        body = f"📎 {last_msg['attachment_name']}"
    return (prefix + body)[:72] + ("…" if len(prefix + body) > 72 else "")


def _render_network_thread(
    messages: List[Dict[str, Any]],
    uid: int,
    peer: Dict[str, Any],
    user_display: str,
) -> None:
    """Affiche le fil de discussion : chaque message et sa pièce jointe sont attribués à l'expéditeur."""
    with st.container(border=True):
        st.markdown(
            '<p style="margin:0 0 0.5rem 0;font-size:0.82rem;color:#5a6b5e;">'
            "Historique de la conversation</p>",
            unsafe_allow_html=True,
        )
        for msg in messages:
            mine = int(msg["sender_id"]) == uid
            sender = user_display if mine else str(peer["display_name"])
            ts = _network_format_time(str(msg["created_at"]))
            body = str(msg.get("body") or "").strip()
            aname = str(msg.get("attachment_name") or "")
            apath = str(msg.get("attachment_path") or "")
            has_file = bool(aname and apath and network.attachment_exists(apath))

            if mine:
                _, col = st.columns([1, 2.8])
            else:
                col, _ = st.columns([2.8, 1])

            with col:
                role_hint = " (vous)" if mine else ""
                st.markdown(
                    f'<p style="margin:0 0 0.25rem 0;font-size:0.78rem;color:#5a6b5e;">'
                    f"<strong>{sender}</strong>{role_hint} · {ts}</p>",
                    unsafe_allow_html=True,
                )
                bubble_style = (
                    "background:linear-gradient(135deg,#1b6e3f,#2d8f5a);color:#fff;"
                    if mine
                    else "background:#fff;color:#1a241c;border:1px solid #dde8e0;"
                )
                inner = ""
                if body:
                    inner += f'<p style="margin:0;">{body.replace(chr(10), "<br>")}</p>'
                if aname:
                    file_line = f"📎 {aname}"
                    if not has_file:
                        file_line += " (fichier indisponible)"
                    inner += (
                        f'<p style="margin:{"0.35rem" if body else "0"} 0 0 0;'
                        f'font-size:0.88rem;">{file_line}</p>'
                    )
                if inner:
                    st.markdown(
                        f'<div style="padding:0.55rem 0.85rem;border-radius:12px;{bubble_style}">'
                        f"{inner}</div>",
                        unsafe_allow_html=True,
                    )
                if has_file:
                    st.download_button(
                        f"Télécharger — {aname}",
                        data=Path(apath).read_bytes(),
                        file_name=aname,
                        key=f"net_dl_{msg['id']}",
                        use_container_width=True,
                    )
            st.markdown(
                '<div style="height:0.35rem;"></div>',
                unsafe_allow_html=True,
            )


def _network_contact_label(role: str) -> str:
    return "agriculteur" if role == "agriculteur" else "partenaire"


def _network_add_button_label(role: str) -> str:
    if role == "partenaire":
        return "➕ Ajouter un agriculteur"
    return "➕ Ajouter un partenaire"


def _network_role_tag_html(role: str) -> str:
    if role == "agriculteur":
        return (
            '<span style="font-size:0.72rem;color:#1b6e3f;background:#e8f5e9;'
            'padding:0.1rem 0.45rem;border-radius:999px;">Agriculteur</span>'
        )
    return (
        '<span style="font-size:0.72rem;color:#0d47a1;background:#e3f2fd;'
        'padding:0.1rem 0.45rem;border-radius:999px;">Partenaire</span>'
    )


def page_mon_reseau() -> None:
    user = st.session_state.auth_user
    uid = int(user["id"])
    user_role = str(user.get("role", ""))
    network.init_network_db()
    network.touch_presence(uid, "active")

    if "network_selected_peer" not in st.session_state:
        st.session_state.network_selected_peer = None
    if "network_show_add" not in st.session_state:
        st.session_state.network_show_add = False
    if "network_add_role" not in st.session_state:
        st.session_state.network_add_role = (
            "agriculteur" if user_role == "partenaire" else "partenaire"
        )
    if "network_voice_peer" not in st.session_state:
        st.session_state.network_voice_peer = None

    st.subheader("Mon réseau")
    unread_total = network.count_unread_messages(uid)
    if unread_total > 0:
        st.warning(
            f"🔔 **{unread_total}** nouveau"
            f"{'x' if unread_total > 1 else ''} message"
            f"{'s' if unread_total > 1 else ''} non lu"
            f"{'s' if unread_total > 1 else ''}"
        )
    if user_role == "agriculteur":
        st.caption(
            "Échangez avec d'autres agriculteurs ou des partenaires : "
            "messages, pièces jointes et appels vocaux."
        )
    else:
        st.caption(
            "Échangez avec les agriculteurs de votre réseau : "
            "messages, pièces jointes et appels vocaux."
        )

    if user_role == "agriculteur":
        top1, top2, top3, top4 = st.columns([1.8, 1, 1, 1])
        with top2:
            if st.button("➕ Ajouter un partenaire", key="net_add_partner", use_container_width=True):
                st.session_state.network_show_add = True
                st.session_state.network_add_role = "partenaire"
                st.rerun()
        with top3:
            if st.button("➕ Ajouter un agriculteur", key="net_add_farmer", use_container_width=True):
                st.session_state.network_show_add = True
                st.session_state.network_add_role = "agriculteur"
                st.rerun()
        with top4:
            if st.button("✉️ Nouveau message", key="net_new_msg", use_container_width=True):
                st.session_state.network_show_add = False
                st.session_state.network_selected_peer = None
                st.rerun()
    else:
        top1, top2, top3 = st.columns([2.5, 1, 1])
        with top2:
            if st.button(
                _network_add_button_label(user_role),
                key="net_toggle_add",
                use_container_width=True,
            ):
                st.session_state.network_show_add = not st.session_state.network_show_add
                st.session_state.network_add_role = "agriculteur"
                st.rerun()
        with top3:
            if st.button("✉️ Nouveau message", key="net_new_msg", use_container_width=True):
                st.session_state.network_show_add = False
                st.session_state.network_selected_peer = None
                st.rerun()

    add_role = st.session_state.get("network_add_role", "partenaire")
    contact_kind = _network_contact_label(add_role)

    if st.session_state.network_show_add:
        with st.container(border=True):
            st.markdown(f"**Ajouter un {contact_kind} au réseau**")
            if user_role == "partenaire":
                st.caption(
                    "Seuls les agriculteurs au profil **public** sont visibles et contactables."
                )
            elif add_role == "agriculteur":
                st.caption(
                    "Retrouvez les autres agriculteurs inscrits sur SmartAgri "
                    "et démarrez une discussion entre pairs."
                )
            else:
                st.caption("Sélectionnez un partenaire enregistré sur SmartAgri.")
            discover = network.discover_contacts(uid, target_role=add_role)
            if not discover:
                if user_role == "partenaire":
                    st.info(
                        "Aucun agriculteur public disponible. "
                        "Un agriculteur doit activer un profil public dans "
                        "**Gouvernance et droits → Partage partenaires**."
                    )
                elif add_role == "agriculteur":
                    st.info("Aucun autre agriculteur disponible pour l'instant.")
                else:
                    st.info("Aucun nouveau partenaire disponible pour l'instant.")
            else:
                pick = st.selectbox(
                    f"Choisir un {contact_kind}",
                    options=discover,
                    format_func=lambda u: (
                        f"{u['display_name']} ({u['email']})"
                        + (f" — {u.get('entity')}" if u.get("entity") else "")
                    ),
                    key="net_discover_pick",
                )
                if st.button("Ajouter au réseau", type="primary", key="net_confirm_add"):
                    ok, msg = network.add_contact(uid, int(pick["id"]))
                    if ok:
                        st.session_state.network_selected_peer = int(pick["id"])
                        st.session_state.network_show_add = False
                        st.success(msg)
                        st.rerun()
                    st.error(msg)

    col_list, col_chat = st.columns([1, 2.2])

    with col_list:
        st.markdown("#### Discussions actives & récentes")
        conversations = network.list_conversations(uid)
        if not conversations:
            st.info(
                "Votre réseau est vide. Ajoutez un agriculteur ou un partenaire "
                "pour démarrer une discussion."
            )
        for conv in conversations:
            pid = int(conv["id"])
            presence = conv.get("presence", {})
            last = conv.get("last_message")
            unread = int(conv.get("unread_count") or 0)
            label = conv["display_name"]
            if unread:
                label = f"**{label}** ({unread})"
            with st.container(border=True):
                st.markdown(
                    f"{label}<br>{_network_role_tag_html(str(conv.get('role', '')))} "
                    f"{_network_presence_badge(presence)}",
                    unsafe_allow_html=True,
                )
                st.caption(_network_preview(last, uid))
                if last:
                    st.caption(f"Dernier message · {_network_format_time(str(last['created_at']))}")
                if st.button(
                    "Ouvrir",
                    key=f"net_open_{pid}",
                    use_container_width=True,
                    type="primary" if st.session_state.network_selected_peer == pid else "secondary",
                ):
                    st.session_state.network_selected_peer = pid
                    st.session_state.network_voice_peer = None
                    st.rerun()

    with col_chat:
        peer_id = st.session_state.network_selected_peer
        if peer_id is None:
            st.markdown("#### Nouveau message")
            contacts = network.list_contacts(uid)
            if not contacts:
                st.info(
                    "Ajoutez d'abord un contact (agriculteur ou partenaire), "
                    "puis sélectionnez-le pour écrire."
                )
            else:
                target = st.selectbox(
                    "Destinataire",
                    options=contacts,
                    format_func=lambda c: (
                        f"{c['display_name']} "
                        f"({'Agriculteur' if c.get('role') == 'agriculteur' else 'Partenaire'})"
                    ),
                    key="net_new_target",
                )
                if st.button("Démarrer la discussion", key="net_start_thread"):
                    st.session_state.network_selected_peer = int(target["id"])
                    st.rerun()
        else:
            peer = auth.get_user_by_id(int(peer_id))
            if not peer:
                st.warning("Contact introuvable.")
            else:
                presence = network.get_presence(int(peer_id))
                head1, head2, head3 = st.columns([2.5, 1, 1])
                with head1:
                    st.markdown(f"#### {peer['display_name']}")
                    st.markdown(
                        f"{_network_role_tag_html(str(peer.get('role', '')))} "
                        f"{_network_presence_badge(presence)}",
                        unsafe_allow_html=True,
                    )
                    st.caption(peer.get("email", ""))
                with head2:
                    if st.session_state.network_voice_peer == peer_id:
                        if st.button("📵 Raccrocher", key="net_hangup", use_container_width=True):
                            st.session_state.network_voice_peer = None
                            st.rerun()
                    else:
                        if st.button("📞 Appel vocal", key="net_call", use_container_width=True):
                            st.session_state.network_voice_peer = peer_id
                            st.rerun()
                with head3:
                    if st.button("← Retour", key="net_back", use_container_width=True):
                        st.session_state.network_selected_peer = None
                        st.session_state.network_voice_peer = None
                        st.rerun()

                if st.session_state.network_voice_peer == peer_id:
                    st.markdown(
                        f"""
<div class="sa-net-call-banner">
  📞 Appel vocal en cours avec <strong>{peer['display_name']}</strong><br>
  <span style="font-size:0.85rem;opacity:0.92;">Connexion sécurisée SmartAgri (démo)</span>
</div>
                        """,
                        unsafe_allow_html=True,
                    )

                messages = network.list_messages(uid, int(peer_id))
                network.mark_conversation_read(uid, int(peer_id))

                if messages:
                    _render_network_thread(
                        messages,
                        uid,
                        peer,
                        str(user.get("display_name", "Vous")),
                    )
                else:
                    st.info("Aucun message — envoyez le premier.")

                with st.form(f"net_compose_{peer_id}", clear_on_submit=True):
                    body = st.text_area(
                        "Votre message",
                        placeholder="Écrivez votre message…",
                        height=100,
                        label_visibility="collapsed",
                    )
                    uploaded = st.file_uploader(
                        "Pièce jointe (PDF, image, document…)",
                        key=f"net_upload_{peer_id}",
                    )
                    send = st.form_submit_button("Envoyer", type="primary", use_container_width=True)
                    if send:
                        if not (body or "").strip() and not uploaded:
                            st.warning("Saisissez un message ou joignez un fichier.")
                        else:
                            attach_name = attach_path = None
                            if uploaded is not None:
                                attach_name = uploaded.name
                                attach_path = network.save_attachment(
                                    uploaded.getvalue(), uploaded.name
                                )
                            network.send_message(
                                uid,
                                int(peer_id),
                                body or "",
                                attachment_name=attach_name,
                                attachment_path=attach_path,
                            )
                            st.rerun()


def page_partenaire_dashboard() -> None:
    user = st.session_state.auth_user
    public_farmers = auth.list_public_farmers_for_partner(user["id"])
    if not public_farmers:
        st.subheader("Tableau de bord")
        st.caption(
            "Consultation des données agricoles partagées avec l'accord explicite des agriculteurs."
        )
        st.info(
            "Aucun agriculteur au profil public n'est visible pour l'instant. "
            "Les profils privés restent invisibles sur le réseau SmartAgri."
        )
        return

    shown = 0
    for farmer in public_farmers:
        enabled = {m: on for m, on in farmer["shares"].items() if on}
        shown += 1
        if enabled:
            labels = [auth.SHARABLE_MODULES.get(m, m) for m in enabled]
            _render_ecosystem_dashboard(
                heading=f"Tableau de bord — {farmer['display_name']}",
                caption=(
                    f"{farmer['email']} · Modules partagés : {', '.join(labels)}"
                ),
                shared_modules=enabled,
                farmer_name=farmer.get("entity") or farmer["display_name"],
                show_governance=False,
            )
        else:
            st.subheader(farmer["display_name"])
            st.caption(farmer["email"])
            st.info(
                "Cet agriculteur est sur SmartAgri (profil public) "
                "mais ne partage aucune donnée pour l'instant."
            )
        if shown < len(public_farmers):
            st.divider()


# ——— App ———

inject_styles()
_init_auth_session()
auth.init_auth_db()

if not st.session_state.auth_user:
    render_auth_page()
    st.stop()

_current_user = st.session_state.auth_user
sidebar_app(_current_user)

if _current_user["role"] == "partenaire":
    _section = st.session_state.get("app_section", "dashboard")
    if _section == "network":
        page_mon_reseau()
    else:
        page_partenaire_dashboard()
    st.markdown(
        '<p class="sa-foot">SmartAgri — Données partagées sous contrôle de l\'agriculteur.</p>',
        unsafe_allow_html=True,
    )
    st.stop()

_section = st.session_state.get("app_section", "compose")
if _section not in ("dashboard", "network"):
    hero_block()

userware.init_userware_db()
userware.ensure_compose_services_default_disabled()
render_userware_wizard()

if _section == "compose":
    page_compose_services()
elif _section == "consult":
    page_consult_services()
elif _section == "governance":
    page_governance()
elif _section == "network":
    page_mon_reseau()
else:
    page_dashboard()

st.markdown(
    '<p class="sa-foot">SmartAgri — Projet agriculture intelligente · Données à titre indicatif, valider sur le terrain.</p>',
    unsafe_allow_html=True,
)
