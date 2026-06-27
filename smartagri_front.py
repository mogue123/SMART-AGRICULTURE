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


def _userware_blocked_banner(module_id: str) -> bool:
    ready, missing = userware.module_ready(module_id)
    if ready:
        return False
    module_label = userware.MODULES.get(module_id, {}).get("label", module_id)
    if missing == ["Service désactivé"]:
        st.warning(f"**Userware** — le service **{module_label}** est désactivé.")
    else:
        st.warning(
            f"**Userware** — le service **{module_label}** est limité. "
            f"Partages manquants : {' ; '.join(missing)}."
        )
    st.info(
        "Activez le service et autorisez les partages nécessaires dans l'onglet "
        "**Userware — Mes données → Mes choix**."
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


def _render_consent_service_section(module_id: str) -> None:
    meta = userware.MODULES[module_id]
    flows = userware.flows_grouped_by_module().get(module_id, [])
    enabled = userware.is_module_enabled(module_id)
    status = userware.module_status_label(module_id)
    status_colors = {"Prêt": "#2e7d32", "Incomplet": "#ef6c00", "Désactivé": "#757575"}
    status_color = status_colors.get(status, "#757575")

    with st.expander(f"{meta['label']} — {status}", expanded=(status == "Incomplet")):
        st.markdown(f"**{meta['description']}**")
        st.markdown(
            f"<span style='color:{status_color};font-weight:600;'>État : {status}</span>",
            unsafe_allow_html=True,
        )
        use_service = st.toggle(
            "Utiliser ce service",
            value=enabled,
            key=f"mod_{module_id}",
        )
        if use_service != enabled:
            userware.set_module_enabled(module_id, use_service)
            st.rerun()

        ready, missing = userware.module_ready(module_id)
        if use_service and not ready:
            st.warning(f"Partages manquants : {' ; '.join(missing)}")

        st.markdown("**Quelles données partager pour ce service ?**")
        for flow in flows:
            _render_consent_flow_row(flow, disabled=not use_service)

        if st.button(
            f"Autoriser tout pour {meta['label']}",
            key=f"grant_module_{module_id}",
            disabled=not use_service,
        ):
            userware.set_module_consents(module_id, True)
            _reset_consent_widget_state()
            st.rerun()


def _render_consent_summary_bar() -> None:
    summary = userware.consent_summary()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Services actifs", f"{summary['active_modules']} / {summary['total_modules']}")
    c2.metric("Partages autorisés", summary["granted"])
    c3.metric("Partages refusés", summary["denied"])
    c4.metric("Non définis", summary["undefined"])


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
    st.markdown("#### Mes choix")
    st.caption(
        "Choisissez les services SmartAgri à utiliser et, pour chacun, "
        "quels partages de données vous autorisez."
    )
    _render_consent_summary_bar()
    bc1, bc2 = st.columns(2)
    with bc1:
        if st.button("Tout accorder", key="uw_grant_all"):
            _apply_all_consents(True)
            st.success("Tous les partages sont autorisés.")
            st.rerun()
    with bc2:
        if st.button("Tout refuser", key="uw_revoke_all"):
            _apply_all_consents(False)
            st.success("Tous les partages sont refusés.")
            st.rerun()

    st.divider()
    view_mode = st.radio(
        "Affichage",
        ["Par service", "Mes données"],
        horizontal=True,
        key="uw_choices_view",
        label_visibility="collapsed",
    )
    if view_mode == "Par service":
        for module_id in userware.MODULES:
            _render_consent_service_section(module_id)
    else:
        _render_data_overview()
        st.divider()
        st.markdown("**Configurer par service**")
        for module_id in userware.MODULES:
            _render_consent_service_section(module_id)


def _reset_consent_widget_state() -> None:
    """Réinitialise les toggles Streamlit pour qu'ils reflètent la base après action groupée."""
    for flow in userware.DATA_FLOW_CATALOG:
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


def page_userware() -> None:
    userware.init_userware_db()
    st.subheader("Userware — Mes données")
    st.caption(
        "Assistant de gestion de diffusion : catalogue des flux, consentements, composition de service, "
        "journal d'audit et droits RGPD."
    )

    uw_tabs = st.tabs(
        ["Comprendre", "Mes choix", "Journal", "Droits RGPD"]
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

    with uw_tabs[3]:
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
        st.metric("Modules métier", "7", help="Onglets fonctionnels + Userware")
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
            "- **Userware — Mes données** : consentements, journal, droits RGPD  \n"
            "- **Météo & parcelle** : saisir un lieu pour obtenir conditions actuelles  \n"
            "- **Sol & nutrition** : flux capteur sol simulé → base de données → recommandations  \n"
            "- **Eau & irrigation** : capteurs IoT météo / pluie / sol → base dédiée → planning  \n"
            "- **Diagnostic IA** : charger une image de feuille ou de plante (local)"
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
    if "meteo_geo_status" not in st.session_state:
        st.session_state.meteo_geo_status = "pending"
    if "meteo_geo_attempt" not in st.session_state:
        st.session_state.meteo_geo_attempt = 0


def _auto_detect_meteo_place() -> None:
    _init_meteo_geo_state()
    if st.session_state.meteo_geo_status != "pending":
        return

    if not userware.has_consent("location_gps"):
        if userware.has_consent("location_ip"):
            ip_loc = svc.get_ip_geolocation()
            if ip_loc:
                st.session_state.meteo_place = ip_loc["name"]
                st.session_state.meteo_geo_status = "ip"
            else:
                st.session_state.meteo_geo_status = "failed"
        else:
            userware.log_audit("location_gps", "meteo", "", "blocked", "consent_missing")
            st.session_state.meteo_geo_status = "failed"
        return

    geo_key = f"meteo_geolocation_{st.session_state.meteo_geo_attempt}"
    geo = get_geolocation(component_key=geo_key)
    if geo is None:
        return

    if geo.get("error"):
        if userware.has_consent("location_ip"):
            ip_loc = svc.get_ip_geolocation()
            if ip_loc:
                st.session_state.meteo_place = ip_loc["name"]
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
        st.caption(
            "Position non détectée — saisissez un lieu manuellement "
            "(ou accordez les flux GPS/IP dans Userware)."
        )


def page_meteo() -> None:
    if _userware_blocked_banner("meteo"):
        return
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
        except ConsentRequiredError as exc:
            st.error(f"Échange bloqué par Userware : {exc}")
            st.info("Accordez le flux concerné dans l'onglet **Userware — Mes données**.")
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
    if _userware_blocked_banner("croissance"):
        return
    st.subheader("Suivi de croissance")
    st.caption("Historique de hauteur (et optionnellement nombre de feuilles) ; estimation de stade.")
    sample = """date,height_cm,leaf_count
2024-01-01,5,4
2024-02-01,18,12
2024-03-01,35,28"""
    csv_text = st.text_area("Données CSV", value=sample, height=140)
    h_test = st.number_input("Hauteur pour estimer le stade (cm)", 0.0, 200.0, 25.0)
    if st.button("Analyser la série", type="primary"):
        if not userware.check_and_log("growth_csv_local", "croissance", "import CSV"):
            st.error("Analyse bloquée — consentement requis (Userware).")
            return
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
        """
<div class="sa-ia-hero">
  <h3>Diagnostic IA</h3>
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


# ——— App ———

inject_styles()
sidebar_app()
hero_block()

userware.init_userware_db()
render_userware_wizard()

tabs = st.tabs(
    [
        "Accueil",
        "Météo & parcelle",
        "Sol & nutrition",
        "Eau & irrigation",
        "Croissance",
        "Diagnostic IA",
        "Userware — Mes données",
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
with tabs[6]:
    page_userware()

st.markdown(
    '<p class="sa-foot">SmartAgri — Projet agriculture intelligente · Données à titre indicatif, valider sur le terrain.</p>',
    unsafe_allow_html=True,
)
