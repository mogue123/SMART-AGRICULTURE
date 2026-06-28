"""
Userware — assistant de gestion de diffusion de données (pleine conscience).

Catalogue des flux, consentements granulaires, composition de service,
journal d'audit et droits RGPD pour SmartAgri.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

_ROOT = Path(__file__).resolve().parent
DB_PATH = _ROOT / "data" / "userware.db"

COMPOSE_MODULE_IDS = ("meteo", "sol", "eau", "ia")

METEO_LOCATION_FLOWS = ("geocoding_osm", "location_gps", "location_ip")

MODULES: Dict[str, Dict[str, str]] = {
    "meteo": {
        "label": "Méteo",
        "description": "Savoir le temps et l'humidité sur ma parcelle",
    },
    "sol": {
        "label": "Recommandation Fertilisation",
        "description": "Analyser mon sol et recevoir des conseils d'engrais",
    },
    "eau": {
        "label": "Irrigation Optimisée",
        "description": "Gérer l'arrosage selon la météo et l'humidité du sol",
    },
    "ia": {
        "label": "Santé Cultures",
        "description": "Identifier les maladies sur une photo de plante",
    },
    "integrations": {
        "label": "Intégrations partenaires",
        "description": "Enrichir mes données avec des services externes spécialisés",
    },
}

MODULE_REQUIRED_FLOWS: Dict[str, List[str]] = {
    "meteo": [],
    "sol": ["sensor_soil_local"],
    "eau": ["sensor_irrigation_local"],
    "ia": ["image_inference_local"],
    "integrations": [
        "partner_agromonitoring",
        "partner_usda",
        "partner_cropx",
        "partner_aquaspy",
        "partner_fao",
    ],
}

DATA_TYPES: Dict[str, str] = {
    "position": "Ma position et mon lieu",
    "coordinates": "Les coordonnées de ma parcelle",
    "soil_measures": "Mes mesures de sol",
    "irrigation_measures": "Mes mesures d'irrigation",
    "plant_photo": "Ma photo de plante",
    "search_terms": "Mes termes de recherche",
    "parcel_ref": "La référence de ma parcelle",
    "country_code": "Mon pays",
}

SCOPE_LABELS: Dict[str, str] = {
    "local": "Sur cet appareil",
    "internet": "Sur Internet",
    "partner": "Partenaire externe",
}

DATA_FLOW_CATALOG: List[Dict[str, Any]] = [
    {
        "flow_id": "location_gps",
        "category": "localisation",
        "data_type": "position",
        "label": "Géolocalisation GPS",
        "data_plain": "Ma position GPS précise",
        "recipient_plain": "Reste sur mon appareil (navigateur)",
        "sharing_plain": "Localiser automatiquement ma parcelle sur la carte",
        "scope": "local",
        "purpose": "Localiser la parcelle pour la météo",
        "recipient": "Navigateur (appareil local)",
        "data_fields": "latitude, longitude, précision",
        "legal_basis": "Consentement (RGPD art. 6-1-a)",
        "retention": "Session uniquement",
        "module": "meteo",
    },
    {
        "flow_id": "location_ip",
        "category": "localisation",
        "data_type": "position",
        "label": "Position approximative (IP)",
        "data_plain": "Ma position approximative (ville, région)",
        "recipient_plain": "Service de localisation approximative (secours)",
        "sharing_plain": "Trouver ma zone si le GPS n'est pas disponible",
        "scope": "internet",
        "purpose": "Secours si le GPS est refusé",
        "recipient": "GeoJS (get.geojs.io)",
        "data_fields": "adresse IP publique, ville, région, pays",
        "legal_basis": "Consentement (RGPD art. 6-1-a)",
        "retention": "Session uniquement",
        "module": "meteo",
    },
    {
        "flow_id": "geocoding_osm",
        "category": "localisation",
        "data_type": "position",
        "label": "Géocodage adresse",
        "data_plain": "L'adresse ou le nom de lieu que je saisis",
        "recipient_plain": "Service de recherche d'adresses (cartographie collaborative)",
        "sharing_plain": "Convertir mon lieu en coordonnées pour la météo",
        "scope": "internet",
        "purpose": "Convertir lieu ↔ coordonnées",
        "recipient": "Nominatim / OpenStreetMap",
        "data_fields": "adresse texte ou coordonnées",
        "legal_basis": "Consentement (RGPD art. 6-1-a)",
        "retention": "Non stocké",
        "module": "meteo",
    },
    {
        "flow_id": "weather_openmeteo",
        "category": "meteo",
        "data_type": "coordinates",
        "label": "Données météo",
        "data_plain": "Les coordonnées de ma parcelle",
        "recipient_plain": "Service météo en ligne (prévisions locales)",
        "sharing_plain": "Obtenir la météo et l'humidité de l'air sur ma parcelle",
        "scope": "internet",
        "purpose": "Conditions actuelles et irrigation",
        "recipient": "Open-Meteo",
        "data_fields": "latitude, longitude",
        "legal_basis": "Consentement (RGPD art. 6-1-a)",
        "retention": "Non stocké",
        "module": "meteo",
    },
    {
        "flow_id": "sensor_soil_local",
        "category": "capteur",
        "data_type": "soil_measures",
        "label": "Capteurs sol (local)",
        "data_plain": "Mes mesures de sol (humidité, NPK, pH)",
        "recipient_plain": "Enregistrement sur cet ordinateur uniquement",
        "sharing_plain": "Analyser mon sol et proposer un plan de nutrition",
        "scope": "local",
        "purpose": "Analyse NPK, pH, humidité",
        "recipient": "SQLite local (soil_sensors.db)",
        "data_fields": "humidité, NPK, pH",
        "legal_basis": "Consentement",
        "retention": "Jusqu'à effacement",
        "module": "sol",
    },
    {
        "flow_id": "sensor_irrigation_local",
        "category": "capteur",
        "data_type": "irrigation_measures",
        "label": "Capteurs irrigation (local)",
        "data_plain": "Mes mesures d'irrigation (météo, pluie, humidité sol)",
        "recipient_plain": "Enregistrement sur cet ordinateur uniquement",
        "sharing_plain": "Calculer quand et combien arroser",
        "scope": "local",
        "purpose": "Planning irrigation",
        "recipient": "SQLite local (irrigation_sensors.db)",
        "data_fields": "météo, pluie, humidité sol",
        "legal_basis": "Consentement",
        "retention": "Jusqu'à effacement",
        "module": "eau",
    },
    {
        "flow_id": "image_inference_local",
        "category": "ia",
        "data_type": "plant_photo",
        "label": "Diagnostic image (local)",
        "data_plain": "Ma photo de plante ou de feuille",
        "recipient_plain": "Traitement sur cet ordinateur uniquement",
        "sharing_plain": "Identifier une éventuelle maladie sur la photo",
        "scope": "local",
        "purpose": "Classification maladies",
        "recipient": "Processeur local",
        "data_fields": "image uploadée",
        "legal_basis": "Consentement",
        "retention": "Non persistée",
        "module": "ia",
    },
    {
        "flow_id": "partner_agromonitoring",
        "category": "partenaire",
        "data_type": "coordinates",
        "label": "Agromonitoring",
        "data_plain": "Les coordonnées de ma parcelle",
        "recipient_plain": "Partenaire satellite (données sol à distance)",
        "sharing_plain": "Enrichir l'analyse avec des images satellite",
        "scope": "partner",
        "purpose": "Données sol satellite",
        "recipient": "Agromonitoring API",
        "data_fields": "coordonnées parcelle",
        "legal_basis": "Consentement explicite",
        "retention": "Contrat partenaire",
        "module": "integrations",
    },
    {
        "flow_id": "partner_usda",
        "category": "partenaire",
        "data_type": "search_terms",
        "label": "USDA FoodData",
        "data_plain": "Les mots que je recherche (aliments, nutrition)",
        "recipient_plain": "Base de données nutritionnelle publique",
        "sharing_plain": "Rechercher des informations nutritionnelles",
        "scope": "partner",
        "purpose": "Recherche nutritionnelle",
        "recipient": "USDA",
        "data_fields": "terme de recherche",
        "legal_basis": "Consentement explicite",
        "retention": "Requête ponctuelle",
        "module": "integrations",
    },
    {
        "flow_id": "partner_cropx",
        "category": "partenaire",
        "data_type": "parcel_ref",
        "label": "CropX",
        "data_plain": "L'identifiant de ma parcelle chez le partenaire",
        "recipient_plain": "Partenaire capteurs sol (CropX)",
        "sharing_plain": "Récupérer un instantané de l'état du sol",
        "scope": "partner",
        "purpose": "Instantané sol",
        "recipient": "CropX API",
        "data_fields": "field_id",
        "legal_basis": "Consentement explicite",
        "retention": "Contrat partenaire",
        "module": "integrations",
    },
    {
        "flow_id": "partner_aquaspy",
        "category": "partenaire",
        "data_type": "parcel_ref",
        "label": "AquaSpy",
        "data_plain": "L'identifiant de ma parcelle chez le partenaire",
        "recipient_plain": "Partenaire humidité sol (AquaSpy)",
        "sharing_plain": "Consulter l'humidité du sol via le partenaire",
        "scope": "partner",
        "purpose": "Humidité sol",
        "recipient": "AquaSpy API",
        "data_fields": "field_id",
        "legal_basis": "Consentement explicite",
        "retention": "Contrat partenaire",
        "module": "integrations",
    },
    {
        "flow_id": "partner_fao",
        "category": "partenaire",
        "data_type": "country_code",
        "label": "FAO FAOSTAT",
        "data_plain": "Mon pays (code pays)",
        "recipient_plain": "Organisation FAO (statistiques agricoles)",
        "sharing_plain": "Comparer avec des données climatiques nationales",
        "scope": "partner",
        "purpose": "Données climat",
        "recipient": "FAO API",
        "data_fields": "code pays",
        "legal_basis": "Consentement",
        "retention": "Requête ponctuelle",
        "module": "integrations",
    },
]


def _catalog_by_id() -> Dict[str, Dict[str, Any]]:
    return {f["flow_id"]: f for f in DATA_FLOW_CATALOG}


def is_flow_required(module_id: str, flow_id: str) -> bool:
    return flow_id in MODULE_REQUIRED_FLOWS.get(module_id, [])


def flow_display(flow_id: str) -> Dict[str, Any]:
    flow = _catalog_by_id().get(flow_id)
    if not flow:
        return {
            "flow_id": flow_id,
            "label": flow_id,
            "data_plain": flow_id,
            "recipient_plain": "—",
            "sharing_plain": "",
            "scope": "internet",
            "scope_label": SCOPE_LABELS.get("internet", "Sur Internet"),
            "required": False,
        }
    module_id = str(flow.get("module", ""))
    scope = str(flow.get("scope", "internet"))
    return {
        **flow,
        "scope_label": SCOPE_LABELS.get(scope, scope),
        "required": is_flow_required(module_id, flow_id),
    }


def flows_grouped_by_module() -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {mid: [] for mid in MODULES}
    for flow in DATA_FLOW_CATALOG:
        mid = str(flow["module"])
        grouped.setdefault(mid, []).append(flow_display(str(flow["flow_id"])))
    for flows in grouped.values():
        flows.sort(key=lambda f: (not f.get("required", False), str(f.get("label", ""))))
    return grouped


def flows_grouped_by_data_type() -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for flow in DATA_FLOW_CATALOG:
        dtype = str(flow.get("data_type", "other"))
        grouped.setdefault(dtype, []).append(flow_display(str(flow["flow_id"])))
    return grouped


def consent_summary(
    module_ids: Optional[tuple[str, ...]] = None,
    *,
    only_effective: bool = False,
) -> Dict[str, int]:
    """Résumé consentements. only_effective=True : ignore les services désactivés."""
    granted = denied = undefined = 0
    active_modules = 0
    scope = set(module_ids) if module_ids is not None else set(MODULES.keys())

    for mid in scope:
        if is_module_enabled(mid):
            active_modules += 1

    for flow in DATA_FLOW_CATALOG:
        mid = str(flow["module"])
        if mid not in scope:
            continue
        if only_effective and not is_module_enabled(mid):
            continue
        status = get_consent(flow["flow_id"])
        if status == "granted":
            granted += 1
        elif status in ("denied", "withdrawn"):
            denied += 1
        else:
            undefined += 1

    scoped_flows = sum(1 for f in DATA_FLOW_CATALOG if str(f["module"]) in scope)
    return {
        "granted": granted,
        "denied": denied,
        "undefined": undefined,
        "total_flows": scoped_flows,
        "active_modules": active_modules,
        "total_modules": len(scope),
    }


def set_module_consents(module_id: str, granted: bool) -> None:
    for flow in DATA_FLOW_CATALOG:
        if str(flow["module"]) == module_id:
            set_consent(str(flow["flow_id"]), granted)


def module_status_label(module_id: str) -> str:
    if not is_module_enabled(module_id):
        return "Désactivé"
    ready, _ = module_ready(module_id)
    return "Prêt" if ready else "Incomplet"


class ConsentRequiredError(PermissionError):
    def __init__(self, flow_id: str, message: Optional[str] = None):
        self.flow_id = flow_id
        super().__init__(message or f"Consentement requis pour le flux : {flow_id}")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_userware_db() -> Path:
    with _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS data_flows (
                flow_id TEXT PRIMARY KEY,
                category TEXT NOT NULL,
                label TEXT NOT NULL,
                purpose TEXT NOT NULL,
                recipient TEXT NOT NULL,
                data_fields TEXT NOT NULL,
                legal_basis TEXT NOT NULL,
                retention TEXT NOT NULL,
                module TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS consents (
                flow_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS service_composition (
                module_id TEXT PRIMARY KEY,
                enabled INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                recorded_at TEXT NOT NULL,
                flow_id TEXT NOT NULL,
                module TEXT NOT NULL,
                recipient TEXT,
                payload_summary TEXT,
                status TEXT NOT NULL,
                detail TEXT
            );
            CREATE TABLE IF NOT EXISTS user_profile (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_audit_time ON audit_log(recorded_at DESC);
            """
        )
    seed_data_flow_catalog()
    seed_default_composition()
    reconcile_orphan_consents()
    return DB_PATH


def seed_data_flow_catalog() -> None:
    with _connect() as conn:
        for flow in DATA_FLOW_CATALOG:
            conn.execute(
                """
                INSERT INTO data_flows (
                    flow_id, category, label, purpose, recipient,
                    data_fields, legal_basis, retention, module
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(flow_id) DO UPDATE SET
                    label = excluded.label, purpose = excluded.purpose,
                    recipient = excluded.recipient, data_fields = excluded.data_fields
                """,
                (
                    flow["flow_id"],
                    flow["category"],
                    flow["label"],
                    flow["purpose"],
                    flow["recipient"],
                    flow["data_fields"],
                    flow["legal_basis"],
                    flow["retention"],
                    flow["module"],
                ),
            )


def seed_default_composition() -> None:
    ts = _utc_now_iso()
    with _connect() as conn:
        for module_id in MODULES:
            conn.execute(
                """
                INSERT INTO service_composition (module_id, enabled, updated_at)
                VALUES (?, 0, ?) ON CONFLICT(module_id) DO NOTHING
                """,
                (module_id, ts),
            )
        conn.execute(
            """
            INSERT INTO user_profile (key, value) VALUES ('initial_wizard_done', '0')
            ON CONFLICT(key) DO NOTHING
            """
        )


def ensure_compose_services_default_disabled() -> None:
    """Une fois par installation : les 4 services métier démarrent désactivés."""
    init_userware_db()
    with _connect() as conn:
        done = conn.execute(
            "SELECT 1 FROM user_profile WHERE key = 'compose_default_v2'"
        ).fetchone()
        if done:
            return
        ts = _utc_now_iso()
        for module_id in COMPOSE_MODULE_IDS:
            conn.execute(
                """
                INSERT INTO service_composition (module_id, enabled, updated_at)
                VALUES (?, 0, ?)
                ON CONFLICT(module_id) DO UPDATE SET
                    enabled = 0, updated_at = excluded.updated_at
                """,
                (module_id, ts),
            )
        conn.execute(
            """
            INSERT INTO user_profile (key, value) VALUES ('compose_default_v2', '1')
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """
        )
        reconcile_orphan_consents()


def is_wizard_done() -> bool:
    init_userware_db()
    with _connect() as conn:
        row = conn.execute(
            "SELECT value FROM user_profile WHERE key = 'initial_wizard_done'"
        ).fetchone()
    return row is not None and str(row["value"]) == "1"


def mark_wizard_done() -> None:
    init_userware_db()
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO user_profile (key, value) VALUES ('initial_wizard_done', '1')
            ON CONFLICT(key) DO UPDATE SET value = '1'
            """
        )


def list_data_flows(module: Optional[str] = None) -> List[Dict[str, Any]]:
    init_userware_db()
    with _connect() as conn:
        if module:
            rows = conn.execute(
                "SELECT * FROM data_flows WHERE module = ? ORDER BY label", (module,)
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM data_flows ORDER BY module, label").fetchall()
    return [dict(r) for r in rows]


def get_consent(flow_id: str) -> Optional[str]:
    init_userware_db()
    with _connect() as conn:
        row = conn.execute("SELECT status FROM consents WHERE flow_id = ?", (flow_id,)).fetchone()
    return str(row["status"]) if row else None


def has_consent(flow_id: str) -> bool:
    return get_consent(flow_id) == "granted"


def set_consent(flow_id: str, granted: bool) -> None:
    init_userware_db()
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO consents (flow_id, status, updated_at) VALUES (?, ?, ?)
            ON CONFLICT(flow_id) DO UPDATE SET status = excluded.status, updated_at = excluded.updated_at
            """,
            (flow_id, "granted" if granted else "denied", _utc_now_iso()),
        )


def set_all_consents(granted: bool) -> None:
    for flow in DATA_FLOW_CATALOG:
        set_consent(flow["flow_id"], granted)


def revoke_all_consents() -> None:
    ts = _utc_now_iso()
    init_userware_db()
    with _connect() as conn:
        for flow in DATA_FLOW_CATALOG:
            conn.execute(
                """
                INSERT INTO consents (flow_id, status, updated_at) VALUES (?, 'withdrawn', ?)
                ON CONFLICT(flow_id) DO UPDATE SET status = 'withdrawn', updated_at = excluded.updated_at
                """,
                (flow["flow_id"], ts),
            )


def reconcile_orphan_consents() -> None:
    """Révoque les partages encore « granted » alors que le service est désactivé."""
    ts = _utc_now_iso()
    with _connect() as conn:
        for flow in DATA_FLOW_CATALOG:
            mid = str(flow["module"])
            if mid not in COMPOSE_MODULE_IDS:
                continue
            fid = str(flow["flow_id"])
            row = conn.execute(
                "SELECT enabled FROM service_composition WHERE module_id = ?", (mid,)
            ).fetchone()
            if row and bool(row["enabled"]):
                continue
            consent = conn.execute(
                "SELECT status FROM consents WHERE flow_id = ?", (fid,)
            ).fetchone()
            if consent and str(consent["status"]) == "granted":
                conn.execute(
                    """
                    INSERT INTO consents (flow_id, status, updated_at) VALUES (?, 'denied', ?)
                    ON CONFLICT(flow_id) DO UPDATE SET status = 'denied', updated_at = excluded.updated_at
                    """,
                    (fid, ts),
                )


def reset_compose_preferences() -> None:
    """État initial agriculteur : services composés off, partages refusés."""
    init_userware_db()
    for module_id in COMPOSE_MODULE_IDS:
        set_module_enabled(module_id, False)
    reconcile_orphan_consents()


def is_module_enabled(module_id: str) -> bool:
    init_userware_db()
    with _connect() as conn:
        row = conn.execute(
            "SELECT enabled FROM service_composition WHERE module_id = ?", (module_id,)
        ).fetchone()
    return bool(row["enabled"]) if row else False


def set_module_enabled(module_id: str, enabled: bool) -> None:
    init_userware_db()
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO service_composition (module_id, enabled, updated_at) VALUES (?, ?, ?)
            ON CONFLICT(module_id) DO UPDATE SET enabled = excluded.enabled, updated_at = excluded.updated_at
            """,
            (module_id, 1 if enabled else 0, _utc_now_iso()),
        )
    if not enabled:
        set_module_consents(module_id, False)


def list_composition() -> List[Dict[str, Any]]:
    return [
        {
            "module_id": mid,
            "label": meta["label"],
            "description": meta["description"],
            "enabled": is_module_enabled(mid),
            "required_flows": MODULE_REQUIRED_FLOWS.get(mid, []),
        }
        for mid, meta in MODULES.items()
    ]


def module_ready(module_id: str) -> tuple[bool, List[str]]:
    if not is_module_enabled(module_id):
        return False, ["Service désactivé"]
    if module_id == "meteo":
        return _module_ready_meteo()
    missing: List[str] = []
    for fid in MODULE_REQUIRED_FLOWS.get(module_id, []):
        if not has_consent(fid):
            display = flow_display(fid)
            missing.append(str(display.get("data_plain") or display.get("label") or fid))
    return len(missing) == 0, missing


def _module_ready_meteo() -> tuple[bool, List[str]]:
    """Parcours adresse saisie : geocoding_osm suffit (météo incluse pour ce lieu)."""
    if has_consent("geocoding_osm"):
        return True, []

    missing: List[str] = []
    has_auto = has_consent("location_gps") or has_consent("location_ip")
    if not has_auto:
        missing.append(
            "Un moyen de localisation (adresse saisie, GPS ou position approximative)"
        )
        return False, missing

    if not has_consent("weather_openmeteo"):
        display = flow_display("weather_openmeteo")
        missing.append(
            str(display.get("data_plain") or display.get("label") or "weather_openmeteo")
        )
    return len(missing) == 0, missing


def has_meteo_weather_consent(*, via_address: bool = False) -> bool:
    """Open-Meteo : consentement direct ou inclus dans le parcours adresse saisie."""
    if has_consent("weather_openmeteo"):
        return True
    return bool(via_address and has_consent("geocoding_osm"))


def require_meteo_weather_consent(
    lat: float, lon: float, *, via_address: bool = False
) -> None:
    init_userware_db()
    if not is_module_enabled("meteo"):
        log_audit(
            "weather_openmeteo",
            "meteo",
            f"lat={lat:.4f}, lon={lon:.4f}",
            "blocked",
            "module_disabled",
        )
        raise ConsentRequiredError("weather_openmeteo")
    if has_consent("weather_openmeteo"):
        log_audit(
            "weather_openmeteo",
            "meteo",
            f"lat={lat:.4f}, lon={lon:.4f}",
            "allowed",
        )
        return
    if via_address and has_consent("geocoding_osm"):
        log_audit(
            "weather_openmeteo",
            "meteo",
            f"lat={lat:.4f}, lon={lon:.4f}",
            "allowed",
            "via_geocoding_osm",
        )
        return
    log_audit(
        "weather_openmeteo",
        "meteo",
        f"lat={lat:.4f}, lon={lon:.4f}",
        "blocked",
        "consent_missing",
    )
    raise ConsentRequiredError("weather_openmeteo")


def _flow_recipient(flow_id: str) -> str:
    flow = next((f for f in DATA_FLOW_CATALOG if f["flow_id"] == flow_id), None)
    return str(flow["recipient"]) if flow else "—"


def log_audit(
    flow_id: str, module: str, payload_summary: str, status: str, detail: str = ""
) -> None:
    init_userware_db()
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO audit_log (
                recorded_at, flow_id, module, recipient, payload_summary, status, detail
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                _utc_now_iso(),
                flow_id,
                module,
                _flow_recipient(flow_id),
                payload_summary[:500],
                status,
                detail[:300],
            ),
        )


def check_and_log(
    flow_id: str, module: str, payload_summary: str = "", *, require_module: bool = True
) -> bool:
    init_userware_db()
    if require_module and not is_module_enabled(module):
        log_audit(flow_id, module, payload_summary, "blocked", "module_disabled")
        return False
    if not has_consent(flow_id):
        log_audit(flow_id, module, payload_summary, "blocked", "consent_missing")
        return False
    log_audit(flow_id, module, payload_summary, "allowed")
    return True


def require_consent(flow_id: str, module: str, payload_summary: str = "") -> None:
    if not check_and_log(flow_id, module, payload_summary):
        raise ConsentRequiredError(flow_id)


def get_audit_log(limit: int = 100, module: Optional[str] = None) -> List[Dict[str, Any]]:
    init_userware_db()
    with _connect() as conn:
        if module:
            rows = conn.execute(
                "SELECT * FROM audit_log WHERE module = ? ORDER BY recorded_at DESC LIMIT ?",
                (module, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM audit_log ORDER BY recorded_at DESC LIMIT ?", (limit,)
            ).fetchall()
    return [dict(r) for r in rows]


def get_consents_snapshot() -> List[Dict[str, Any]]:
    return [{**f, "consent_status": get_consent(f["flow_id"]) or "non_défini"} for f in list_data_flows()]


def export_rgpd_bundle() -> Dict[str, Any]:
    return {
        "exported_at": _utc_now_iso(),
        "application": "SmartAgri",
        "consents": get_consents_snapshot(),
        "service_composition": list_composition(),
        "audit_log": get_audit_log(limit=500),
        "wizard_done": is_wizard_done(),
    }


def export_rgpd_json() -> str:
    return json.dumps(export_rgpd_bundle(), ensure_ascii=False, indent=2)


def erase_local_user_data() -> Dict[str, str]:
    results: Dict[str, str] = {}
    for name in ("soil_sensors.db", "irrigation_sensors.db"):
        p = _ROOT / "data" / name
        if p.exists():
            try:
                p.unlink()
                results[name] = "supprimé"
            except OSError as exc:
                results[name] = str(exc)
        else:
            results[name] = "absent"
    init_userware_db()
    with _connect() as conn:
        conn.execute("DELETE FROM audit_log")
    results["audit_log"] = "effacé"
    return results
