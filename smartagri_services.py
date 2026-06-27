"""
Fonctions SmartAgri (dataset, météo, sol, eau, APIs externes) — alignées sur data.ipynb.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import requests
import urllib3
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import smartagri_userware as userware
from smartagri_userware import ConsentRequiredError

# Extensions d’images courantes (insensible à la casse via le suffixe)
_IMAGE_SUFFIXES = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}
)


def _collect_image_paths(train_path: Path) -> List[Path]:
    """Parcourt récursivement le dossier et retourne les fichiers image reconnus."""
    if not train_path.exists():
        raise FileNotFoundError(
            f"Dossier introuvable : {train_path.resolve()}\n"
            "Indiquez le chemin absolu vers le dossier qui contient les sous-dossiers de classes "
            "(ex. …/PlantVillage/train ou …/data/train)."
        )
    if not train_path.is_dir():
        raise NotADirectoryError(f"Le chemin n’est pas un dossier : {train_path.resolve()}")

    out: List[Path] = []
    for p in train_path.rglob("*"):
        if p.is_file() and p.suffix.lower() in _IMAGE_SUFFIXES:
            out.append(p)
    return out


def load_plant_dataset(train_dir: str) -> pd.DataFrame:
    train_path = Path(train_dir).expanduser()
    image_paths = _collect_image_paths(train_path)
    data = pd.DataFrame({"image_path": [str(p) for p in image_paths]})
    data["label"] = [str(p.parent.name) for p in image_paths]
    # .str n'est utilisable que sur du texte (object/string) — forcer str évite les erreurs de dtype
    labels = data["label"].astype("string")
    data["is_healthy"] = labels.str.contains("healthy", case=False, na=False)
    return data


def label_distribution(data: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    if data.empty or "label" not in data.columns:
        return pd.DataFrame(columns=["label", "count"])
    s = data["label"].astype("string")
    return (
        s.value_counts()
        .head(top_n)
        .rename_axis("label")
        .reset_index(name="count")
    )


def resolve_train_subdir(dataset_root: Path) -> Path:
    """
    Trouve le dossier .../train sous la racine du dataset « New Plant Diseases » (même logique que data.ipynb).
    """
    dataset_root = dataset_root.resolve()
    nested = (
        dataset_root
        / "New Plant Diseases Dataset(Augmented)"
        / "New Plant Diseases Dataset(Augmented)"
        / "train"
    )
    if nested.is_dir():
        return nested
    matches = [p for p in dataset_root.rglob("train") if p.is_dir()]
    if not matches:
        raise FileNotFoundError(f"Aucun dossier « train » sous {dataset_root}")
    return sorted(matches, key=lambda p: len(str(p)))[0]


def _train_folder_has_class_images(train: Path) -> bool:
    """Vérifie qu’au moins une image existe sous train/<classe>/."""
    if not train.is_dir():
        return False
    for cls in train.iterdir():
        if not cls.is_dir():
            continue
        for f in cls.iterdir():
            if f.is_file() and f.suffix.lower() in _IMAGE_SUFFIXES:
                return True
    return False


def find_train_directory(project_root: Path) -> Optional[Path]:
    """
    Cherche un dossier train déjà présent : variable SMARTAGRI_TRAIN_DIR, puis data/train du projet,
    puis cache KaggleHub habituel (comme le notebook).
    """
    env = os.environ.get("SMARTAGRI_TRAIN_DIR", "").strip()
    if env:
        p = Path(env).expanduser()
        if p.is_dir() and _train_folder_has_class_images(p):
            return p.resolve()
    local = project_root / "data" / "train"
    if local.is_dir() and _train_folder_has_class_images(local):
        return local.resolve()

    cache_roots: List[Path] = []
    kc = os.environ.get("KAGGLEHUB_CACHE", "").strip()
    if kc:
        cache_roots.append(Path(kc))
    cache_roots.extend([Path(r"C:\kagglehub_cache"), Path.home() / "kagglehub_cache"])

    for cache in cache_roots:
        if not cache.is_dir():
            continue
        for sub in sorted(cache.iterdir()):
            if not sub.is_dir():
                continue
            try:
                train = resolve_train_subdir(sub)
            except FileNotFoundError:
                continue
            if _train_folder_has_class_images(train):
                return train.resolve()
        try:
            train = resolve_train_subdir(cache)
            if _train_folder_has_class_images(train):
                return train.resolve()
        except FileNotFoundError:
            continue
    return None


def download_kaggle_plant_dataset(cache_dir: Optional[str] = None) -> str:
    """
    Télécharge le dataset Kaggle « vipoooool/new-plant-diseases-dataset » (kagglehub) et retourne le chemin du dossier train.
    """
    try:
        import kagglehub
    except ImportError as e:
        raise ImportError("Installez le paquet : pip install kagglehub") from e

    output_dir = cache_dir or os.environ.get("KAGGLEHUB_CACHE") or str(Path.home() / "kagglehub_cache")
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    try:
        path = kagglehub.dataset_download(
            "vipoooool/new-plant-diseases-dataset",
            output_dir=output_dir,
            force_download=False,
        )
    except TypeError:
        os.environ["KAGGLEHUB_CACHE"] = output_dir
        path = kagglehub.dataset_download(
            "vipoooool/new-plant-diseases-dataset",
            force_download=False,
        )

    base = Path(path)
    if not base.is_dir():
        raise FileNotFoundError(f"Téléchargement : chemin invalide {path!r}")

    try:
        return str(resolve_train_subdir(base).resolve())
    except FileNotFoundError:
        for child in sorted(base.iterdir()):
            if child.is_dir():
                try:
                    return str(resolve_train_subdir(child).resolve())
                except FileNotFoundError:
                    continue
    raise FileNotFoundError(f"Impossible de trouver le dossier train sous {base}")


_HTTP_SESSION: Optional[requests.Session] = None


def _http_session() -> requests.Session:
    global _HTTP_SESSION
    if _HTTP_SESSION is not None:
        return _HTTP_SESSION
    session = requests.Session()
    retries = Retry(
        total=4,
        connect=4,
        read=4,
        backoff_factor=0.4,
        status_forcelist=(502, 503, 504),
        allowed_methods=("GET", "POST", "HEAD"),
    )
    adapter = HTTPAdapter(max_retries=retries)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    _HTTP_SESSION = session
    return session


def _is_ssl_related(err: Optional[BaseException]) -> bool:
    """Détecte erreurs TLS/SSL (y compris EOF) dans la chaîne d'exceptions."""
    if err is None:
        return False
    if isinstance(err, requests.exceptions.SSLError):
        return True
    name = type(err).__name__
    msg = str(err).lower()
    if "ssl" in name.lower():
        return True
    if "ssl" in msg or "tls" in msg:
        return True
    if "certificate" in msg:
        return True
    if _is_ssl_related(getattr(err, "__cause__", None)):
        return True
    return _is_ssl_related(getattr(err, "__context__", None))


def _request_with_ssl_fallback(method: str, url: str, **kwargs: Any) -> requests.Response:
    """
    Requête HTTP(S) avec renégociation TLS : certificats via certifi, puis repli verify=False
    si erreur SSL (souvent sous Windows / proxy / Python Store).
    """
    session = _http_session()
    merged_headers = dict(kwargs.pop("headers", None) or {})
    merged_headers.setdefault("User-Agent", "SmartAgri/1.0 (https://github.com/)")

    try:
        import certifi

        verify = kwargs.pop("verify", certifi.where())
    except ImportError:
        verify = kwargs.pop("verify", True)

    try:
        return session.request(method, url, headers=merged_headers, verify=verify, **kwargs)
    except requests.exceptions.RequestException as e:
        if not _is_ssl_related(e):
            raise
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        return session.request(method, url, headers=merged_headers, verify=False, **kwargs)


def find_and_load_dotenv(start: Path | None = None) -> Optional[Path]:
    """Charge le premier .env trouvé depuis start ou dossiers parents."""
    if start is None:
        start = Path.cwd()
    for base in [start, *start.parents]:
        env = base / ".env"
        if env.is_file():
            for line in env.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v
            return env
    return None


def _get_json(
    url: str,
    params: Optional[Dict] = None,
    headers: Optional[Dict] = None,
    timeout: int = 30,
) -> Any:
    r = _request_with_ssl_fallback(
        "GET", url, params=params, headers=headers, timeout=timeout
    )
    r.raise_for_status()
    return r.json()


def _get_json_with_consent(
    flow_id: str,
    module: str,
    payload_summary: str,
    url: str,
    params: Optional[Dict] = None,
    headers: Optional[Dict] = None,
    timeout: int = 30,
) -> Any:
    userware.require_consent(flow_id, module, payload_summary)
    return _get_json(url, params=params, headers=headers, timeout=timeout)


def check_free_apis() -> pd.DataFrame:
    checks: List[Dict[str, str]] = []
    try:
        _get_json(
            "https://api.open-meteo.com/v1/forecast",
            params={"latitude": 36.8065, "longitude": 10.1815, "current": "temperature_2m"},
            timeout=15,
        )
        checks.append({"api": "Open-Meteo", "status": "OK"})
    except Exception as exc:
        checks.append({"api": "Open-Meteo", "status": f"ERROR: {exc}"})
    try:
        _get_json(
            "https://nominatim.openstreetmap.org/search",
            params={"q": "Tunis", "format": "json", "limit": 1},
            headers={"User-Agent": "smartagri-front/1.0"},
            timeout=15,
        )
        checks.append({"api": "Nominatim", "status": "OK"})
    except Exception as exc:
        checks.append({"api": "Nominatim", "status": f"ERROR: {exc}"})
    return pd.DataFrame(checks)


def geocode_place(place_name: str) -> Optional[Dict[str, Any]]:
    url = "https://nominatim.openstreetmap.org/search"
    params = {"q": place_name, "format": "json", "limit": 1}
    headers = {"User-Agent": "smartagri-front/1.0"}
    result = _get_json_with_consent(
        "geocoding_osm",
        "meteo",
        f"q={place_name[:80]}",
        url,
        params=params,
        headers=headers,
    )
    if not result:
        return None
    first = result[0]
    return {
        "name": first.get("display_name"),
        "lat": float(first["lat"]),
        "lon": float(first["lon"]),
    }


def _format_address_from_nominatim(data: Dict[str, Any]) -> str:
    addr = data.get("address") or {}
    locality = (
        addr.get("city")
        or addr.get("town")
        or addr.get("village")
        or addr.get("hamlet")
        or addr.get("municipality")
        or addr.get("county")
    )
    parts: List[str] = []
    if locality:
        parts.append(str(locality))
    region = addr.get("state") or addr.get("region")
    if region and region != locality:
        parts.append(str(region))
    country = addr.get("country")
    if country:
        parts.append(str(country))
    if parts:
        return ", ".join(parts)
    display = data.get("display_name")
    return str(display) if display else ""


def reverse_geocode(lat: float, lon: float) -> Optional[Dict[str, Any]]:
    """Convertit des coordonnées GPS en libellé de lieu lisible (Nominatim reverse)."""
    url = "https://nominatim.openstreetmap.org/reverse"
    params = {
        "lat": lat,
        "lon": lon,
        "format": "json",
        "zoom": 14,
        "addressdetails": 1,
    }
    headers = {"User-Agent": "smartagri-front/1.0"}
    try:
        data = _get_json_with_consent(
            "geocoding_osm",
            "meteo",
            f"lat={lat:.4f}, lon={lon:.4f}",
            url,
            params=params,
            headers=headers,
        )
    except Exception:
        return None
    if not data or data.get("error"):
        return None
    name = _format_address_from_nominatim(data)
    if not name:
        return None
    return {
        "name": name,
        "display_name": data.get("display_name"),
        "lat": lat,
        "lon": lon,
    }


def get_ip_geolocation() -> Optional[Dict[str, Any]]:
    """Position approximative via l'adresse IP publique (secours si le GPS est refusé)."""
    try:
        data = _get_json_with_consent(
            "location_ip",
            "meteo",
            "requête IP publique",
            "https://get.geojs.io/v1/ip/geo.json",
            timeout=10,
        )
    except Exception:
        return None
    lat, lon = data.get("latitude"), data.get("longitude")
    if lat in (None, "") or lon in (None, ""):
        return None
    lat_f, lon_f = float(lat), float(lon)
    parts = [p for p in (data.get("city"), data.get("region"), data.get("country")) if p]
    name = ", ".join(str(p) for p in parts) if parts else f"{lat_f:.4f}, {lon_f:.4f}"
    return {"name": name, "lat": lat_f, "lon": lon_f, "source": "ip"}


def get_current_weather(lat: float, lon: float) -> Dict[str, Any]:
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m",
        "timezone": "auto",
    }
    data = _get_json_with_consent(
        "weather_openmeteo",
        "meteo",
        f"lat={lat:.4f}, lon={lon:.4f}",
        url,
        params=params,
    )
    current = data.get("current", {})
    return {
        "temperature_c": current.get("temperature_2m"),
        "humidity_pct": current.get("relative_humidity_2m"),
        "precipitation_mm": current.get("precipitation"),
        "wind_speed_kmh": current.get("wind_speed_10m"),
        "time": current.get("time"),
    }


def irrigation_recommendation(weather: Dict[str, Any]) -> str:
    temp = weather.get("temperature_c")
    humidity = weather.get("humidity_pct")
    rain = weather.get("precipitation_mm")
    if rain is not None and rain > 1.0:
        return "Pas d'irrigation maintenant (pluie détectée)."
    if temp is not None and humidity is not None:
        if temp >= 30 and humidity < 45:
            return "Besoin élevé en irrigation (chaud et sec)."
        if temp >= 24 and humidity < 60:
            return "Besoin modéré en irrigation."
    return "Besoin faible en irrigation."


def agromonitoring_list_polygons(api_key: str) -> List[Dict[str, Any]]:
    url = "https://api.agromonitoring.com/agro/1.0/polygons"
    r = _request_with_ssl_fallback("GET", url, params={"appid": api_key}, timeout=30)
    r.raise_for_status()
    data = r.json()
    return data if isinstance(data, list) else []


def agromonitoring_create_polygon_around_point(
    lon: float,
    lat: float,
    api_key: str,
    name: str = "SmartAgri demo field",
) -> Dict[str, Any]:
    dlat = 0.0012
    cos_lat = max(math.cos(math.radians(lat)), 1e-6)
    dlon = dlat / cos_lat
    ring = [
        [lon - dlon, lat - dlat],
        [lon + dlon, lat - dlat],
        [lon + dlon, lat + dlat],
        [lon - dlon, lat + dlat],
        [lon - dlon, lat - dlat],
    ]
    body = {
        "name": name,
        "geo_json": {
            "type": "Feature",
            "properties": {},
            "geometry": {"type": "Polygon", "coordinates": [ring]},
        },
    }
    url = "https://api.agromonitoring.com/agro/1.0/polygons"
    r = _request_with_ssl_fallback(
        "POST", url, params={"appid": api_key}, json=body, timeout=60
    )
    r.raise_for_status()
    return r.json()


def get_agromonitoring_soil_by_polyid(polyid: str, api_key: str) -> Dict[str, Any]:
    url = "https://api.agromonitoring.com/agro/1.0/soil"
    return _get_json(url, params={"polyid": polyid, "appid": api_key})


def get_agromonitoring_soil(
    lat: float,
    lon: float,
    api_key: str | None = None,
    create_if_empty: bool = True,
) -> Dict[str, Any]:
    try:
        userware.require_consent(
            "partner_agromonitoring", "integrations", f"lat={lat:.4f}, lon={lon:.4f}"
        )
    except ConsentRequiredError as exc:
        return {"source": "Agromonitoring", "error": str(exc)}
    key = api_key or os.getenv("AGROMONITORING_API_KEY")
    if not key:
        return {"source": "Agromonitoring", "error": "Définissez AGROMONITORING_API_KEY dans .env."}

    env_poly = os.getenv("AGROMONITORING_POLYID")
    try:
        if env_poly:
            raw = get_agromonitoring_soil_by_polyid(env_poly, key)
            return {
                "source": "Agromonitoring",
                "polyid": env_poly,
                "data": raw,
                "hint": "Données via AGROMONITORING_POLYID (.env).",
            }

        polys = agromonitoring_list_polygons(key)
        if polys:
            pid = polys[0].get("id")
            if pid:
                raw = get_agromonitoring_soil_by_polyid(pid, key)
                return {
                    "source": "Agromonitoring",
                    "polyid": pid,
                    "data": raw,
                    "hint": "Premier polygone du compte. Utilisez AGROMONITORING_POLYID pour en choisir un autre.",
                }

        if not create_if_empty:
            return {
                "source": "Agromonitoring",
                "error": "Aucun polygone. Créez-en un sur le dashboard Agromonitoring.",
            }

        created = agromonitoring_create_polygon_around_point(lon, lat, key)
        pid = created.get("id")
        if not pid:
            return {"source": "Agromonitoring", "error": "Création polygone sans id.", "response": created}
        raw = get_agromonitoring_soil_by_polyid(pid, key)
        return {
            "source": "Agromonitoring",
            "polyid": pid,
            "data": raw,
            "polygon_created": True,
            "hint": f"Ajoutez dans .env : AGROMONITORING_POLYID={pid}",
        }
    except Exception as exc:
        return {"source": "Agromonitoring", "error": str(exc)}


def search_usda_food_nutrients(
    query: str, api_key: str | None = None, page_size: int = 8
) -> Dict[str, Any]:
    try:
        userware.require_consent("partner_usda", "integrations", f"query={query[:60]}")
    except ConsentRequiredError as exc:
        return {"source": "USDA", "error": str(exc)}
    key = api_key or os.getenv("USDA_API_KEY")
    if not key:
        return {"source": "USDA", "error": "Définissez USDA_API_KEY dans .env."}
    url = "https://api.nal.usda.gov/fdc/v1/foods/search"
    params = {"api_key": key, "query": query, "pageSize": page_size}
    try:
        data = _get_json_with_consent(
            "partner_usda",
            "integrations",
            f"query={query[:60]}",
            url,
            params=params,
            timeout=30,
        )
        foods = data.get("foods", [])
        return {
            "source": "USDA",
            "total_hits": data.get("totalHits", 0),
            "foods": [
                {
                    "description": f.get("description"),
                    "fdcId": f.get("fdcId"),
                    "dataType": f.get("dataType"),
                }
                for f in foods
            ],
        }
    except Exception as exc:
        return {"source": "USDA", "error": str(exc)}


def get_cropx_soil_snapshot(field_id: str, api_token: str | None = None) -> Dict[str, Any]:
    try:
        userware.require_consent("partner_cropx", "integrations", f"field_id={field_id}")
    except ConsentRequiredError as exc:
        return {"source": "CropX", "error": str(exc)}
    token = api_token or os.getenv("CROPX_API_TOKEN")
    if not token:
        return {
            "source": "CropX",
            "status": "skipped",
            "message": "Définissez CROPX_API_TOKEN dans .env.",
        }
    url_template = os.getenv("CROPX_API_URL", "").strip()
    if not url_template:
        return {
            "source": "CropX",
            "status": "skipped",
            "field_id": field_id,
            "message": "Ajoutez CROPX_API_URL (URL complète avec {field_id}) fournie par CropX.",
        }
    try:
        url = url_template.format(field_id=field_id)
    except (KeyError, ValueError):
        url = url_template.replace("{field_id}", field_id).replace("{{field_id}}", field_id)
    headers = {"Authorization": f"Bearer {token}"}
    try:
        data = _get_json_with_consent(
            "partner_cropx",
            "integrations",
            f"field_id={field_id}",
            url,
            headers=headers,
            timeout=30,
        )
        return {"source": "CropX", "field_id": field_id, "data": data}
    except Exception as exc:
        return {"source": "CropX", "field_id": field_id, "error": str(exc)}


def get_fao_climate_data(
    country_code: str = "TUN",
    start_year: int = 2020,
    end_year: int = 2024,
    timeout: int = 45,
) -> Dict[str, Any]:
    try:
        userware.require_consent(
            "partner_fao", "integrations", f"country={country_code}"
        )
    except ConsentRequiredError as exc:
        return {"source": "FAO", "status": "ERROR", "error": str(exc)}
    url = "https://fenixservices.fao.org/faostat/api/v1/en/Climate_Change/Emissions_Agriculture"
    params = {
        "area_code": country_code,
        "year": f"{start_year}:{end_year}",
        "page_number": 1,
        "page_size": 20,
    }
    try:
        r = _request_with_ssl_fallback("GET", url, params=params, timeout=timeout)
        r.raise_for_status()
        data = r.json()
        return {
            "source": "FAO",
            "status": "OK",
            "items_returned": len(data.get("data", [])) if isinstance(data, dict) else 0,
            "sample": data.get("data", [])[:3] if isinstance(data, dict) else [],
        }
    except Exception as exc:
        return {"source": "FAO", "status": "ERROR", "error": str(exc)}


def get_aquaspy_soil_moisture(field_id: str, api_key: str | None = None) -> Dict[str, Any]:
    try:
        userware.require_consent("partner_aquaspy", "integrations", f"field_id={field_id}")
    except ConsentRequiredError as exc:
        return {"source": "AquaSpy", "error": str(exc)}
    key = api_key or os.getenv("AQUASPY_API_KEY")
    if not key:
        return {"source": "AquaSpy", "error": "Définissez AQUASPY_API_KEY dans .env."}
    url = f"https://api.aquaspy.com/v1/fields/{field_id}/moisture"
    headers = {"Authorization": f"Bearer {key}"}
    try:
        data = _get_json_with_consent(
            "partner_aquaspy",
            "integrations",
            f"field_id={field_id}",
            url,
            headers=headers,
            timeout=25,
        )
        return {"source": "AquaSpy", "data": data}
    except Exception as exc:
        return {"source": "AquaSpy", "error": str(exc), "note": "URL peut varier selon le compte AquaSpy."}


def check_aquaspy_key() -> Dict[str, Any]:
    has_key = bool(os.getenv("AQUASPY_API_KEY"))
    return {
        "source": "AquaSpy",
        "key_detected": has_key,
        "hint": "Ajoutez AQUASPY_API_KEY dans .env pour tester l'API terrain." if not has_key else "Clé détectée.",
    }


def water_saving_actions(soil_moisture_pct: float, method: str = "drip") -> List[str]:
    return [item["action"] for item in water_saving_action_items(soil_moisture_pct, method)]


def water_saving_action_items(soil_moisture_pct: float, method: str = "drip") -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
    if soil_moisture_pct > 45:
        items.append(
            {
                "key": "reduce_irrigation",
                "title": "Réduction d'apport",
                "priority": "Moyenne",
                "icon": "💧",
                "action": "Réduire légèrement l'irrigation (sol déjà humide).",
                "reason": "L'humidité sol dépasse 45 % — risque de gaspillage.",
            }
        )
    if method == "drip":
        items.append(
            {
                "key": "drip",
                "title": "Goutte à goutte",
                "priority": "Élevée",
                "icon": "🚿",
                "action": "Privilégier le goutte-à-goutte pour limiter les pertes.",
                "reason": "Méthode la plus efficiente pour l'apport ciblé à la racine.",
            }
        )
    elif method == "sprinkler":
        items.append(
            {
                "key": "sprinkler",
                "title": "Aspersion",
                "priority": "Moyenne",
                "icon": "🌦️",
                "action": "Arroser tôt le matin pour réduire l'évaporation.",
                "reason": "Températures plus basses et humidité relative plus stable le matin.",
            }
        )
    else:
        items.append(
            {
                "key": "surface",
                "title": "Irrigation de surface",
                "priority": "Moyenne",
                "icon": "🌊",
                "action": "Surveiller le ruissellement et ajuster les volumes.",
                "reason": "Pertes par ruissellement plus fréquentes qu'en goutte-à-goutte.",
            }
        )
    items.append(
        {
            "key": "mulch",
            "title": "Paillage",
            "priority": "Élevée",
            "icon": "🌿",
            "action": "Couvrir le sol (paillis) pour retenir l'humidité.",
            "reason": "Réduit l'évaporation en surface et stabilise la température du sol.",
        }
    )
    return items


def irrigation_recommendation_plan(
    temp_c: float,
    humidity_pct: float,
    wind_kmh: float,
    rain_mm: float,
    soil_moisture_pct: float,
    crop_stage: str = "vegetative",
    irrigation_method: str = "drip",
    irrigation_efficiency: float = 0.9,
    target_moisture_pct: float = 35.0,
) -> Dict[str, Any]:
    """Plan d'irrigation structuré à partir des relevés capteurs."""
    need = estimate_daily_water_need_l_m2(
        temp_c, humidity_pct, wind_kmh, rain_mm, crop_stage=crop_stage
    )
    sched = optimize_irrigation_schedule(
        soil_moisture_pct,
        need,
        irrigation_efficiency=irrigation_efficiency,
        target_moisture_pct=target_moisture_pct,
    )
    items: List[Dict[str, str]] = []

    if rain_mm > 1.0:
        items.append(
            {
                "key": "rain_skip",
                "title": "Pluie récente",
                "priority": "Élevée",
                "icon": "🌧️",
                "action": "Reporter l'irrigation : pluie détectée par le pluviomètre.",
                "reason": f"Précipitations mesurées : {rain_mm:.1f} mm.",
            }
        )
    if soil_moisture_pct < 20:
        items.append(
            {
                "key": "soil_critical",
                "title": "Humidité sol critique",
                "priority": "Élevée",
                "icon": "🏜️",
                "action": "Irriguer en priorité — sol très sec.",
                "reason": f"Humidité sol à {soil_moisture_pct:.1f} % (seuil critique < 20 %).",
            }
        )
    elif soil_moisture_pct < target_moisture_pct:
        items.append(
            {
                "key": "soil_below_target",
                "title": "Humidité sous cible",
                "priority": "Moyenne",
                "icon": "💧",
                "action": f"Programmer un apport de {sched['recommended_l_m2']} L/m²·j.",
                "reason": (
                    f"Écart à la cible ({target_moisture_pct:.0f} %) : "
                    f"sol à {soil_moisture_pct:.1f} %."
                ),
            }
        )

    if temp_c >= 30 and humidity_pct < 45:
        items.append(
            {
                "key": "evap_high",
                "title": "Évapotranspiration élevée",
                "priority": "Élevée",
                "icon": "☀️",
                "action": "Surveiller le stress hydrique et augmenter la fréquence si besoin.",
                "reason": f"Conditions chaudes et sèches : {temp_c:.1f} °C, {humidity_pct:.0f} % HR.",
            }
        )
    if wind_kmh >= 15:
        items.append(
            {
                "key": "wind",
                "title": "Vent fort",
                "priority": "Moyenne",
                "icon": "💨",
                "action": "Éviter l'aspersion en cas de vent ; privilégier le goutte-à-goutte.",
                "reason": f"Vent mesuré : {wind_kmh:.1f} km/h — pertes par dérive possibles.",
            }
        )

    items.append(
        {
            "key": "frequency",
            "title": "Fréquence d'irrigation",
            "priority": "Moyenne",
            "icon": "📅",
            "action": f"Fréquence indicative : {sched['frequency']}.",
            "reason": f"Basé sur l'humidité sol actuelle ({soil_moisture_pct:.1f} %).",
        }
    )

    saving_items = water_saving_action_items(soil_moisture_pct, method=irrigation_method)
    items.extend(saving_items)

    return {
        "daily_need_l_m2": need,
        "schedule": sched,
        "items": items,
        "count": len(items),
        "crop_stage": crop_stage,
        "irrigation_method": irrigation_method,
    }


def track_growth(records: List[Dict[str, Any]]) -> pd.DataFrame:
    growth_df = pd.DataFrame(records).copy()
    if growth_df.empty:
        return growth_df
    growth_df["date"] = pd.to_datetime(growth_df["date"])
    growth_df = growth_df.sort_values("date").reset_index(drop=True)
    growth_df["height_delta_cm"] = growth_df["height_cm"].diff()
    if "leaf_count" in growth_df.columns:
        growth_df["leaf_delta"] = growth_df["leaf_count"].diff()
    return growth_df


def estimate_growth_stage(height_cm: float) -> str:
    if height_cm < 10:
        return "seedling"
    if height_cm < 30:
        return "vegetative"
    if height_cm < 60:
        return "pre-flowering"
    return "mature"


def analyze_soil(
    soil_moisture_pct: float,
    nitrogen_ppm: float,
    phosphorus_ppm: float,
    potassium_ppm: float,
    ph: float,
) -> Dict[str, Any]:
    moisture_status = "optimal"
    if soil_moisture_pct < 25:
        moisture_status = "low"
    elif soil_moisture_pct > 60:
        moisture_status = "high"
    n_status = "low" if nitrogen_ppm < 20 else "optimal" if nitrogen_ppm <= 50 else "high"
    p_status = "low" if phosphorus_ppm < 15 else "optimal" if phosphorus_ppm <= 40 else "high"
    k_status = "low" if potassium_ppm < 120 else "optimal" if potassium_ppm <= 250 else "high"
    if ph < 5.8:
        ph_status = "acidic"
    elif ph > 7.8:
        ph_status = "alkaline"
    else:
        ph_status = "optimal"
    return {
        "soil_moisture_status": moisture_status,
        "nitrogen_status": n_status,
        "phosphorus_status": p_status,
        "potassium_status": k_status,
        "ph_status": ph_status,
    }


def fertilizer_recommendation(soil_report: Dict[str, Any], crop_type: str = "general") -> Dict[str, Any]:
    items: List[Dict[str, str]] = []

    if soil_report.get("nitrogen_status") == "low":
        items.append(
            {
                "key": "nitrogen",
                "title": "Azote (N)",
                "priority": "Élevée",
                "icon": "🌱",
                "action": "Ajouter un engrais riche en azote (urée, compost enrichi).",
                "reason": "Azote insuffisant — risque de ralentissement végétatif.",
            }
        )
    if soil_report.get("phosphorus_status") == "low":
        items.append(
            {
                "key": "phosphorus",
                "title": "Phosphore (P)",
                "priority": "Élevée",
                "icon": "🌿",
                "action": "Ajouter une source de phosphore (superphosphate, fumier composté).",
                "reason": "Phosphore bas — développement racinaire et floraison limités.",
            }
        )
    if soil_report.get("potassium_status") == "low":
        items.append(
            {
                "key": "potassium",
                "title": "Potassium (K)",
                "priority": "Moyenne",
                "icon": "🍅",
                "action": "Ajouter une source de potassium (sulfate de potasse, cendres de bois).",
                "reason": "Potassium insuffisant — qualité des fruits et résistance au stress.",
            }
        )
    if soil_report.get("ph_status") == "acidic":
        items.append(
            {
                "key": "ph_acidic",
                "title": "pH acide",
                "priority": "Moyenne",
                "icon": "⚗️",
                "action": "Appliquer de la chaux agricole pour augmenter le pH.",
                "reason": "Sol trop acide — disponibilité des nutriments réduite.",
            }
        )
    elif soil_report.get("ph_status") == "alkaline":
        items.append(
            {
                "key": "ph_alkaline",
                "title": "pH alcalin",
                "priority": "Moyenne",
                "icon": "⚗️",
                "action": "Ajouter soufre ou matière organique pour réduire le pH.",
                "reason": "Sol trop basique — carences en fer et manganèse possibles.",
            }
        )
    if soil_report.get("soil_moisture_status") == "low":
        items.append(
            {
                "key": "moisture_low",
                "title": "Humidité du sol",
                "priority": "Élevée",
                "icon": "💧",
                "action": "Augmenter la fréquence d'irrigation et pailler le sol.",
                "reason": "Humidité basse — stress hydrique sur la culture.",
            }
        )
    elif soil_report.get("soil_moisture_status") == "high":
        items.append(
            {
                "key": "moisture_high",
                "title": "Humidité du sol",
                "priority": "Moyenne",
                "icon": "💧",
                "action": "Améliorer le drainage et réduire l'irrigation.",
                "reason": "Sol trop humide — risque d'asphyxie racinaire.",
            }
        )

    if not items:
        items.append(
            {
                "key": "balanced",
                "title": "Sol équilibré",
                "priority": "Faible",
                "icon": "✅",
                "action": "Maintenir le plan de fertilisation actuel.",
                "reason": "Tous les indicateurs sont dans les plages optimales.",
            }
        )

    return {
        "crop_type": crop_type,
        "recommendations": [item["action"] for item in items],
        "items": items,
        "count": len(items),
    }


def estimate_daily_water_need_l_m2(
    temp_c: float,
    humidity_pct: float,
    wind_kmh: float,
    rain_mm: float,
    crop_stage: str = "vegetative",
) -> float:
    stage_factor = {
        "seedling": 0.7,
        "vegetative": 1.0,
        "flowering": 1.2,
        "fruiting": 1.3,
        "mature": 0.9,
    }.get(crop_stage, 1.0)
    evap_signal = max(0.0, (0.08 * temp_c) + (0.03 * wind_kmh) - (0.02 * (humidity_pct / 10.0)))
    baseline = 2.5 + evap_signal
    adjusted = baseline * stage_factor - (0.6 * max(0.0, rain_mm))
    return round(max(0.0, adjusted), 2)


def optimize_irrigation_schedule(
    soil_moisture_pct: float,
    water_need_l_m2: float,
    irrigation_efficiency: float = 0.85,
    target_moisture_pct: float = 35.0,
) -> Dict[str, Any]:
    moisture_gap = max(0.0, target_moisture_pct - soil_moisture_pct)
    correction_l_m2 = moisture_gap * 0.15
    gross_need = round((water_need_l_m2 + correction_l_m2) / irrigation_efficiency, 2)
    if soil_moisture_pct < 20:
        frequency = "quotidien"
    elif soil_moisture_pct < 30:
        frequency = "tous les 2 jours"
    else:
        frequency = "tous les 3 jours"
    return {
        "recommended_l_m2": gross_need,
        "frequency": frequency,
        "target_moisture_pct": target_moisture_pct,
    }
