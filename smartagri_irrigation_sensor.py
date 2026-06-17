"""
Flux capteurs IoT irrigation simulés → base SQLite dédiée.

Types de capteurs :
- station météo (température, humidité air, vent)
- pluviomètre (pluie)
- humidité sol
Chaque type écrit dans sa table ; un snapshot agrège les derniers relevés par parcelle.
"""
from __future__ import annotations

import random
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

_ROOT = Path(__file__).resolve().parent
DB_PATH = _ROOT / "data" / "irrigation_sensors.db"

DEFAULT_PARCEL_ID = "PARCELLE-IRRIGATION-01"

SENSOR_WEATHER = "CAPTEUR-METEO-01"
SENSOR_RAIN = "CAPTEUR-PLUIE-01"
SENSOR_SOIL = "CAPTEUR-SOL-HUM-01"

_SEED_WEATHER = {"temperature_c": 31.0, "humidity_pct": 35.0, "wind_kmh": 18.0}
_SEED_RAIN = {"rain_mm": 0.0}
_SEED_SOIL = {"soil_moisture_pct": 22.0}

_BOUNDS: Dict[str, Dict[str, tuple[float, float, float]]] = {
    "weather": {
        "temperature_c": (26.0, 36.0, 0.45),
        "humidity_pct": (28.0, 55.0, 1.2),
        "wind_kmh": (8.0, 28.0, 0.9),
    },
    "rain": {"rain_mm": (0.0, 4.5, 0.35)},
    "soil": {"soil_moisture_pct": (18.0, 28.0, 0.65)},
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_irrigation_db() -> Path:
    with _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS irrigation_sensors (
                sensor_id TEXT PRIMARY KEY,
                sensor_type TEXT NOT NULL,
                parcel_id TEXT NOT NULL,
                label TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS parcel_settings (
                parcel_id TEXT PRIMARY KEY,
                parcel_name TEXT NOT NULL,
                crop_stage TEXT NOT NULL DEFAULT 'fruiting',
                irrigation_method TEXT NOT NULL DEFAULT 'drip',
                target_moisture_pct REAL NOT NULL DEFAULT 35.0,
                irrigation_efficiency REAL NOT NULL DEFAULT 0.9,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS weather_readings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sensor_id TEXT NOT NULL,
                parcel_id TEXT NOT NULL,
                recorded_at TEXT NOT NULL,
                temperature_c REAL NOT NULL,
                humidity_pct REAL NOT NULL,
                wind_kmh REAL NOT NULL,
                battery_pct REAL,
                signal_strength INTEGER,
                source TEXT NOT NULL DEFAULT 'simulated'
            );

            CREATE TABLE IF NOT EXISTS rain_readings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sensor_id TEXT NOT NULL,
                parcel_id TEXT NOT NULL,
                recorded_at TEXT NOT NULL,
                rain_mm REAL NOT NULL,
                battery_pct REAL,
                signal_strength INTEGER,
                source TEXT NOT NULL DEFAULT 'simulated'
            );

            CREATE TABLE IF NOT EXISTS soil_moisture_readings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sensor_id TEXT NOT NULL,
                parcel_id TEXT NOT NULL,
                recorded_at TEXT NOT NULL,
                soil_moisture_pct REAL NOT NULL,
                battery_pct REAL,
                signal_strength INTEGER,
                source TEXT NOT NULL DEFAULT 'simulated'
            );

            CREATE INDEX IF NOT EXISTS idx_weather_parcel_time
                ON weather_readings(parcel_id, recorded_at DESC);
            CREATE INDEX IF NOT EXISTS idx_rain_parcel_time
                ON rain_readings(parcel_id, recorded_at DESC);
            CREATE INDEX IF NOT EXISTS idx_soil_moisture_parcel_time
                ON soil_moisture_readings(parcel_id, recorded_at DESC);
            """
        )
    return DB_PATH


def _random_walk(value: float, low: float, high: float, step: float) -> float:
    delta = random.uniform(-step, step)
    return round(max(low, min(high, value + delta)), 2)


def register_sensor(
    sensor_id: str,
    sensor_type: str,
    parcel_id: str,
    label: str,
) -> Dict[str, Any]:
    init_irrigation_db()
    created_at = _utc_now_iso()
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO irrigation_sensors (sensor_id, sensor_type, parcel_id, label, active, created_at)
            VALUES (?, ?, ?, ?, 1, ?)
            ON CONFLICT(sensor_id) DO UPDATE SET
                sensor_type = excluded.sensor_type,
                parcel_id = excluded.parcel_id,
                label = excluded.label,
                active = 1
            """,
            (sensor_id, sensor_type, parcel_id, label, created_at),
        )
    row = _get_sensor(sensor_id)
    return dict(row) if row else {}


def _get_sensor(sensor_id: str) -> Optional[sqlite3.Row]:
    init_irrigation_db()
    with _connect() as conn:
        return conn.execute(
            "SELECT * FROM irrigation_sensors WHERE sensor_id = ?",
            (sensor_id,),
        ).fetchone()


def list_sensors(parcel_id: Optional[str] = None) -> List[Dict[str, Any]]:
    init_irrigation_db()
    with _connect() as conn:
        if parcel_id:
            rows = conn.execute(
                "SELECT * FROM irrigation_sensors WHERE active = 1 AND parcel_id = ? ORDER BY sensor_type",
                (parcel_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM irrigation_sensors WHERE active = 1 ORDER BY parcel_id, sensor_type"
            ).fetchall()
    return [dict(r) for r in rows]


def upsert_parcel_settings(
    parcel_id: str,
    parcel_name: str,
    crop_stage: str = "fruiting",
    irrigation_method: str = "drip",
    target_moisture_pct: float = 35.0,
    irrigation_efficiency: float = 0.9,
) -> Dict[str, Any]:
    init_irrigation_db()
    updated_at = _utc_now_iso()
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO parcel_settings (
                parcel_id, parcel_name, crop_stage, irrigation_method,
                target_moisture_pct, irrigation_efficiency, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(parcel_id) DO UPDATE SET
                parcel_name = excluded.parcel_name,
                crop_stage = excluded.crop_stage,
                irrigation_method = excluded.irrigation_method,
                target_moisture_pct = excluded.target_moisture_pct,
                irrigation_efficiency = excluded.irrigation_efficiency,
                updated_at = excluded.updated_at
            """,
            (
                parcel_id,
                parcel_name,
                crop_stage,
                irrigation_method,
                target_moisture_pct,
                irrigation_efficiency,
                updated_at,
            ),
        )
    return get_parcel_settings(parcel_id) or {}


def get_parcel_settings(parcel_id: str) -> Optional[Dict[str, Any]]:
    init_irrigation_db()
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM parcel_settings WHERE parcel_id = ?",
            (parcel_id,),
        ).fetchone()
    return dict(row) if row else None


def list_parcels() -> List[Dict[str, Any]]:
    init_irrigation_db()
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM parcel_settings ORDER BY parcel_id"
        ).fetchall()
    return [dict(r) for r in rows]


def _latest_row(table: str, parcel_id: str) -> Optional[Dict[str, Any]]:
    init_irrigation_db()
    with _connect() as conn:
        row = conn.execute(
            f"""
            SELECT * FROM {table}
            WHERE parcel_id = ?
            ORDER BY recorded_at DESC, id DESC
            LIMIT 1
            """,
            (parcel_id,),
        ).fetchone()
    return dict(row) if row else None


def post_weather_reading(payload: Dict[str, Any]) -> Dict[str, Any]:
    init_irrigation_db()
    with _connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO weather_readings (
                sensor_id, parcel_id, recorded_at,
                temperature_c, humidity_pct, wind_kmh,
                battery_pct, signal_strength, source
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                payload["sensor_id"],
                payload["parcel_id"],
                payload.get("recorded_at") or _utc_now_iso(),
                float(payload["temperature_c"]),
                float(payload["humidity_pct"]),
                float(payload["wind_kmh"]),
                payload.get("battery_pct"),
                payload.get("signal_strength"),
                str(payload.get("source", "simulated")),
            ),
        )
        row_id = cur.lastrowid
    with _connect() as conn:
        row = conn.execute("SELECT * FROM weather_readings WHERE id = ?", (row_id,)).fetchone()
    return dict(row) if row else {}


def post_rain_reading(payload: Dict[str, Any]) -> Dict[str, Any]:
    init_irrigation_db()
    with _connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO rain_readings (
                sensor_id, parcel_id, recorded_at, rain_mm,
                battery_pct, signal_strength, source
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                payload["sensor_id"],
                payload["parcel_id"],
                payload.get("recorded_at") or _utc_now_iso(),
                float(payload["rain_mm"]),
                payload.get("battery_pct"),
                payload.get("signal_strength"),
                str(payload.get("source", "simulated")),
            ),
        )
        row_id = cur.lastrowid
    with _connect() as conn:
        row = conn.execute("SELECT * FROM rain_readings WHERE id = ?", (row_id,)).fetchone()
    return dict(row) if row else {}


def post_soil_moisture_reading(payload: Dict[str, Any]) -> Dict[str, Any]:
    init_irrigation_db()
    with _connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO soil_moisture_readings (
                sensor_id, parcel_id, recorded_at, soil_moisture_pct,
                battery_pct, signal_strength, source
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                payload["sensor_id"],
                payload["parcel_id"],
                payload.get("recorded_at") or _utc_now_iso(),
                float(payload["soil_moisture_pct"]),
                payload.get("battery_pct"),
                payload.get("signal_strength"),
                str(payload.get("source", "simulated")),
            ),
        )
        row_id = cur.lastrowid
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM soil_moisture_readings WHERE id = ?", (row_id,)
        ).fetchone()
    return dict(row) if row else {}


def _simulate_weather_payload(parcel_id: str) -> Dict[str, Any]:
    latest = _latest_row("weather_readings", parcel_id)
    base = dict(_SEED_WEATHER)
    if latest:
        for k in _BOUNDS["weather"]:
            if latest.get(k) is not None:
                base[k] = float(latest[k])
    payload: Dict[str, Any] = {
        "sensor_id": SENSOR_WEATHER,
        "parcel_id": parcel_id,
        "source": "simulated",
        "recorded_at": _utc_now_iso(),
        "battery_pct": round(random.uniform(72.0, 96.0), 1),
        "signal_strength": random.randint(65, 99),
    }
    for field, (low, high, step) in _BOUNDS["weather"].items():
        payload[field] = _random_walk(float(base[field]), low, high, step)
    return payload


def _simulate_rain_payload(parcel_id: str) -> Dict[str, Any]:
    latest = _latest_row("rain_readings", parcel_id)
    base = dict(_SEED_RAIN)
    if latest and latest.get("rain_mm") is not None:
        base["rain_mm"] = float(latest["rain_mm"])
    low, high, step = _BOUNDS["rain"]["rain_mm"]
    return {
        "sensor_id": SENSOR_RAIN,
        "parcel_id": parcel_id,
        "source": "simulated",
        "recorded_at": _utc_now_iso(),
        "rain_mm": _random_walk(float(base["rain_mm"]), low, high, step),
        "battery_pct": round(random.uniform(70.0, 95.0), 1),
        "signal_strength": random.randint(60, 98),
    }


def _simulate_soil_payload(parcel_id: str) -> Dict[str, Any]:
    latest = _latest_row("soil_moisture_readings", parcel_id)
    base = dict(_SEED_SOIL)
    if latest and latest.get("soil_moisture_pct") is not None:
        base["soil_moisture_pct"] = float(latest["soil_moisture_pct"])
    low, high, step = _BOUNDS["soil"]["soil_moisture_pct"]
    return {
        "sensor_id": SENSOR_SOIL,
        "parcel_id": parcel_id,
        "source": "simulated",
        "recorded_at": _utc_now_iso(),
        "soil_moisture_pct": _random_walk(float(base["soil_moisture_pct"]), low, high, step),
        "battery_pct": round(random.uniform(68.0, 94.0), 1),
        "signal_strength": random.randint(62, 97),
    }


def simulate_and_ingest_all(parcel_id: str = DEFAULT_PARCEL_ID) -> Dict[str, Any]:
    """Simule l'envoi simultané des 3 capteurs IoT vers leurs tables dédiées."""
    weather = post_weather_reading(_simulate_weather_payload(parcel_id))
    rain = post_rain_reading(_simulate_rain_payload(parcel_id))
    soil = post_soil_moisture_reading(_simulate_soil_payload(parcel_id))
    return {"weather": weather, "rain": rain, "soil": soil}


def get_parcel_snapshot(parcel_id: str = DEFAULT_PARCEL_ID) -> Optional[Dict[str, Any]]:
    """Agrège les derniers relevés de chaque capteur pour la parcelle."""
    settings = get_parcel_settings(parcel_id)
    weather = _latest_row("weather_readings", parcel_id)
    rain = _latest_row("rain_readings", parcel_id)
    soil = _latest_row("soil_moisture_readings", parcel_id)
    if not (weather and rain and soil):
        return None
    return {
        "parcel_id": parcel_id,
        "settings": settings or {},
        "weather": weather,
        "rain": rain,
        "soil": soil,
        "sensors": list_sensors(parcel_id),
    }


def get_reading_history(parcel_id: str, limit: int = 20) -> Dict[str, List[Dict[str, Any]]]:
    init_irrigation_db()
    with _connect() as conn:
        weather = conn.execute(
            """
            SELECT recorded_at, temperature_c, humidity_pct, wind_kmh
            FROM weather_readings WHERE parcel_id = ?
            ORDER BY recorded_at DESC LIMIT ?
            """,
            (parcel_id, limit),
        ).fetchall()
        rain = conn.execute(
            """
            SELECT recorded_at, rain_mm FROM rain_readings
            WHERE parcel_id = ? ORDER BY recorded_at DESC LIMIT ?
            """,
            (parcel_id, limit),
        ).fetchall()
        soil = conn.execute(
            """
            SELECT recorded_at, soil_moisture_pct FROM soil_moisture_readings
            WHERE parcel_id = ? ORDER BY recorded_at DESC LIMIT ?
            """,
            (parcel_id, limit),
        ).fetchall()
    return {
        "weather": [dict(r) for r in weather],
        "rain": [dict(r) for r in rain],
        "soil": [dict(r) for r in soil],
    }


def seed_demo_scenario(parcel_id: str = DEFAULT_PARCEL_ID) -> Dict[str, Any]:
    """Injecte un snapshot démo (fort besoin en eau, sol sec, peu de pluie)."""
    init_irrigation_db()
    upsert_parcel_settings(
        parcel_id,
        parcel_name="Parcelle démo — Irrigation tomates",
        crop_stage="fruiting",
        irrigation_method="drip",
    )
    register_sensor(SENSOR_WEATHER, "weather", parcel_id, "Station météo (température, air, vent)")
    register_sensor(SENSOR_RAIN, "rain", parcel_id, "Pluviomètre")
    register_sensor(SENSOR_SOIL, "soil_moisture", parcel_id, "Sonde humidité sol")
    ts = _utc_now_iso()
    weather = post_weather_reading(
        {
            "sensor_id": SENSOR_WEATHER,
            "parcel_id": parcel_id,
            "recorded_at": ts,
            "temperature_c": _SEED_WEATHER["temperature_c"],
            "humidity_pct": _SEED_WEATHER["humidity_pct"],
            "wind_kmh": _SEED_WEATHER["wind_kmh"],
            "battery_pct": 88.0,
            "signal_strength": 92,
            "source": "simulated",
        }
    )
    rain = post_rain_reading(
        {
            "sensor_id": SENSOR_RAIN,
            "parcel_id": parcel_id,
            "recorded_at": ts,
            "rain_mm": _SEED_RAIN["rain_mm"],
            "battery_pct": 86.0,
            "signal_strength": 90,
            "source": "simulated",
        }
    )
    soil = post_soil_moisture_reading(
        {
            "sensor_id": SENSOR_SOIL,
            "parcel_id": parcel_id,
            "recorded_at": ts,
            "soil_moisture_pct": _SEED_SOIL["soil_moisture_pct"],
            "battery_pct": 84.0,
            "signal_strength": 89,
            "source": "simulated",
        }
    )
    return {"weather": weather, "rain": rain, "soil": soil}


def ensure_demo_parcel(parcel_id: str = DEFAULT_PARCEL_ID) -> Dict[str, Any]:
    init_irrigation_db()
    settings = upsert_parcel_settings(
        parcel_id,
        parcel_name="Parcelle démo — Irrigation tomates",
        crop_stage="fruiting",
        irrigation_method="drip",
        target_moisture_pct=35.0,
        irrigation_efficiency=0.9,
    )
    register_sensor(SENSOR_WEATHER, "weather", parcel_id, "Station météo (température, air, vent)")
    register_sensor(SENSOR_RAIN, "rain", parcel_id, "Pluviomètre")
    register_sensor(SENSOR_SOIL, "soil_moisture", parcel_id, "Sonde humidité sol")

    if not get_parcel_snapshot(parcel_id):
        seed_demo_scenario(parcel_id)
    return settings
