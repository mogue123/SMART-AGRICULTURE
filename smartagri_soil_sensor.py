"""
Flux capteur sol simulé → base SQLite dédiée → lecture API.

Simule des relevés envoyés par un capteur terrain (humidité, NPK, pH)
vers une base `data/soil_sensors.db`, consommée par l'interface Streamlit.
"""
from __future__ import annotations

import random
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

_ROOT = Path(__file__).resolve().parent
DB_PATH = _ROOT / "data" / "soil_sensors.db"

DEFAULT_SENSOR_ID = "CAPTEUR-PARCELLE-01"

# Profil « sol en déficit » : déclenche plusieurs recommandations API (N, P, K, pH, humidité).
_SEED_READING: Dict[str, float] = {
    "soil_moisture_pct": 20.5,
    "nitrogen_ppm": 12.0,
    "phosphorus_ppm": 11.0,
    "potassium_ppm": 95.0,
    "ph": 5.45,
    "temperature_c": 24.5,
    "battery_pct": 87.0,
}

# Marche aléatoire resserrée autour du profil déficit (capteur démo).
_DEMO_DEFICIT_BOUNDS: Dict[str, tuple[float, float, float]] = {
    "soil_moisture_pct": (18.0, 24.5, 0.7),
    "nitrogen_ppm": (10.0, 17.5, 0.5),
    "phosphorus_ppm": (9.0, 14.5, 0.4),
    "potassium_ppm": (85.0, 118.0, 1.8),
    "ph": (5.3, 5.75, 0.03),
    "temperature_c": (20.0, 28.0, 0.35),
    "battery_pct": (70.0, 95.0, 0.25),
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_soil_db() -> Path:
    """Crée les tables capteurs / relevés si nécessaire."""
    with _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sensors (
                sensor_id TEXT PRIMARY KEY,
                parcel_name TEXT NOT NULL,
                crop_type TEXT NOT NULL,
                latitude REAL,
                longitude REAL,
                active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS soil_readings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sensor_id TEXT NOT NULL,
                recorded_at TEXT NOT NULL,
                soil_moisture_pct REAL NOT NULL,
                nitrogen_ppm REAL NOT NULL,
                phosphorus_ppm REAL NOT NULL,
                potassium_ppm REAL NOT NULL,
                ph REAL NOT NULL,
                temperature_c REAL,
                battery_pct REAL,
                signal_strength INTEGER,
                source TEXT NOT NULL DEFAULT 'simulated',
                FOREIGN KEY (sensor_id) REFERENCES sensors(sensor_id)
            );

            CREATE INDEX IF NOT EXISTS idx_soil_readings_sensor_time
                ON soil_readings(sensor_id, recorded_at DESC);
            """
        )
    return DB_PATH


def register_sensor(
    sensor_id: str,
    parcel_name: str,
    crop_type: str,
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
) -> Dict[str, Any]:
    """Enregistre ou met à jour un capteur terrain."""
    init_soil_db()
    created_at = _utc_now_iso()
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO sensors (sensor_id, parcel_name, crop_type, latitude, longitude, active, created_at)
            VALUES (?, ?, ?, ?, ?, 1, ?)
            ON CONFLICT(sensor_id) DO UPDATE SET
                parcel_name = excluded.parcel_name,
                crop_type = excluded.crop_type,
                latitude = excluded.latitude,
                longitude = excluded.longitude,
                active = 1
            """,
            (sensor_id, parcel_name, crop_type, latitude, longitude, created_at),
        )
    return get_sensor(sensor_id) or {}


def get_sensor(sensor_id: str) -> Optional[Dict[str, Any]]:
    init_soil_db()
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM sensors WHERE sensor_id = ?",
            (sensor_id,),
        ).fetchone()
    return dict(row) if row else None


def list_sensors() -> List[Dict[str, Any]]:
    init_soil_db()
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM sensors WHERE active = 1 ORDER BY sensor_id"
        ).fetchall()
    return [dict(r) for r in rows]


def _random_walk(value: float, low: float, high: float, step: float) -> float:
    delta = random.uniform(-step, step)
    return round(max(low, min(high, value + delta)), 2)


def simulate_reading_payload(sensor_id: str) -> Dict[str, Any]:
    """Génère un relevé réaliste (comme un capteur IoT)."""
    bounds = _DEMO_DEFICIT_BOUNDS
    latest = get_latest_reading(sensor_id)
    base = dict(_SEED_READING)
    if latest:
        for key in bounds:
            if latest.get(key) is not None:
                base[key] = float(latest[key])

    payload: Dict[str, Any] = {"sensor_id": sensor_id, "source": "simulated"}
    for field, (low, high, step) in bounds.items():
        payload[field] = _random_walk(float(base[field]), low, high, step)

    payload["signal_strength"] = random.randint(62, 99)
    payload["recorded_at"] = _utc_now_iso()
    return payload


def seed_deficit_scenario(sensor_id: str = DEFAULT_SENSOR_ID) -> Dict[str, Any]:
    """Injecte un relevé « sol en déficit » pour illustrer plusieurs recommandations API."""
    init_soil_db()
    register_sensor(sensor_id, "Parcelle démo — Serre A", "Tomate")
    payload = dict(_SEED_READING)
    payload.update(
        {
            "sensor_id": sensor_id,
            "recorded_at": _utc_now_iso(),
            "signal_strength": 93,
            "source": "simulated",
        }
    )
    return post_reading(payload)


def post_reading(payload: Dict[str, Any]) -> Dict[str, Any]:
    """API d'ingestion : enregistre un relevé capteur en base."""
    init_soil_db()
    sensor_id = str(payload["sensor_id"])
    if not get_sensor(sensor_id):
        raise ValueError(f"Capteur inconnu : {sensor_id}")

    recorded_at = payload.get("recorded_at") or _utc_now_iso()
    with _connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO soil_readings (
                sensor_id, recorded_at,
                soil_moisture_pct, nitrogen_ppm, phosphorus_ppm, potassium_ppm, ph,
                temperature_c, battery_pct, signal_strength, source
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sensor_id,
                recorded_at,
                float(payload["soil_moisture_pct"]),
                float(payload["nitrogen_ppm"]),
                float(payload["phosphorus_ppm"]),
                float(payload["potassium_ppm"]),
                float(payload["ph"]),
                payload.get("temperature_c"),
                payload.get("battery_pct"),
                payload.get("signal_strength"),
                str(payload.get("source", "simulated")),
            ),
        )
        reading_id = cur.lastrowid

    reading = get_reading_by_id(int(reading_id))
    return reading or {}


def get_reading_by_id(reading_id: int) -> Optional[Dict[str, Any]]:
    init_soil_db()
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM soil_readings WHERE id = ?",
            (reading_id,),
        ).fetchone()
    return dict(row) if row else None


def get_latest_reading(sensor_id: str) -> Optional[Dict[str, Any]]:
    """Dernier relevé stocké pour un capteur."""
    init_soil_db()
    with _connect() as conn:
        row = conn.execute(
            """
            SELECT * FROM soil_readings
            WHERE sensor_id = ?
            ORDER BY recorded_at DESC, id DESC
            LIMIT 1
            """,
            (sensor_id,),
        ).fetchone()
    return dict(row) if row else None


def get_reading_history(sensor_id: str, limit: int = 24) -> List[Dict[str, Any]]:
    init_soil_db()
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT * FROM soil_readings
            WHERE sensor_id = ?
            ORDER BY recorded_at DESC, id DESC
            LIMIT ?
            """,
            (sensor_id, limit),
        ).fetchall()
    return [dict(r) for r in rows]


def simulate_and_ingest(sensor_id: str) -> Dict[str, Any]:
    """Simule l'envoi capteur → API → base de données."""
    payload = simulate_reading_payload(sensor_id)
    return post_reading(payload)


def ensure_demo_sensor(
    sensor_id: str = DEFAULT_SENSOR_ID,
    parcel_name: str = "Parcelle démo — Serre A",
    crop_type: str = "Tomate",
) -> Dict[str, Any]:
    """Capteur de démonstration + premier relevé si la base est vide."""
    init_soil_db()
    sensor = register_sensor(sensor_id, parcel_name, crop_type)
    if not get_latest_reading(sensor_id):
        seed = dict(_SEED_READING)
        seed.update(
            {
                "sensor_id": sensor_id,
                "recorded_at": _utc_now_iso(),
                "signal_strength": 91,
                "source": "simulated",
            }
        )
        post_reading(seed)
    return sensor
