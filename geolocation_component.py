"""Composant Streamlit local pour la géolocalisation navigateur (sans dépendance externe)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import streamlit.components.v1 as components

_COMPONENT_PATH = Path(__file__).resolve().parent / "components" / "geolocation"
_geolocation_component = components.declare_component(
    "smartagri_geolocation",
    path=str(_COMPONENT_PATH),
)


def get_geolocation(component_key: Optional[str] = None) -> Optional[Dict[str, Any]]:
    key = component_key or "smartagri_geolocation"
    return _geolocation_component(key=key, default=None)
