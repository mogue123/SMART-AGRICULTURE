"""
Authentification SmartAgri — rôles Agriculteur / Partenaire et partage de données.
"""
from __future__ import annotations

import hashlib
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

_ROOT = Path(__file__).resolve().parent
DB_PATH = _ROOT / "data" / "auth.db"

ROLES = ("agriculteur", "partenaire")
ROLE_LABELS = {
    "agriculteur": "Agriculteur",
    "partenaire": "Partenaire",
}

SHARABLE_MODULES: Dict[str, str] = {
    "meteo": "Méteo",
    "sol": "Recommandation Fertilisation",
    "eau": "Irrigation Optimisée",
    "ia": "Santé Cultures",
}

_DEMO_USERS = [
    {
        "email": "agriculteur@smartagri.fr",
        "password": "agriculteur",
        "role": "agriculteur",
        "display_name": "Jean Dupont",
        "entity": "Exploitation Les Oliviers",
    },
    {
        "email": "partenaire@smartagri.fr",
        "password": "partenaire",
        "role": "partenaire",
        "display_name": "AgriConseil SARL",
        "entity": "AgriConseil SARL",
    },
]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _hash_password(email: str, password: str) -> str:
    payload = f"{email.strip().lower()}::{password}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def init_auth_db() -> Path:
    with _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('agriculteur', 'partenaire')),
                display_name TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS partner_shares (
                farmer_id INTEGER NOT NULL,
                partner_id INTEGER NOT NULL,
                module_id TEXT NOT NULL,
                enabled INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (farmer_id, partner_id, module_id),
                FOREIGN KEY (farmer_id) REFERENCES users(id),
                FOREIGN KEY (partner_id) REFERENCES users(id)
            );
            CREATE INDEX IF NOT EXISTS idx_shares_partner ON partner_shares(partner_id);
            """
        )
        try:
            conn.execute("ALTER TABLE users ADD COLUMN entity TEXT NOT NULL DEFAULT ''")
        except sqlite3.OperationalError:
            pass
        try:
            conn.execute(
                "ALTER TABLE users ADD COLUMN profile_visibility TEXT NOT NULL DEFAULT 'private'"
            )
        except sqlite3.OperationalError:
            pass
        for col, ddl in (
            ("siret", "TEXT NOT NULL DEFAULT ''"),
            ("contact_phone", "TEXT NOT NULL DEFAULT ''"),
            ("contact_email", "TEXT NOT NULL DEFAULT ''"),
            ("contact_address", "TEXT NOT NULL DEFAULT ''"),
        ):
            try:
                conn.execute(f"ALTER TABLE users ADD COLUMN {col} {ddl}")
            except sqlite3.OperationalError:
                pass
    seed_demo_users()
    return DB_PATH


def seed_demo_users() -> None:
    with _connect() as conn:
        for demo in _DEMO_USERS:
            email = demo["email"].lower()
            exists = conn.execute(
                "SELECT 1 FROM users WHERE email = ?", (email,)
            ).fetchone()
            if exists:
                continue
            conn.execute(
                """
                INSERT INTO users (email, password_hash, role, display_name, entity, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    email,
                    _hash_password(email, demo["password"]),
                    demo["role"],
                    demo["display_name"],
                    demo.get("entity", ""),
                    _utc_now_iso(),
                ),
            )


def register_user(
    email: str,
    password: str,
    role: str,
    display_name: str,
    entity: str = "",
    *,
    siret: str = "",
    contact_phone: str = "",
    contact_email: str = "",
    contact_address: str = "",
) -> tuple[bool, str]:
    init_auth_db()
    email_n = email.strip().lower()
    if not email_n or "@" not in email_n:
        return False, "Adresse e-mail invalide."
    if len(password) < 4:
        return False, "Mot de passe trop court (4 caractères minimum)."
    if role not in ROLES:
        return False, "Rôle invalide."
    name = display_name.strip() or email_n.split("@")[0]
    org = entity.strip()
    siret_n = "".join(ch for ch in siret if ch.isdigit())
    phone = contact_phone.strip()
    c_email = contact_email.strip().lower()
    address = contact_address.strip()

    if role == "partenaire":
        if not org:
            return False, "Le nom de l'entité est requis pour un compte partenaire."
        if len(siret_n) != 14:
            return False, "Le SIRET doit comporter 14 chiffres."
        if not phone:
            return False, "Le numéro de téléphone de contact est requis."
        if not c_email or "@" not in c_email:
            return False, "L'e-mail de contact est invalide."
        if not address:
            return False, "L'adresse du siège est requise."
    else:
        org = siret_n = phone = c_email = address = ""

    try:
        with _connect() as conn:
            conn.execute(
                """
                INSERT INTO users (
                    email, password_hash, role, display_name, entity,
                    siret, contact_phone, contact_email, contact_address, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    email_n,
                    _hash_password(email_n, password),
                    role,
                    name,
                    org,
                    siret_n,
                    phone,
                    c_email,
                    address,
                    _utc_now_iso(),
                ),
            )
        return True, "Compte créé. Vous pouvez vous connecter."
    except sqlite3.IntegrityError:
        return False, "Cet e-mail est déjà utilisé."


def authenticate(email: str, password: str) -> Optional[Dict[str, Any]]:
    init_auth_db()
    email_n = email.strip().lower()
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE email = ?", (email_n,)
        ).fetchone()
    if not row:
        return None
    if row["password_hash"] != _hash_password(email_n, password):
        return None
    return _row_to_user(row)


def get_user_by_id(user_id: int) -> Optional[Dict[str, Any]]:
    init_auth_db()
    with _connect() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return _row_to_user(row) if row else None


def list_users_by_role(role: str) -> List[Dict[str, Any]]:
    init_auth_db()
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM users WHERE role = ? ORDER BY display_name",
            (role,),
        ).fetchall()
    return [_row_to_user(r) for r in rows]


def _row_to_user(row: sqlite3.Row) -> Dict[str, Any]:
    keys = row.keys()
    visibility = "private"
    if "profile_visibility" in keys and row["profile_visibility"]:
        visibility = str(row["profile_visibility"])
    if visibility not in ("private", "public"):
        visibility = "private"
    return {
        "id": int(row["id"]),
        "email": str(row["email"]),
        "role": str(row["role"]),
        "display_name": str(row["display_name"]),
        "entity": str(row["entity"]) if "entity" in keys else "",
        "siret": str(row["siret"]) if "siret" in keys else "",
        "contact_phone": str(row["contact_phone"]) if "contact_phone" in keys else "",
        "contact_email": str(row["contact_email"]) if "contact_email" in keys else "",
        "contact_address": str(row["contact_address"]) if "contact_address" in keys else "",
        "profile_visibility": visibility,
        "created_at": str(row["created_at"]),
    }


def get_farmer_profile_visibility(farmer_id: int) -> str:
    init_auth_db()
    with _connect() as conn:
        row = conn.execute(
            "SELECT profile_visibility FROM users WHERE id = ? AND role = 'agriculteur'",
            (farmer_id,),
        ).fetchone()
    if not row:
        return "private"
    vis = str(row["profile_visibility"] or "private")
    return vis if vis in ("private", "public") else "private"


def set_farmer_profile_visibility(farmer_id: int, visibility: str) -> None:
    if visibility not in ("private", "public"):
        return
    init_auth_db()
    with _connect() as conn:
        conn.execute(
            "UPDATE users SET profile_visibility = ? WHERE id = ? AND role = 'agriculteur'",
            (visibility, farmer_id),
        )


def revoke_all_shares_for_farmer(farmer_id: int) -> None:
    init_auth_db()
    with _connect() as conn:
        conn.execute(
            """
            UPDATE partner_shares SET enabled = 0, updated_at = ?
            WHERE farmer_id = ?
            """,
            (_utc_now_iso(), farmer_id),
        )


def is_farmer_visible_to_partners(farmer_id: int) -> bool:
    return get_farmer_profile_visibility(farmer_id) == "public"


def is_module_shared(farmer_id: int, partner_id: int, module_id: str) -> bool:
    init_auth_db()
    with _connect() as conn:
        row = conn.execute(
            """
            SELECT enabled FROM partner_shares
            WHERE farmer_id = ? AND partner_id = ? AND module_id = ?
            """,
            (farmer_id, partner_id, module_id),
        ).fetchone()
    return bool(row and row["enabled"])


def set_module_share(
    farmer_id: int, partner_id: int, module_id: str, enabled: bool
) -> None:
    if module_id not in SHARABLE_MODULES:
        return
    if enabled and not is_farmer_visible_to_partners(farmer_id):
        return
    init_auth_db()
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO partner_shares (farmer_id, partner_id, module_id, enabled, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(farmer_id, partner_id, module_id)
            DO UPDATE SET enabled = excluded.enabled, updated_at = excluded.updated_at
            """,
            (farmer_id, partner_id, module_id, 1 if enabled else 0, _utc_now_iso()),
        )


def get_farmer_shares_for_partner(farmer_id: int, partner_id: int) -> Dict[str, bool]:
    init_auth_db()
    result = {mid: False for mid in SHARABLE_MODULES}
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT module_id, enabled FROM partner_shares
            WHERE farmer_id = ? AND partner_id = ?
            """,
            (farmer_id, partner_id),
        ).fetchall()
    for row in rows:
        result[str(row["module_id"])] = bool(row["enabled"])
    return result


def list_partner_shares_for_farmer(farmer_id: int) -> List[Dict[str, Any]]:
    """Liste des partenaires et modules partagés pour un agriculteur."""
    partners = list_users_by_role("partenaire")
    out: List[Dict[str, Any]] = []
    for partner in partners:
        shares = get_farmer_shares_for_partner(farmer_id, partner["id"])
        out.append({**partner, "shares": shares})
    return out


def list_farmers_sharing_with_partner(partner_id: int) -> List[Dict[str, Any]]:
    """Agriculteurs au profil public ayant au moins un module partagé avec ce partenaire."""
    init_auth_db()
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT DISTINCT u.id, u.email, u.display_name, u.entity, u.profile_visibility
            FROM users u
            JOIN partner_shares ps ON ps.farmer_id = u.id
            WHERE ps.partner_id = ? AND ps.enabled = 1 AND u.role = 'agriculteur'
              AND COALESCE(u.profile_visibility, 'private') = 'public'
            ORDER BY u.display_name
            """,
            (partner_id,),
        ).fetchall()
    farmers: List[Dict[str, Any]] = []
    for row in rows:
        fid = int(row["id"])
        shares = get_farmer_shares_for_partner(fid, partner_id)
        farmers.append(
            {
                "id": fid,
                "email": str(row["email"]),
                "display_name": str(row["display_name"]),
                "entity": str(row["entity"] or ""),
                "profile_visibility": "public",
                "shares": shares,
            }
        )
    return farmers


def list_public_farmers_for_partner(partner_id: int) -> List[Dict[str, Any]]:
    """Agriculteurs au profil public (visibles par le partenaire, partage optionnel)."""
    init_auth_db()
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT id, email, display_name, entity
            FROM users
            WHERE role = 'agriculteur'
              AND COALESCE(profile_visibility, 'private') = 'public'
            ORDER BY display_name
            """,
        ).fetchall()
    farmers: List[Dict[str, Any]] = []
    for row in rows:
        fid = int(row["id"])
        shares = get_farmer_shares_for_partner(fid, partner_id)
        farmers.append(
            {
                "id": fid,
                "email": str(row["email"]),
                "display_name": str(row["display_name"]),
                "entity": str(row["entity"] or ""),
                "profile_visibility": "public",
                "shares": shares,
            }
        )
    return farmers


def get_enabled_modules_for_pair(farmer_id: int, partner_id: int) -> List[str]:
    shares = get_farmer_shares_for_partner(farmer_id, partner_id)
    return [mid for mid, on in shares.items() if on]
