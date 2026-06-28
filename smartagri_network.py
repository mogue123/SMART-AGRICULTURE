"""
SmartAgri — Mon réseau : messagerie agriculteur / partenaire.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import smartagri_auth as auth

_ROOT = Path(__file__).resolve().parent
DB_PATH = _ROOT / "data" / "network.db"
ATTACHMENTS_DIR = _ROOT / "data" / "network_attachments"

PRESENCE_LABELS = {
    "active": "Actif",
    "away": "Absent",
    "busy": "Occupé",
    "offline": "Hors ligne",
}

PRESENCE_COLORS = {
    "active": "#2d8f5a",
    "away": "#e6a817",
    "busy": "#c62828",
    "offline": "#9e9e9e",
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    ATTACHMENTS_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_network_db() -> Path:
    with _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS network_contacts (
                user_id INTEGER NOT NULL,
                contact_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (user_id, contact_id)
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sender_id INTEGER NOT NULL,
                recipient_id INTEGER NOT NULL,
                body TEXT NOT NULL DEFAULT '',
                attachment_name TEXT,
                attachment_path TEXT,
                created_at TEXT NOT NULL,
                read_at TEXT
            );
            CREATE TABLE IF NOT EXISTS user_presence (
                user_id INTEGER PRIMARY KEY,
                status TEXT NOT NULL DEFAULT 'offline',
                last_seen TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_messages_pair ON messages(sender_id, recipient_id);
            CREATE INDEX IF NOT EXISTS idx_messages_created ON messages(created_at DESC);
            """
        )
    return DB_PATH


def touch_presence(user_id: int, status: str = "active") -> None:
    if status not in PRESENCE_LABELS:
        status = "active"
    init_network_db()
    ts = _utc_now_iso()
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO user_presence (user_id, status, last_seen) VALUES (?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET status = excluded.status, last_seen = excluded.last_seen
            """,
            (user_id, status, ts),
        )


def get_presence(user_id: int) -> Dict[str, str]:
    init_network_db()
    with _connect() as conn:
        row = conn.execute(
            "SELECT status, last_seen FROM user_presence WHERE user_id = ?", (user_id,)
        ).fetchone()
    if not row:
        return {"status": "offline", "label": PRESENCE_LABELS["offline"], "last_seen": ""}
    status = str(row["status"])
    last_seen = str(row["last_seen"])
    try:
        seen_dt = datetime.fromisoformat(last_seen.replace("Z", "+00:00"))
        now = datetime.now(timezone.utc)
        delta_min = (now - seen_dt).total_seconds() / 60.0
        if delta_min > 30:
            status = "offline"
        elif delta_min > 5 and status == "active":
            status = "away"
    except Exception:
        pass
    return {
        "status": status,
        "label": PRESENCE_LABELS.get(status, status),
        "last_seen": last_seen,
    }


def list_contacts(user_id: int) -> List[Dict[str, Any]]:
    init_network_db()
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT contact_id, created_at FROM network_contacts
            WHERE user_id = ? ORDER BY created_at DESC
            """,
            (user_id,),
        ).fetchall()
    contacts: List[Dict[str, Any]] = []
    for row in rows:
        peer = auth.get_user_by_id(int(row["contact_id"]))
        if not peer:
            continue
        contacts.append(_enrich_peer(user_id, peer))
    return contacts


def _enrich_peer(user_id: int, peer: Dict[str, Any]) -> Dict[str, Any]:
    pid = int(peer["id"])
    presence = get_presence(pid)
    last_msg = _last_message_between(user_id, pid)
    unread = _unread_count(user_id, pid)
    return {
        **peer,
        "presence": presence,
        "last_message": last_msg,
        "unread_count": unread,
    }


def _pair_clause(user_a: int, user_b: int) -> Tuple[str, tuple[int, int, int, int]]:
    return (
        "((sender_id = ? AND recipient_id = ?) OR (sender_id = ? AND recipient_id = ?))",
        (user_a, user_b, user_b, user_a),
    )


def _last_message_between(user_a: int, user_b: int) -> Optional[Dict[str, Any]]:
    init_network_db()
    clause, params = _pair_clause(user_a, user_b)
    with _connect() as conn:
        row = conn.execute(
            f"""
            SELECT id, sender_id, recipient_id, body, attachment_name, created_at
            FROM messages WHERE {clause}
            ORDER BY created_at DESC LIMIT 1
            """,
            params,
        ).fetchone()
    return dict(row) if row else None


def _unread_count(user_id: int, peer_id: int) -> int:
    init_network_db()
    with _connect() as conn:
        row = conn.execute(
            """
            SELECT COUNT(*) AS n FROM messages
            WHERE recipient_id = ? AND sender_id = ? AND read_at IS NULL
            """,
            (user_id, peer_id),
        ).fetchone()
    return int(row["n"]) if row else 0


def count_unread_messages(user_id: int) -> int:
    """Nombre total de messages non lus pour l'utilisateur."""
    init_network_db()
    with _connect() as conn:
        row = conn.execute(
            """
            SELECT COUNT(*) AS n FROM messages
            WHERE recipient_id = ? AND read_at IS NULL
            """,
            (user_id,),
        ).fetchone()
    return int(row["n"]) if row else 0


def list_conversations(user_id: int) -> List[Dict[str, Any]]:
    """Contacts + fils récents (avec au moins un message)."""
    init_network_db()
    contacts = {int(c["id"]): c for c in list_contacts(user_id)}
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT DISTINCT
                CASE WHEN sender_id = ? THEN recipient_id ELSE sender_id END AS peer_id
            FROM messages
            WHERE sender_id = ? OR recipient_id = ?
            """,
            (user_id, user_id, user_id),
        ).fetchall()
    peer_ids = {int(r["peer_id"]) for r in rows}
    peer_ids.update(contacts.keys())
    conversations: List[Dict[str, Any]] = []
    for pid in peer_ids:
        peer = auth.get_user_by_id(pid)
        if not peer:
            continue
        item = _enrich_peer(user_id, peer)
        conversations.append(item)
    conversations.sort(
        key=lambda c: (c.get("last_message") or {}).get("created_at", ""),
        reverse=True,
    )
    return conversations


def discover_contacts(user_id: int, target_role: Optional[str] = None) -> List[Dict[str, Any]]:
    """Utilisateurs éligibles non encore ajoutés au réseau."""
    me = auth.get_user_by_id(user_id)
    if not me:
        return []
    init_network_db()
    with _connect() as conn:
        existing = {
            int(r["contact_id"])
            for r in conn.execute(
                "SELECT contact_id FROM network_contacts WHERE user_id = ?", (user_id,)
            ).fetchall()
        }
    candidates: List[Dict[str, Any]] = []
    if me["role"] == "agriculteur":
        role_to_list = target_role or "partenaire"
        if role_to_list == "agriculteur":
            pool = auth.list_users_by_role("agriculteur")
        else:
            pool = auth.list_users_by_role("partenaire")
        for user in pool:
            if user["id"] not in existing and user["id"] != user_id:
                candidates.append(user)
    elif me["role"] == "partenaire":
        for farmer in auth.list_public_farmers_for_partner(user_id):
            if farmer["id"] not in existing and farmer["id"] != user_id:
                candidates.append(farmer)
    return candidates


def add_contact(user_id: int, contact_id: int) -> tuple[bool, str]:
    if user_id == contact_id:
        return False, "Impossible de s'ajouter soi-même."
    me = auth.get_user_by_id(user_id)
    peer = auth.get_user_by_id(contact_id)
    if not me or not peer:
        return False, "Utilisateur introuvable."
    if me["role"] == "partenaire" and peer["role"] == "partenaire":
        return False, "Deux partenaires ne peuvent pas être mis en relation."
    if me["role"] == "partenaire" and peer["role"] == "agriculteur":
        if not auth.is_farmer_visible_to_partners(contact_id):
            return False, "Cet agriculteur a un profil privé."
    init_network_db()
    ts = _utc_now_iso()
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO network_contacts (user_id, contact_id, created_at)
            VALUES (?, ?, ?) ON CONFLICT DO NOTHING
            """,
            (user_id, contact_id, ts),
        )
        conn.execute(
            """
            INSERT INTO network_contacts (user_id, contact_id, created_at)
            VALUES (?, ?, ?) ON CONFLICT DO NOTHING
            """,
            (contact_id, user_id, ts),
        )
    peer_label = "Agriculteur" if peer["role"] == "agriculteur" else "Partenaire"
    return True, f"{peer_label} ajouté à votre réseau."


def send_message(
    sender_id: int,
    recipient_id: int,
    body: str,
    *,
    attachment_name: Optional[str] = None,
    attachment_path: Optional[str] = None,
) -> int:
    init_network_db()
    ts = _utc_now_iso()
    with _connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO messages (
                sender_id, recipient_id, body, attachment_name, attachment_path, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                sender_id,
                recipient_id,
                (body or "").strip(),
                attachment_name,
                attachment_path,
                ts,
            ),
        )
        return int(cur.lastrowid)


def list_messages(user_id: int, peer_id: int, limit: int = 100) -> List[Dict[str, Any]]:
    init_network_db()
    clause, params = _pair_clause(user_id, peer_id)
    with _connect() as conn:
        rows = conn.execute(
            f"""
            SELECT id, sender_id, recipient_id, body, attachment_name, attachment_path, created_at, read_at
            FROM messages WHERE {clause}
            ORDER BY created_at ASC LIMIT ?
            """,
            (*params, limit),
        ).fetchall()
    return [dict(r) for r in rows]


def mark_conversation_read(user_id: int, peer_id: int) -> None:
    init_network_db()
    ts = _utc_now_iso()
    with _connect() as conn:
        conn.execute(
            """
            UPDATE messages SET read_at = ?
            WHERE recipient_id = ? AND sender_id = ? AND read_at IS NULL
            """,
            (ts, user_id, peer_id),
        )


def save_attachment(data: bytes, filename: str) -> str:
    ATTACHMENTS_DIR.mkdir(parents=True, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in filename)[:120]
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = ATTACHMENTS_DIR / f"{ts}_{safe}"
    path.write_bytes(data)
    return str(path)


def attachment_exists(path: str) -> bool:
    return Path(path).is_file()
