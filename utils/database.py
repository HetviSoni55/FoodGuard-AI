"""SQLite database and expiry-tracking helpers for FoodGuard AI.

All user inventory records, AI scan history logs, and app preferences are
persisted locally in SQLite (data/foodguard.db by default). Passing a custom
`db_path` makes every function easy to unit-test with temporary databases.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime
from pathlib import Path
from typing import Any, Optional

from utils.config import (
    DB_PATH,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_EXPIRY_WARNING_DAYS,
    ITEM_STATUSES,
)


def _get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with dictionary-style row access."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """Create database tables if they do not already exist."""
    with _get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS inventory (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                category TEXT NOT NULL,
                quantity REAL NOT NULL CHECK(quantity > 0),
                unit TEXT NOT NULL DEFAULT 'pcs',
                purchase_date TEXT NOT NULL,
                expiry_date TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active'
                    CHECK(status IN ('active', 'consumed', 'discarded')),
                freshness_note TEXT NOT NULL DEFAULT 'fresh',
                notes TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                status_changed_at TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scan_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_name TEXT NOT NULL,
                predicted_class TEXT,
                food_category TEXT,
                freshness_status TEXT NOT NULL,
                confidence REAL NOT NULL,
                entropy REAL,
                is_uncertain INTEGER NOT NULL DEFAULT 0,
                top_predictions_json TEXT NOT NULL,
                scanned_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS app_settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "INSERT OR IGNORE INTO app_settings (key, value) VALUES (?, ?)",
            ("expiry_warning_days", str(DEFAULT_EXPIRY_WARNING_DAYS)),
        )
        conn.execute(
            "INSERT OR IGNORE INTO app_settings (key, value) VALUES (?, ?)",
            ("confidence_threshold", str(DEFAULT_CONFIDENCE_THRESHOLD)),
        )
        conn.commit()


# ---------------------------------------------------------------------------
# App settings
# ---------------------------------------------------------------------------

def get_setting(key: str, default: str, db_path: Path = DB_PATH) -> str:
    """Read a persisted setting value."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT value FROM app_settings WHERE key = ?", (key,)
        ).fetchone()
    return str(row["value"]) if row else default


def set_setting(key: str, value: Any, db_path: Path = DB_PATH) -> None:
    """Save or update a persisted setting value."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO app_settings (key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (key, str(value)),
        )
        conn.commit()


# ---------------------------------------------------------------------------
# Expiry calculation helpers
# ---------------------------------------------------------------------------

def parse_iso_date(date_str: str) -> date:
    """Parse an ISO date string (YYYY-MM-DD) into a date object."""
    return date.fromisoformat(str(date_str).strip()[:10])


def compute_days_remaining(expiry_date_str: str, today: Optional[date] = None) -> int:
    """Return remaining calendar days until expiry (negative if expired)."""
    ref = today or date.today()
    return (parse_iso_date(expiry_date_str) - ref).days


def classify_expiry_status(
    days_remaining: int,
    warning_days: int = DEFAULT_EXPIRY_WARNING_DAYS,
) -> tuple[str, str, str]:
    """Classify expiry urgency into (code, display_label, color_name).

    Rules:
      - days_remaining < 0            -> expired (Red)
      - 0 <= days_remaining <= warn   -> expiring_soon (Orange)
      - days_remaining > warn         -> safe (Green)
    """
    warn = max(0, int(warning_days))
    if days_remaining < 0:
        overdue = abs(days_remaining)
        day_word = "day" if overdue == 1 else "days"
        return ("expired", f"Expired {overdue} {day_word} ago", "red")
    if days_remaining == 0:
        return ("expiring_soon", "Expires today", "orange")
    if days_remaining <= warn:
        day_word = "day" if days_remaining == 1 else "days"
        return ("expiring_soon", f"Expires in {days_remaining} {day_word}", "orange")
    return ("safe", f"{days_remaining} days left", "green")


# ---------------------------------------------------------------------------
# Inventory CRUD operations
# ---------------------------------------------------------------------------

def _validate_item_fields(
    name: str,
    category: str,
    quantity: float,
    purchase_date: str,
    expiry_date: str,
) -> tuple[str, str, float, date, date]:
    clean_name = (name or "").strip()
    if not clean_name:
        raise ValueError("Food item name cannot be empty.")
    clean_cat = (category or "").strip() or "Other"
    qty = float(quantity)
    if qty <= 0:
        raise ValueError("Quantity must be greater than zero.")
    p_date = parse_iso_date(purchase_date)
    e_date = parse_iso_date(expiry_date)
    if e_date < p_date:
        raise ValueError("Expiry date cannot be earlier than the purchase date.")
    return clean_name, clean_cat, qty, p_date, e_date


def add_inventory_item(
    name: str,
    category: str,
    quantity: float,
    unit: str,
    purchase_date: str,
    expiry_date: str,
    notes: str = "",
    freshness_note: str = "fresh",
    db_path: Path = DB_PATH,
) -> int:
    """Insert a new food item into SQLite and return its generated row ID."""
    init_db(db_path)
    clean_name, clean_cat, qty, p_date, e_date = _validate_item_fields(
        name, category, quantity, purchase_date, expiry_date
    )
    now = datetime.now().isoformat(timespec="seconds")
    clean_unit = (unit or "pcs").strip() or "pcs"
    clean_freshness = (freshness_note or "fresh").strip().lower()
    if clean_freshness not in {"fresh", "questionable", "spoiled"}:
        clean_freshness = "fresh"

    with _get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO inventory (
                name, category, quantity, unit, purchase_date, expiry_date,
                status, freshness_note, notes, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, 'active', ?, ?, ?, ?)
            """,
            (
                clean_name,
                clean_cat,
                qty,
                clean_unit,
                p_date.isoformat(),
                e_date.isoformat(),
                clean_freshness,
                (notes or "").strip(),
                now,
                now,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def get_inventory_items(
    status: Optional[str] = None,
    category: Optional[str] = None,
    search: Optional[str] = None,
    db_path: Path = DB_PATH,
) -> list[dict[str, Any]]:
    """Fetch inventory items with optional status, category, and text filters."""
    init_db(db_path)
    query = "SELECT * FROM inventory WHERE 1=1"
    params: list[Any] = []

    if status and status != "All":
        query += " AND status = ?"
        params.append(status)
    if category and category != "All":
        query += " AND category = ?"
        params.append(category)
    if search and search.strip():
        like = f"%{search.strip()}%"
        query += " AND (name LIKE ? OR notes LIKE ? OR category LIKE ?)"
        params.extend([like, like, like])

    query += " ORDER BY expiry_date ASC, id DESC"

    with _get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(r) for r in rows]


def get_inventory_item_by_id(item_id: int, db_path: Path = DB_PATH) -> Optional[dict[str, Any]]:
    """Fetch a single inventory item by primary key ID."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM inventory WHERE id = ?", (item_id,)).fetchone()
    return dict(row) if row else None


def update_inventory_item(
    item_id: int,
    name: str,
    category: str,
    quantity: float,
    unit: str,
    purchase_date: str,
    expiry_date: str,
    notes: str = "",
    freshness_note: str = "fresh",
    db_path: Path = DB_PATH,
) -> bool:
    """Update an existing inventory item."""
    init_db(db_path)
    clean_name, clean_cat, qty, p_date, e_date = _validate_item_fields(
        name, category, quantity, purchase_date, expiry_date
    )
    now = datetime.now().isoformat(timespec="seconds")
    clean_freshness = (freshness_note or "fresh").strip().lower()
    if clean_freshness not in {"fresh", "questionable", "spoiled"}:
        clean_freshness = "fresh"

    with _get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            UPDATE inventory
            SET name = ?, category = ?, quantity = ?, unit = ?,
                purchase_date = ?, expiry_date = ?, freshness_note = ?,
                notes = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                clean_name,
                clean_cat,
                qty,
                (unit or "pcs").strip() or "pcs",
                p_date.isoformat(),
                e_date.isoformat(),
                clean_freshness,
                (notes or "").strip(),
                now,
                item_id,
            ),
        )
        conn.commit()
        return cursor.rowcount > 0


def update_item_status(item_id: int, new_status: str, db_path: Path = DB_PATH) -> bool:
    """Mark an inventory item as active, consumed, or discarded."""
    init_db(db_path)
    if new_status not in ITEM_STATUSES:
        raise ValueError(f"Invalid status '{new_status}'. Expected one of {ITEM_STATUSES}.")
    now = datetime.now().isoformat(timespec="seconds")
    changed_at = None if new_status == "active" else now
    with _get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            UPDATE inventory
            SET status = ?, updated_at = ?, status_changed_at = ?
            WHERE id = ?
            """,
            (new_status, now, changed_at, item_id),
        )
        conn.commit()
        return cursor.rowcount > 0


def delete_inventory_item(item_id: int, db_path: Path = DB_PATH) -> bool:
    """Permanently delete an inventory item from SQLite."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM inventory WHERE id = ?", (item_id,))
        conn.commit()
        return cursor.rowcount > 0


# ---------------------------------------------------------------------------
# AI Scan History operations
# ---------------------------------------------------------------------------

def log_scan_result(
    image_name: str,
    predicted_class: Optional[str],
    food_category: Optional[str],
    freshness_status: str,
    confidence: float,
    entropy: Optional[float],
    is_uncertain: bool,
    top_predictions: list[dict[str, Any]],
    db_path: Path = DB_PATH,
) -> int:
    """Record a real AI freshness scan prediction in SQLite."""
    init_db(db_path)
    now = datetime.now().isoformat(timespec="seconds")
    with _get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO scan_history (
                image_name, predicted_class, food_category, freshness_status,
                confidence, entropy, is_uncertain, top_predictions_json, scanned_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                (image_name or "uploaded_image").strip(),
                predicted_class,
                food_category,
                freshness_status,
                float(confidence),
                None if entropy is None else float(entropy),
                1 if is_uncertain else 0,
                json.dumps(top_predictions),
                now,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def get_scan_history(limit: int = 100, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    """Retrieve recent AI scan history entries, newest first."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM scan_history ORDER BY id DESC LIMIT ?", (int(limit),)
        ).fetchall()
    results = []
    for row in rows:
        item = dict(row)
        try:
            item["top_predictions"] = json.loads(item["top_predictions_json"])
        except (TypeError, json.JSONDecodeError):
            item["top_predictions"] = []
        results.append(item)
    return results


def clear_scan_history(db_path: Path = DB_PATH) -> None:
    """Remove all saved scan history logs."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        conn.execute("DELETE FROM scan_history")
        conn.commit()
