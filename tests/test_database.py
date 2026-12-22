"""Unit tests for FoodGuard AI SQLite persistence layer."""

from datetime import date, timedelta
from pathlib import Path

import pytest

from utils.database import (
    add_inventory_item,
    clear_scan_history,
    delete_inventory_item,
    get_inventory_item_by_id,
    get_inventory_items,
    get_scan_history,
    get_setting,
    init_db,
    log_scan_result,
    set_setting,
    update_inventory_item,
    update_item_status,
)


def test_inventory_crud_persistence(tmp_path: Path) -> None:
    db = tmp_path / "test_foodguard.db"
    init_db(db)

    today = date.today()
    exp = today + timedelta(days=6)
    item_id = add_inventory_item(
        name="Red Apples",
        category="Fruits",
        quantity=4,
        unit="pcs",
        purchase_date=today.isoformat(),
        expiry_date=exp.isoformat(),
        notes="Crisper drawer",
        db_path=db,
    )
    assert item_id > 0

    fetched = get_inventory_item_by_id(item_id, db_path=db)
    assert fetched is not None
    assert fetched["name"] == "Red Apples"
    assert fetched["status"] == "active"

    # Update item
    updated = update_inventory_item(
        item_id=item_id,
        name="Gala Apples",
        category="Fruits",
        quantity=3,
        unit="pcs",
        purchase_date=today.isoformat(),
        expiry_date=(today + timedelta(days=4)).isoformat(),
        freshness_note="fresh",
        db_path=db,
    )
    assert updated is True
    assert get_inventory_item_by_id(item_id, db_path=db)["name"] == "Gala Apples"

    # Filter by search text
    hits = get_inventory_items(search="Gala", db_path=db)
    assert len(hits) == 1

    # Status transitions
    assert update_item_status(item_id, "consumed", db_path=db) is True
    assert get_inventory_item_by_id(item_id, db_path=db)["status"] == "consumed"

    assert update_item_status(item_id, "discarded", db_path=db) is True
    assert get_inventory_item_by_id(item_id, db_path=db)["status"] == "discarded"

    # Delete item
    assert delete_inventory_item(item_id, db_path=db) is True
    assert get_inventory_item_by_id(item_id, db_path=db) is None


def test_inventory_validation_rejects_bad_inputs(tmp_path: Path) -> None:
    db = tmp_path / "test_val.db"
    today = date.today().isoformat()
    yesterday = (date.today() - timedelta(days=1)).isoformat()

    with pytest.raises(ValueError, match="empty"):
        add_inventory_item("", "Fruits", 1, "pcs", today, today, db_path=db)

    with pytest.raises(ValueError, match="greater than zero"):
        add_inventory_item("Milk", "Dairy", 0, "L", today, today, db_path=db)

    with pytest.raises(ValueError, match="earlier than"):
        add_inventory_item("Milk", "Dairy", 1, "L", today, yesterday, db_path=db)


def test_scan_history_and_settings(tmp_path: Path) -> None:
    db = tmp_path / "test_scan.db"
    init_db(db)

    log_scan_result(
        image_name="apple.jpg",
        predicted_class="fresh_apple",
        food_category="Apple",
        freshness_status="Fresh-looking",
        confidence=0.92,
        entropy=0.18,
        is_uncertain=False,
        top_predictions=[{"class_label": "fresh_apple", "probability": 0.92}],
        db_path=db,
    )
    history = get_scan_history(db_path=db)
    assert len(history) == 1
    assert history[0]["food_category"] == "Apple"

    clear_scan_history(db_path=db)
    assert get_scan_history(db_path=db) == []

    set_setting("expiry_warning_days", 5, db_path=db)
    assert get_setting("expiry_warning_days", "3", db_path=db) == "5"
