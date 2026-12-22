"""Unit tests verifying safe, expiry-aware recipe suggestions."""

from datetime import date

from utils.recipes import filter_safe_inventory_items, suggest_recipes


def test_excludes_expired_spoiled_and_questionable_items() -> None:
    today = date(2026, 12, 19)
    inventory = [
        {"id": 1, "name": "Fresh Banana", "category": "Fruits", "status": "active",
         "expiry_date": "2026-12-20", "freshness_note": "fresh"},
        {"id": 2, "name": "Expired Apple", "category": "Fruits", "status": "active",
         "expiry_date": "2026-12-15", "freshness_note": "fresh"},
        {"id": 3, "name": "Spoiled Orange", "category": "Fruits", "status": "active",
         "expiry_date": "2026-12-25", "freshness_note": "spoiled"},
        {"id": 4, "name": "Questionable Milk", "category": "Dairy", "status": "active",
         "expiry_date": "2026-12-22", "freshness_note": "questionable"},
        {"id": 5, "name": "Consumed Oats", "category": "Grains & Pulses", "status": "consumed",
         "expiry_date": "2026-12-30", "freshness_note": "fresh"},
    ]

    safe, excluded = filter_safe_inventory_items(inventory, today=today)
    assert [i["name"] for i in safe] == ["Fresh Banana"]
    assert {i["name"] for i in excluded} == {"Expired Apple", "Spoiled Orange", "Questionable Milk"}

    res = suggest_recipes(inventory, warning_days=3, today=today)
    assert len(res["recommendations"]) > 0
    for rec in res["recommendations"]:
        assert "banana" in rec["matched_key"] or "banana" in rec["matched_optional"]
        # Ensure excluded items never contribute to matches
        assert "apple" not in rec["matched_key"]
        assert "orange" not in rec["matched_key"]
        assert "milk" not in rec["matched_key"]
