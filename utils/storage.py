"""Smart storage recommendation loader and helpers for FoodGuard AI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from utils.config import STORAGE_GUIDES_PATH


def load_storage_guides(path: Path = STORAGE_GUIDES_PATH) -> dict[str, Any]:
    """Load structured storage guidance JSON from disk."""
    if not Path(path).exists():
        return {}
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def get_storage_tip_for_food(food_name: str, path: Path = STORAGE_GUIDES_PATH) -> dict[str, str]:
    """Return practical storage tips matching a detected fruit/food name."""
    guides = load_storage_guides(path)
    query = (food_name or "").strip().lower()

    for category, data in guides.items():
        for entry in data.get("guidelines", []):
            item_text = entry.get("item", "").lower()
            # Match singular/plural keywords such as apple/apples, banana/bananas
            if query and (query in item_text or item_text.rstrip("s") in query):
                return {
                    "category": category,
                    "item": entry.get("item", ""),
                    "method": entry.get("method", ""),
                    "temp_hint": entry.get("temp_hint", ""),
                    "tips": entry.get("tips", ""),
                    "avoid": data.get("avoid", ""),
                }

    # General fallback guidance
    return {
        "category": "General",
        "item": food_name.title() if food_name else "Food Item",
        "method": "Keep cool, clean, and properly covered",
        "temp_hint": "Follow product label or standard kitchen storage practice",
        "tips": (
            "Store perishables away from moisture and direct sunlight, separate "
            "damaged pieces from healthy ones, and inspect regularly before eating."
        ),
        "avoid": "Discard visibly moldy, leaking, or off-smelling food.",
    }
