"""Expiry-aware smart recipe recommendation engine.

Safety rule: Expired, discarded, consumed, spoiled, and questionable food items
are ALWAYS excluded from recipe suggestions.
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any, Optional

from utils.config import DEFAULT_EXPIRY_WARNING_DAYS, RECIPES_PATH
from utils.database import compute_days_remaining

# Common aliases to match household item names with recipe keywords
INGREDIENT_SYNONYMS: dict[str, list[str]] = {
    "apple": ["apple", "apples"],
    "banana": ["banana", "bananas"],
    "orange": ["orange", "oranges", "citrus", "mandarin"],
    "milk": ["milk"],
    "yogurt": ["yogurt", "yoghurt", "curd", "dahi"],
    "oats": ["oat", "oats", "oatmeal"],
    "bread": ["bread", "loaf", "toast", "bun"],
    "egg": ["egg", "eggs"],
    "flour": ["flour", "atta", "maida"],
    "spinach": ["spinach", "palak"],
    "tomato": ["tomato", "tomatoes"],
    "onion": ["onion", "onions"],
    "potato": ["potato", "potatoes"],
    "carrot": ["carrot", "carrots"],
    "cucumber": ["cucumber", "cucumbers"],
    "rice": ["rice"],
    "lentils": ["lentil", "lentils", "dal"],
    "paneer": ["paneer", "tofu", "cottage cheese"],
    "coriander": ["coriander", "cilantro", "dhaniya"],
    "mint": ["mint", "pudina"],
    "lemon": ["lemon", "lime"],
    "garlic": ["garlic"],
    "ginger": ["ginger"],
    "cheese": ["cheese"],
    "butter": ["butter"],
    "honey": ["honey"],
    "nuts": ["nut", "nuts", "almond", "almonds", "walnut", "cashew"],
}


def load_recipes(path: Path = RECIPES_PATH) -> list[dict[str, Any]]:
    """Load the local structured recipe dataset."""
    if not Path(path).exists():
        return []
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, list) else []


def _tokenize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9\s]", " ", (name or "").lower()).strip()


def _item_matches_keyword(item_name: str, keyword: str) -> bool:
    norm_item = _tokenize_name(item_name)
    norm_kw = _tokenize_name(keyword)
    if not norm_item or not norm_kw:
        return False
    aliases = INGREDIENT_SYNONYMS.get(norm_kw, [norm_kw])
    for alias in aliases:
        if re.search(rf"\b{re.escape(alias)}\b", norm_item):
            return True
    return False


def filter_safe_inventory_items(
    items: list[dict[str, Any]],
    today: Optional[date] = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split inventory into (safe_active_items, excluded_items).

    An item is excluded if:
      - status is not 'active' (consumed/discarded)
      - expiry_date has already passed (days_remaining < 0)
      - freshness_note is 'spoiled' or 'questionable'
    """
    safe: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    ref = today or date.today()

    for item in items:
        if item.get("status") != "active":
            continue
        days_left = compute_days_remaining(item["expiry_date"], today=ref)
        freshness = (item.get("freshness_note") or "fresh").lower()
        enriched = {**item, "days_remaining": days_left}

        if days_left < 0:
            enriched["exclude_reason"] = "Expired"
            excluded.append(enriched)
        elif freshness in {"spoiled", "questionable"}:
            enriched["exclude_reason"] = f"Marked {freshness}"
            excluded.append(enriched)
        else:
            safe.append(enriched)

    return safe, excluded


def suggest_recipes(
    inventory_items: list[dict[str, Any]],
    warning_days: int = DEFAULT_EXPIRY_WARNING_DAYS,
    prioritize_expiring_only: bool = False,
    path: Path = RECIPES_PATH,
    today: Optional[date] = None,
) -> dict[str, Any]:
    """Recommend recipes matched against safe, non-expired inventory items."""
    recipes = load_recipes(path)
    safe_items, excluded_items = filter_safe_inventory_items(inventory_items, today=today)

    expiring_safe = [
        item for item in safe_items if item["days_remaining"] <= max(0, int(warning_days))
    ]
    pool = expiring_safe if prioritize_expiring_only else safe_items

    recommendations: list[dict[str, Any]] = []
    for rec in recipes:
        key_ings = rec.get("key_ingredients", [])
        opt_ings = rec.get("optional_ingredients", [])

        matched_key: list[str] = []
        missing_key: list[str] = []
        matched_expiring: list[str] = []
        matched_optional: list[str] = []

        for ing in key_ings:
            hits = [it for it in pool if _item_matches_keyword(it["name"], ing)]
            if hits:
                matched_key.append(ing)
                if any(it["days_remaining"] <= warning_days for it in hits):
                    matched_expiring.append(ing)
            else:
                missing_key.append(ing)

        for ing in opt_ings:
            hits = [it for it in pool if _item_matches_keyword(it["name"], ing)]
            if hits:
                matched_optional.append(ing)
                if any(it["days_remaining"] <= warning_days for it in hits):
                    matched_expiring.append(ing)

        if not matched_key and not matched_optional:
            continue

        # Score prioritizes recipes that rescue soon-to-expire key ingredients
        key_ratio = len(matched_key) / max(1, len(key_ings))
        unique_expiring = sorted(set(matched_expiring))
        score = (len(unique_expiring) * 3.0) + (len(matched_key) * 2.0) + key_ratio + (0.5 * len(matched_optional))

        recommendations.append(
            {
                **rec,
                "matched_key": matched_key,
                "missing_key": missing_key,
                "matched_optional": matched_optional,
                "matched_expiring": unique_expiring,
                "match_percent": int(round(key_ratio * 100)),
                "score": round(score, 2),
            }
        )

    recommendations.sort(key=lambda r: (-r["score"], r["prep_time_min"]))

    return {
        "recommendations": recommendations,
        "safe_items": safe_items,
        "expiring_safe_items": expiring_safe,
        "excluded_items": excluded_items,
    }
