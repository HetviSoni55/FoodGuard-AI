"""Smoke tests verifying project structure, JSON resources, and imports."""

import json
import py_compile
from pathlib import Path

from utils.config import BASE_DIR, RECIPES_PATH, STORAGE_GUIDES_PATH


def test_python_files_compile() -> None:
    py_files = [
        BASE_DIR / "app.py",
        BASE_DIR / "prepare_dataset.py",
        BASE_DIR / "train_model.py",
        *sorted((BASE_DIR / "utils").glob("*.py")),
    ]
    for path in py_files:
        py_compile.compile(str(path), doraise=True)


def test_local_json_datasets_valid() -> None:
    recipes = json.loads(Path(RECIPES_PATH).read_text(encoding="utf-8"))
    assert isinstance(recipes, list) and len(recipes) >= 10
    for rec in recipes:
        assert {"id", "name", "prep_time_min", "key_ingredients", "steps"}.issubset(rec.keys())

    guides = json.loads(Path(STORAGE_GUIDES_PATH).read_text(encoding="utf-8"))
    assert isinstance(guides, dict) and "Fruits" in guides and "Dairy" in guides
