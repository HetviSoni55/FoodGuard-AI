"""Dataset preparation script for FoodGuard AI.

Inspects real downloaded images in `data/raw/` (or extracts a ZIP archive),
maps folder names to the 6 canonical FoodGuard AI classes:
  - fresh_apple, rotten_apple
  - fresh_banana, rotten_banana
  - fresh_orange, rotten_orange

Performs integrity checks (skips corrupt files), creates leak-free stratified
train / val / test splits, copies organized files into `data/processed/`, and
writes `dataset.csv` with columns:
  image_path, food_category, freshness_label, class_label, split

Usage examples:
  python prepare_dataset.py --extract-zip path/to/dataset.zip
  python prepare_dataset.py --raw-dir data/raw --max-per-class 250
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import zipfile
from collections import Counter
from pathlib import Path
from typing import Optional

from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split

from utils.config import (
    BASE_DIR,
    DATASET_CSV_PATH,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    SUPPORTED_CLASSES,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Flexible mapping so Mendeley, Kaggle, and GitHub folder layouts all work
CLASS_SYNONYMS: dict[str, tuple[str, str, str]] = {
    "fresh_apple": ("apple", "fresh", "fresh_apple"),
    "rotten_apple": ("apple", "rotten", "rotten_apple"),
    "fresh_banana": ("banana", "fresh", "fresh_banana"),
    "rotten_banana": ("banana", "rotten", "rotten_banana"),
    "fresh_orange": ("orange", "fresh", "fresh_orange"),
    "rotten_orange": ("orange", "rotten", "rotten_orange"),
}


def infer_class_from_path(file_path: Path, raw_root: Path) -> Optional[tuple[str, str, str]]:
    """Infer (food_category, freshness_label, class_label) from parent folder names."""
    try:
        rel_parts = file_path.relative_to(raw_root).parts[:-1]
    except ValueError:
        rel_parts = file_path.parts[:-1]

    # Search deepest parent folder first to avoid broad container folder names
    for part in reversed(rel_parts):
        cleaned = re.sub(r"[^a-z0-9]+", " ", part.lower()).strip()
        if not cleaned:
            continue

        # Detect freshness keyword
        freshness = None
        if any(tok in cleaned for tok in ["rotten", "stale", "spoiled", "bad", "decay", "moldy"]):
            freshness = "rotten"
        elif any(tok in cleaned for tok in ["fresh", "good", "healthy"]):
            freshness = "fresh"

        if freshness is None:
            continue

        # Detect supported fruit keyword (matches singular or plural)
        food = None
        if "apple" in cleaned and "pineapple" not in cleaned and "custard" not in cleaned:
            food = "apple"
        elif "banana" in cleaned:
            food = "banana"
        elif "orange" in cleaned:
            food = "orange"

        if food is not None:
            return food, freshness, f"{freshness}_{food}"

    return None


def is_valid_image(path: Path) -> bool:
    """Verify an image file can be opened and decoded safely by Pillow."""
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            w, h = img.size
            if w < 32 or h < 32:
                return False
        return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False


def extract_zip_archive(zip_path: Path, target_dir: Path) -> None:
    """Safely extract a downloaded dataset ZIP archive into `target_dir`."""
    if not zip_path.exists():
        raise FileNotFoundError(f"ZIP file not found: {zip_path}")
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {zip_path} -> {target_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)
    print("Extraction complete.")


def prepare_dataset(
    raw_dir: Path = RAW_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    csv_path: Path = DATASET_CSV_PATH,
    max_per_class: Optional[int] = None,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> None:
    """Scan real images, verify integrity, split stratified, and build dataset.csv."""
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Raw dataset directory not found: {raw_dir}\n"
            "Please download a real fresh/rotten fruit dataset (e.g., Mendeley Data, "
            "GitHub, or Kaggle) and place its folders inside `data/raw/`, or pass "
            "`--extract-zip path/to/file.zip`."
        )

    candidates: list[tuple[Path, str, str, str]] = []
    skipped_corrupt = 0
    unmatched = 0

    print(f"Scanning image files inside {raw_dir} ...")
    for path in sorted(raw_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        parsed = infer_class_from_path(path, raw_dir)
        if parsed is None:
            unmatched += 1
            continue
        if not is_valid_image(path):
            skipped_corrupt += 1
            continue
        food, freshness, cls_label = parsed
        candidates.append((path, food, freshness, cls_label))

    if not candidates:
        raise RuntimeError(
            f"No valid images matching the 6 target classes were found in {raw_dir}.\n"
            f"(Unmatched image files: {unmatched}, corrupt files skipped: {skipped_corrupt}).\n"
            "Expected folder names containing words like 'fresh_apple', 'rotten_apple', "
            "'freshapples', 'rottenapples', 'Fresh Banana', etc."
        )

    # Group by class and optionally cap per class for balanced low-RAM training
    by_class: dict[str, list[tuple[Path, str, str, str]]] = {}
    for rec in candidates:
        by_class.setdefault(rec[3], []).append(rec)

    missing_classes = [c for c in SUPPORTED_CLASSES if c not in by_class]
    if missing_classes:
        print(f"[WARNING] Missing target class(es): {missing_classes}")

    import random

    rng = random.Random(seed)
    selected: list[tuple[Path, str, str, str]] = []
    for cls_label in sorted(by_class.keys()):
        items = list(by_class[cls_label])
        rng.shuffle(items)
        if max_per_class is not None and max_per_class > 0:
            items = items[:max_per_class]
        selected.extend(items)

    # Check minimum samples per class for stratified splitting
    counts = Counter(rec[3] for rec in selected)
    too_small = {c: n for c, n in counts.items() if n < 10}
    if too_small:
        raise RuntimeError(
            f"Some classes have fewer than 10 valid images (cannot split reliably): {too_small}"
        )

    labels = [rec[3] for rec in selected]
    holdout_ratio = val_ratio + test_ratio
    train_items, temp_items = train_test_split(
        selected,
        test_size=holdout_ratio,
        stratify=labels,
        random_state=seed,
    )
    temp_labels = [rec[3] for rec in temp_items]
    rel_test_ratio = test_ratio / holdout_ratio
    val_items, test_items = train_test_split(
        temp_items,
        test_size=rel_test_ratio,
        stratify=temp_labels,
        random_state=seed,
    )

    # Clean processed folder before rebuilding
    if processed_dir.exists():
        shutil.rmtree(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    rows_for_csv: list[dict[str, str]] = []
    split_groups = [("train", train_items), ("val", val_items), ("test", test_items)]

    print("Copying verified images into stratified train/val/test folders...")
    for split_name, group in split_groups:
        for idx, (src_path, food, freshness, cls_label) in enumerate(group):
            dest_dir = processed_dir / split_name / cls_label
            dest_dir.mkdir(parents=True, exist_ok=True)
            ext = src_path.suffix.lower() or ".jpg"
            dest_name = f"{cls_label}_{split_name}_{idx:04d}{ext}"
            dest_path = dest_dir / dest_name
            shutil.copy2(src_path, dest_path)

            try:
                rel_csv_path = dest_path.relative_to(BASE_DIR).as_posix()
            except ValueError:
                rel_csv_path = dest_path.as_posix()

            rows_for_csv.append(
                {
                    "image_path": rel_csv_path,
                    "food_category": food,
                    "freshness_label": freshness,
                    "class_label": cls_label,
                    "split": split_name,
                }
            )

    # Write dataset.csv
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["image_path", "food_category", "freshness_label", "class_label", "split"],
        )
        writer.writeheader()
        writer.writerows(rows_for_csv)

    # Print clear summary
    print("\n=== FoodGuard AI Dataset Summary ===")
    print(f"Total valid matched images found: {len(candidates)}")
    print(f"Corrupt images skipped:           {skipped_corrupt}")
    print(f"Other/unsupported images ignored: {unmatched}")
    print(f"Total images written to dataset:  {len(rows_for_csv)}")
    print(f"Metadata file created:            {csv_path}\n")

    for split_name, group in split_groups:
        sc = Counter(rec[3] for rec in group)
        print(f"  [{split_name.upper():5s}] total={len(group):4d} | " + ", ".join(f"{k}={sc[k]}" for k in sorted(sc)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare FoodGuard AI fruit freshness dataset.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR, help="Folder containing raw dataset images.")
    parser.add_argument("--extract-zip", type=Path, default=None, help="Optional ZIP archive to extract into --raw-dir.")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DATA_DIR, help="Output folder for split images.")
    parser.add_argument("--csv-path", type=Path, default=DATASET_CSV_PATH, help="Output path for dataset.csv.")
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=None,
        help="Optional balanced cap per class (useful for CPU/low-RAM training, e.g., 250).",
    )
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split fraction.")
    parser.add_argument("--test-ratio", type=float, default=0.15, help="Test split fraction.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible splits.")
    args = parser.parse_args()

    if args.extract_zip is not None:
        extract_zip_archive(args.extract_zip, args.raw_dir)

    prepare_dataset(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        csv_path=args.csv_path,
        max_per_class=args.max_per_class,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
