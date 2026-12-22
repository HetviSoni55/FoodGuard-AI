"""Central configuration constants for FoodGuard AI.

Keeping paths, labels, color tokens, and defaults in one place makes the
codebase easy to maintain and explain during academic viva presentations.
"""

from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"

DB_PATH = DATA_DIR / "foodguard.db"
RECIPES_PATH = DATA_DIR / "recipes.json"
STORAGE_GUIDES_PATH = DATA_DIR / "storage_guides.json"
DATASET_CSV_PATH = BASE_DIR / "dataset.csv"

MODEL_PATH = MODELS_DIR / "foodguard_mobilenetv2.keras"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"
METRICS_PATH = MODELS_DIR / "training_metrics.json"
HISTORY_PLOT_PATH = MODELS_DIR / "training_history.png"
CONFUSION_MATRIX_PATH = MODELS_DIR / "confusion_matrix.png"
CLASSIFICATION_REPORT_PATH = MODELS_DIR / "classification_report.txt"

CSS_PATH = ASSETS_DIR / "style.css"
LOGO_PATH = ASSETS_DIR / "logo.svg"
HERO_VISUAL_PATH = ASSETS_DIR / "hero_visual.svg"
REPORT_PDF_PATH = BASE_DIR / "FoodGuard_AI_Report.pdf"

# Brand identity
APP_NAME = "FoodGuard AI"
APP_SUBTITLE = "Intelligent Food Freshness Detection and Waste Prevention System"
APP_TAGLINE = "Detect Freshness. Reduce Waste. Eat Smarter."

# Color palette (Emerald Green, Sage Green, Cream, White)
PALETTE = {
    "emerald_dark": "#064E3B",
    "emerald": "#059669",
    "emerald_light": "#10B981",
    "sage": "#A7F3D0",
    "sage_soft": "#D1FAE5",
    "mint_tint": "#ECFDF5",
    "cream": "#FAF8F2",
    "cream_warm": "#F4EFE4",
    "white": "#FFFFFF",
    "text_dark": "#0F2922",
    "text_muted": "#4B635B",
    "orange": "#F59E0B",
    "orange_soft": "#FEF3C7",
    "red": "#EF4444",
    "red_soft": "#FEE2E2",
    "slate": "#64748B",
}

# Initial 6 AI classification classes
SUPPORTED_CLASSES = [
    "fresh_apple",
    "fresh_banana",
    "fresh_orange",
    "rotten_apple",
    "rotten_banana",
    "rotten_orange",
]

# AI inference defaults
DEFAULT_CONFIDENCE_THRESHOLD = 0.65  # Below 65% -> report uncertain
DEFAULT_ENTROPY_THRESHOLD = 0.72     # High normalized entropy -> likely out-of-distribution
DEFAULT_IMAGE_SIZE = (160, 160)      # Friendly for 3.26 GB RAM CPU laptops

# Inventory configuration
FOOD_CATEGORIES = [
    "Fruits",
    "Vegetables",
    "Dairy",
    "Grains & Pulses",
    "Proteins",
    "Herbs & Leafy Greens",
    "Bakery",
    "Beverages",
    "Other",
]

QUANTITY_UNITS = ["pcs", "kg", "g", "L", "mL", "pack", "bunch", "dozen", "box"]

ITEM_STATUSES = ["active", "consumed", "discarded"]

# Default expiry alert thresholds (user-configurable in UI)
DEFAULT_EXPIRY_WARNING_DAYS = 3  # 0..3 days => Orange; >3 days => Green; <0 => Red

# Navigation pages
NAV_PAGES = [
    ("Home", "🏠"),
    ("AI Freshness Scanner", "🔍"),
    ("Food Inventory", "🧺"),
    ("Expiry Tracker", "⏰"),
    ("Storage Guide", "🧊"),
    ("Smart Recipes", "🍳"),
    ("Waste Analytics", "📊"),
    ("About Project", "📘"),
]

# Important safety disclaimer shown in Scanner & About
SAFETY_DISCLAIMER = (
    "Image-based freshness detection only analyzes visible surface cues (color, "
    "texture, bruising, and mold). It cannot guarantee food safety or detect "
    "invisible bacterial contamination, toxins, odor, or internal spoilage. "
    "When in doubt, inspect thoroughly and follow safe food-handling practices."
)
