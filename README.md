# FoodGuard AI — Intelligent Food Freshness Detection and Waste Prevention System

> **Detect Freshness. Reduce Waste. Eat Smarter.**

FoodGuard AI is a BTech academic Artificial Intelligence project built with **Python**, **Streamlit**, **TensorFlow/Keras (MobileNetV2 transfer learning)**, **Plotly**, and **SQLite**. It helps users detect visible fruit spoilage, track expiry dates, manage household inventory, learn proper storage practices, and cook safe recipes using soon-to-expire ingredients — all locally without paid APIs.

---

## Key Features

1. **Home Page** — Branded landing experience, live household KPIs, workflow overview, and quick navigation.
2. **AI Food Freshness Scanner** — Upload JPG/JPEG/PNG images or capture with a camera for **real MobileNetV2** classification across:
   - `fresh_apple` · `rotten_apple`
   - `fresh_banana` · `rotten_banana`
   - `fresh_orange` · `rotten_orange`
   - Includes honest **uncertainty detection** (confidence threshold + normalized Shannon entropy) to flag unsupported/ambiguous images instead of forcing predictions.
   - Displays a clear food-safety disclaimer and logs predictions to SQLite.
3. **Food Inventory Management** — Persistent SQLite CRUD (add, edit, delete, search, filter, mark consumed/discarded).
4. **Expiry Date Tracker** — Automatic days-remaining calculation with **configurable thresholds** (Green: safe, Orange: expiring soon, Red: expired).
5. **Smart Storage Recommendations** — Practical storage and refrigeration guidance across food categories (no fabricated shelf-life guarantees).
6. **Smart Recipe Suggestions** — Offline local recipe dataset (`data/recipes.json`) prioritized by fresh ingredients approaching expiry; strictly excludes expired, spoiled, or questionable items.
7. **Food Waste Analytics Dashboard** — Interactive Plotly charts powered by actual SQLite inventory and AI scan history.
8. **About Project Page** — Objectives, AI methodology, real model evaluation charts (once trained), limitations, and future scope.

---

## Project Structure

```text
FoodGuard-AI/
├── app.py                        # Main Streamlit web application
├── prepare_dataset.py            # Verifies real images, builds splits & dataset.csv
├── train_model.py                # MobileNetV2 transfer-learning training & evaluation
├── dataset.csv                   # Generated dataset metadata & split labels
├── requirements.txt              # CPU-compatible Python dependencies
├── README.md                     # Setup & execution instructions
├── .gitignore                    # Excludes .venv, secrets, personal DB & raw datasets
├── FoodGuard_AI_Report.pdf       # Academic PDF report
├── models/                       # Trained .keras model, class names, plots & report
├── data/
│   ├── recipes.json              # Local structured recipe dataset
│   ├── storage_guides.json       # Category-wise storage guidance
│   └── foodguard.db              # Local SQLite database (auto-created, git-ignored)
├── assets/
│   ├── style.css                 # Custom emerald/sage/cream responsive theme
│   ├── logo.svg                  # Brand logo
│   └── hero_visual.svg           # Landing page visual
├── utils/                        # Modular backend, DB, AI, analytics & report helpers
├── tests/                        # Automated pytest unit & smoke tests
└── screenshots/                  # Working application screenshots
```

---

## Setup & Installation (Windows / macOS / Linux)

> **Tip:** Python 3.10+ recommended. CPU-only `tensorflow-cpu` is used so no NVIDIA GPU is required.

```powershell
# 1. Create and activate virtual environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install compatible dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## Dataset Preparation & AI Model Training

FoodGuard AI **never** uses fake predictions or random confidence scores.

1. Download a publicly available labeled fresh/rotten fruit dataset (apples, bananas, oranges) — for example:
   - **Mendeley Data — Fresh and Rotten Fruits Dataset** (`https://data.mendeley.com/datasets/bdd69gyhv8/1`)
   - **GitHub — `zijianchen98/Fruit-freshness-detection-dataset`**
   - **Kaggle — `sriramr/fruits-fresh-and-rotten-for-classification`**
   Verify the dataset license before redistributing any raw images.
2. Place the extracted folders inside `data/raw/` (or pass `--extract-zip path/to/file.zip`).
3. Run dataset preparation to validate images, build stratified `train`/`val`/`test` splits, and generate `dataset.csv`:

```powershell
# Optional --max-per-class keeps training fast & safe on low-RAM laptops
python prepare_dataset.py --max-per-class 250
```

4. Train the MobileNetV2 model (CPU/low-RAM friendly defaults: `160×160`, `batch_size=8`):

```powershell
python train_model.py --epochs 8 --batch-size 8 --img-size 160
```

This creates:
- `models/foodguard_mobilenetv2.keras`
- `models/class_names.json`
- `models/training_metrics.json`
- `models/training_history.png`
- `models/confusion_matrix.png`
- `models/classification_report.txt`

---

## Running the Web Application

```powershell
streamlit run app.py
```

Open the local URL printed in the terminal (usually `http://localhost:8501`).

---

## Running Tests

```powershell
pytest -v
```

---

## Generating the Academic Report PDF

After training the model and capturing real screenshots inside `screenshots/`:

```powershell
python -m utils.report_generator
```

This creates/updates `FoodGuard_AI_Report.pdf` with real metrics, plots, and screenshots (edit placeholders in `utils/report_generator.py` for Student Name, Enrollment No., College Name, and Faculty Guide).

---

## Safety Disclaimer

Image-based freshness detection analyzes **visible surface appearance only**. It cannot guarantee food safety or detect invisible microbial contamination, toxins, odors, or internal spoilage. Always use safe food-handling judgment before consuming any item.
