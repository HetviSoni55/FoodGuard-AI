"""Academic PDF project report generator for FoodGuard AI using ReportLab.

Generates `FoodGuard_AI_Report.pdf` containing ONLY real project data,
actual trained model metrics (if available), and real captured screenshots
from `screenshots/`. Leaves clear placeholders for student/college details.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from utils.config import (
    APP_NAME,
    APP_SUBTITLE,
    APP_TAGLINE,
    CLASSIFICATION_REPORT_PATH,
    CONFUSION_MATRIX_PATH,
    DATASET_CSV_PATH,
    HISTORY_PLOT_PATH,
    METRICS_PATH,
    REPORT_PDF_PATH,
    SAFETY_DISCLAIMER,
    SCREENSHOTS_DIR,
)

EMERALD_DARK = colors.HexColor("#064E3B")
EMERALD = colors.HexColor("#059669")
SAGE_BG = colors.HexColor("#ECFDF5")
CREAM_BG = colors.HexColor("#FAF8F2")
TEXT_DARK = colors.HexColor("#0F2922")
MUTED = colors.HexColor("#4B635B")


def _fit_image(path: Path, max_w: float, max_h: float) -> Optional[RLImage]:
    if not path.exists():
        return None
    try:
        from PIL import Image as PILImage

        with PILImage.open(path) as im:
            iw, ih = im.size
        scale = min(max_w / iw, max_h / ih, 1.0)
        return RLImage(str(path), width=iw * scale, height=ih * scale)
    except Exception:
        return None


def generate_report_pdf(
    output_path: Path = REPORT_PDF_PATH,
    student_name: str = "[STUDENT NAME]",
    enrollment_no: str = "[ENROLLMENT NUMBER]",
    college_name: str = "[COLLEGE / UNIVERSITY NAME]",
    faculty_name: str = "[FACULTY GUIDE NAME]",
    dataset_source_note: str = "Publicly available labeled fresh and rotten fruit image dataset (apples, bananas, oranges).",
) -> Path:
    """Build the complete academic report PDF."""
    output_path = Path(output_path)
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=0.72 * inch,
        rightMargin=0.72 * inch,
        topMargin=0.72 * inch,
        bottomMargin=0.72 * inch,
        title=f"{APP_NAME} Project Report",
    )

    styles = getSampleStyleSheet()
    h_title = ParagraphStyle(
        "CoverTitle",
        parent=styles["Title"],
        fontSize=24,
        leading=30,
        textColor=EMERALD_DARK,
        spaceAfter=10,
    )
    h_sub = ParagraphStyle(
        "CoverSub",
        parent=styles["Heading2"],
        fontSize=12.5,
        leading=17,
        textColor=EMERALD,
        spaceAfter=14,
    )
    h_sec = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=14,
        leading=18,
        textColor=EMERALD_DARK,
        spaceBefore=14,
        spaceAfter=6,
    )
    body = ParagraphStyle(
        "Body",
        parent=styles["BodyText"],
        fontSize=10,
        leading=14.5,
        textColor=TEXT_DARK,
        spaceAfter=6,
    )
    small = ParagraphStyle(
        "Small",
        parent=styles["BodyText"],
        fontSize=8.7,
        leading=12,
        textColor=MUTED,
        spaceAfter=4,
    )

    story = []

    # ---- Cover Page ----
    story.append(Spacer(1, 0.9 * inch))
    story.append(Paragraph("BTech Academic AI Project Report", h_sub))
    story.append(Paragraph(f"{APP_NAME}", h_title))
    story.append(Paragraph(APP_SUBTITLE, ParagraphStyle("Sub2", parent=body, fontSize=13, leading=18, textColor=TEXT_DARK)))
    story.append(Spacer(1, 0.15 * inch))
    story.append(Paragraph(f"<i>{APP_TAGLINE}</i>", h_sub))
    story.append(Spacer(1, 0.45 * inch))

    meta_rows = [
        ["Student Name", student_name],
        ["Enrollment Number", enrollment_no],
        ["College / Institute", college_name],
        ["Faculty Guide", faculty_name],
        ["Submission Date", date.today().strftime("%B %d, %Y")],
    ]
    meta_table = Table(meta_rows, colWidths=[2.2 * inch, 4.3 * inch])
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), SAGE_BG),
                ("BACKGROUND", (1, 0), (1, -1), colors.white),
                ("TEXTCOLOR", (0, 0), (0, -1), EMERALD_DARK),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("GRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#A7F3D0")),
                ("PADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(meta_table)
    story.append(PageBreak())

    # ---- 1. Abstract ----
    story.append(Paragraph("1. Abstract", h_sec))
    story.append(
        Paragraph(
            f"{APP_NAME} is an end-to-end Artificial Intelligence web application designed to "
            "detect visible spoilage in common fruits, track household food expiry dates, "
            "and help reduce preventable food waste. Built with Python, Streamlit, TensorFlow/Keras, "
            "MobileNetV2 transfer learning, Plotly, and SQLite, the system combines real computer "
            "vision inference with practical inventory management, storage recommendations, and "
            "safe expiry-aware recipe matching. Unlike static demos, all predictions, confidence "
            "scores, evaluation plots, and dashboard analytics are produced from genuine data "
            "and a locally persisted database.",
            body,
        )
    )

    # ---- 2. Problem Statement ----
    story.append(Paragraph("2. Problem Statement", h_sec))
    story.append(
        Paragraph(
            "Household food waste occurs frequently because consumers struggle to track expiry "
            "dates across groceries, lack clear guidance on optimal food storage, and often "
            "rely on guesswork to judge whether fruits are still fresh-looking or visibly spoiled. "
            "Discarding edible food wastes money, water, agricultural effort, and energy while "
            "increasing landfill methane emissions.",
            body,
        )
    )

    # ---- 3. Objectives ----
    story.append(Paragraph("3. Objectives", h_sec))
    objectives = [
        "Develop a real MobileNetV2-based image classification pipeline for fresh and rotten apples, bananas, and oranges.",
        "Handle low-confidence and unsupported images honestly by flagging uncertain results instead of forcing guesses.",
        "Provide a persistent SQLite food inventory system with search, filter, edit, delete, consumed, and discarded workflows.",
        "Implement configurable color-coded expiry tracking (Green, Orange, Red) and practical storage guidance.",
        "Recommend local recipes using fresh ingredients nearing expiry while strictly excluding expired, spoiled, or questionable items.",
        "Visualize real inventory outcomes, category distributions, waste trends, and AI scan history via Plotly.",
    ]
    for obj in objectives:
        story.append(Paragraph(f"• {obj}", body))

    # ---- 4. Proposed System & Architecture ----
    story.append(Paragraph("4. Proposed System and Architecture", h_sec))
    story.append(
        Paragraph(
            "The application follows a clean modular architecture separating the Streamlit "
            "presentation layer (app.py and assets/style.css), reusable business logic (utils/), "
            "persistent storage (data/foodguard.db and local JSON knowledge bases), and the "
            "offline machine learning pipeline (prepare_dataset.py and train_model.py). "
            "TensorFlow is lazy-loaded and cached with @st.cache_resource to keep memory usage "
            "practical on standard laptops.",
            body,
        )
    )
    arch_rows = [
        ["Layer", "Key Components", "Responsibility"],
        ["Presentation (UI)", "app.py, assets/style.css, SVG branding", "8 interactive pages, responsive emerald/cream theme"],
        ["AI / Inference", "train_model.py, utils/model_utils.py", "MobileNetV2 CNN inference, preprocessing & uncertainty gating"],
        ["Data & Persistence", "utils/database.py, data/foodguard.db", "SQLite inventory CRUD, scan logs & configurable settings"],
        ["Knowledge Modules", "utils/recipes.py, utils/storage.py", "Safe expiry-aware recipes & practical storage guides"],
        ["Analytics", "utils/analytics.py (Pandas + Plotly)", "Category counts, waste trends & AI scan breakdowns"],
    ]
    arch_tbl = Table(arch_rows, colWidths=[1.5 * inch, 2.5 * inch, 2.5 * inch])
    arch_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), EMERALD_DARK),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SAGE_BG]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#A7F3D0")),
                ("PADDING", (0, 0), (-1, -1), 6),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.append(arch_tbl)

    # ---- 5. Technologies Used ----
    story.append(Paragraph("5. Technologies Used", h_sec))
    story.append(
        Paragraph(
            "Python 3.10 · Streamlit · TensorFlow &amp; Keras (CPU) · MobileNetV2 · "
            "NumPy · Pandas · Pillow · Plotly · SQLite · Scikit-learn · Matplotlib · "
            "ReportLab · Pytest · Custom CSS &amp; SVG.",
            body,
        )
    )

    # ---- 6. Dataset Description ----
    story.append(Paragraph("6. Dataset Description and Preparation", h_sec))
    story.append(Paragraph(f"<b>Source:</b> {dataset_source_note}", body))
    if DATASET_CSV_PATH.exists():
        import pandas as pd

        ds_df = pd.read_csv(DATASET_CSV_PATH)
        story.append(
            Paragraph(
                f"Prepared dataset metadata (<code>dataset.csv</code>) contains "
                f"<b>{len(ds_df)} verified labeled images</b> partitioned using stratified "
                "train/validation/test splits to prevent data leakage.",
                body,
            )
        )
        ct = ds_df.groupby(["class_label", "split"]).size().unstack(fill_value=0)
        ds_rows = [["Class Label"] + [str(c).title() for c in ct.columns] + ["Total"]]
        for cls_name, row_vals in ct.iterrows():
            vals = [int(v) for v in row_vals.values]
            ds_rows.append([str(cls_name)] + [str(v) for v in vals] + [str(sum(vals))])
        ds_tbl = Table(ds_rows, colWidths=[2.1 * inch] + [1.1 * inch] * (len(ct.columns) + 1))
        ds_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), EMERALD),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, CREAM_BG]),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBDCD4")),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(ds_tbl)
    else:
        story.append(
            Paragraph(
                "Dataset metadata file (<code>dataset.csv</code>) is pending preparation via "
                "<code>prepare_dataset.py</code>. No synthetic or fabricated counts are reported.",
                body,
            )
        )

    # ---- 7. AI Model Methodology & Real Evaluation ----
    story.append(Paragraph("7. AI Model Methodology and Evaluation Results", h_sec))
    story.append(
        Paragraph(
            "Transfer learning is applied using MobileNetV2 pretrained on ImageNet with its "
            "classification head replaced by GlobalAveragePooling2D, Dropout (0.35), and a "
            "Softmax output layer. Training data undergoes random horizontal flip, rotation, "
            "zoom, and contrast augmentation. Pixels are scaled to [-1, 1] matching MobileNetV2 "
            "preprocessing. During inference, normalized Shannon entropy and a configurable "
            "confidence threshold detect ambiguous or out-of-distribution inputs.",
            body,
        )
    )

    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        m_rows = [
            ["Metric", "Value"],
            ["Architecture", str(metrics.get("architecture", "MobileNetV2"))],
            ["Input Resolution", f"{metrics.get('image_size', [160, 160])[0]} × {metrics.get('image_size', [160, 160])[1]}"],
            ["Training / Validation / Test Images", f"{metrics.get('num_train')} / {metrics.get('num_val')} / {metrics.get('num_test')}"],
            ["Test Accuracy (Unseen Split)", f"{metrics.get('test_accuracy', 0) * 100:.2f}%"],
            ["Test Loss (Cross-Entropy)", f"{metrics.get('test_loss', 0):.4f}"],
        ]
        m_tbl = Table(m_rows, colWidths=[2.8 * inch, 3.7 * inch])
        m_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), EMERALD_DARK),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SAGE_BG]),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#A7F3D0")),
                    ("PADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(m_tbl)
        story.append(Spacer(1, 0.14 * inch))

        hist_img = _fit_image(HISTORY_PLOT_PATH, 6.4 * inch, 3.0 * inch)
        if hist_img:
            story.append(hist_img)
            story.append(Paragraph("Figure: Training and validation accuracy/loss curves.", small))

        cm_img = _fit_image(CONFUSION_MATRIX_PATH, 4.9 * inch, 3.6 * inch)
        if cm_img:
            story.append(cm_img)
            story.append(Paragraph("Figure: Confusion matrix evaluated on the held-out test split.", small))

        if CLASSIFICATION_REPORT_PATH.exists():
            rep = CLASSIFICATION_REPORT_PATH.read_text(encoding="utf-8").replace("\n", "<br/>").replace(" ", "&nbsp;")
            story.append(
                Paragraph(
                    f"<b>Classification Report:</b><br/><font face='Courier' size='8'>{rep}</font>",
                    body,
                )
            )
    else:
        story.append(
            Paragraph(
                "Model training metrics are not yet present in <code>models/training_metrics.json</code>. "
                "Re-run this report generator after executing <code>train_model.py</code> to embed "
                "authentic accuracy/loss plots and confusion matrix figures.",
                body,
            )
        )

    # ---- 8. Screenshots ----
    story.append(PageBreak())
    story.append(Paragraph("8. Working Application Screenshots", h_sec))
    screenshots = sorted(
        p for p in Path(SCREENSHOTS_DIR).glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    ) if Path(SCREENSHOTS_DIR).exists() else []

    if screenshots:
        for img_path in screenshots:
            rl_img = _fit_image(img_path, 6.4 * inch, 3.5 * inch)
            if rl_img:
                story.append(rl_img)
                caption = img_path.stem.replace("_", " ").title()
                story.append(Paragraph(f"Screenshot: {caption}", small))
                story.append(Spacer(1, 0.14 * inch))
    else:
        story.append(
            Paragraph(
                "No screenshots found in <code>screenshots/</code> yet. Capture real application "
                "screenshots before finalizing the submission PDF.",
                body,
            )
        )

    # ---- 9. Limitations ----
    story.append(Paragraph("9. Limitations and Safety Notice", h_sec))
    story.append(Paragraph(SAFETY_DISCLAIMER, body))
    story.append(
        Paragraph(
            "Additionally, the initial model focuses on six visible fruit classes "
            "(fresh/rotten apples, bananas, and oranges). Unusual lighting, partial occlusion, "
            "or unsupported foods may trigger uncertain outputs.",
            body,
        )
    )

    # ---- 10. Conclusion & Future Scope ----
    story.append(Paragraph("10. Conclusion and Future Scope", h_sec))
    story.append(
        Paragraph(
            f"{APP_NAME} demonstrates how lightweight deep learning, thoughtful UX design, "
            "and local data management can work together to reduce everyday household food waste "
            "without relying on paid cloud APIs. Future enhancements include expanding the dataset "
            "to additional fruits and vegetables, deploying a TensorFlow Lite model for mobile "
            "devices, adding OCR/barcode expiry scanning, and multi-stage ripeness grading.",
            body,
        )
    )

    doc.build(story)
    return output_path


if __name__ == "__main__":
    out = generate_report_pdf()
    print(f"Generated academic report PDF at: {out}")
