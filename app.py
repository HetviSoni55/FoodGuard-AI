"""FoodGuard AI — Intelligent Food Freshness Detection and Waste Prevention System.

Main Streamlit entry point containing all eight pages:
  1. Home
  2. AI Freshness Scanner
  3. Food Inventory
  4. Expiry Tracker
  5. Storage Guide
  6. Smart Recipes
  7. Waste Analytics
  8. About Project
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from utils.analytics import (
    build_inventory_dataframe,
    chart_category_distribution,
    chart_scan_history_summary,
    chart_scan_probabilities,
    chart_status_breakdown,
    chart_waste_trends,
    compute_dashboard_kpis,
)
from utils.config import (
    APP_NAME,
    APP_SUBTITLE,
    APP_TAGLINE,
    CLASSIFICATION_REPORT_PATH,
    CONFUSION_MATRIX_PATH,
    DATASET_CSV_PATH,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_EXPIRY_WARNING_DAYS,
    FOOD_CATEGORIES,
    HISTORY_PLOT_PATH,
    LOGO_PATH,
    NAV_PAGES,
    QUANTITY_UNITS,
    SAFETY_DISCLAIMER,
)
from utils.database import (
    add_inventory_item,
    clear_scan_history,
    delete_inventory_item,
    get_inventory_items,
    get_scan_history,
    get_setting,
    init_db,
    log_scan_result,
    parse_iso_date,
    set_setting,
    update_inventory_item,
    update_item_status,
)
from utils.model_utils import (
    is_model_ready,
    load_trained_model,
    load_training_metrics,
    predict_food_image,
    validate_and_open_image,
)
from utils.recipes import suggest_recipes
from utils.storage import get_storage_tip_for_food, load_storage_guides
from utils.ui_components import (
    badge_html,
    get_hero_visual_html,
    load_custom_css,
    render_empty_state,
    render_feature_card,
    render_kpi_card,
    render_page_header,
    render_sidebar_brand,
)

# ---------------------------------------------------------------------------
# Page setup & initialization
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title=f"{APP_NAME} — Detect Freshness. Reduce Waste.",
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else "🥬",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_db()
load_custom_css()

PAGE_NAMES = [name for name, _ in NAV_PAGES]
PAGE_LABELS = {name: f"{icon}  {name}" for name, icon in NAV_PAGES}

if "active_page" not in st.session_state or st.session_state["active_page"] not in PAGE_NAMES:
    st.session_state["active_page"] = "Home"


def navigate_to(page_name: str) -> None:
    """Switch active page safely from any button callback."""
    if page_name in PAGE_NAMES:
        st.session_state["active_page"] = page_name
        st.session_state["nav_radio"] = page_name


@st.cache_resource(show_spinner="Loading MobileNetV2 AI model into memory...")
def get_cached_model():
    """Load the trained Keras model once per server session (low-RAM friendly)."""
    return load_trained_model()


def get_warning_days() -> int:
    try:
        return max(0, int(get_setting("expiry_warning_days", str(DEFAULT_EXPIRY_WARNING_DAYS))))
    except ValueError:
        return DEFAULT_EXPIRY_WARNING_DAYS


def get_confidence_threshold() -> float:
    try:
        val = float(get_setting("confidence_threshold", str(DEFAULT_CONFIDENCE_THRESHOLD)))
        return min(0.95, max(0.35, val))
    except ValueError:
        return DEFAULT_CONFIDENCE_THRESHOLD


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------

with st.sidebar:
    render_sidebar_brand()
    st.markdown("---")

    if "nav_radio" not in st.session_state:
        st.session_state["nav_radio"] = st.session_state["active_page"]

    selected_page = st.radio(
        "Navigation",
        options=PAGE_NAMES,
        format_func=lambda p: PAGE_LABELS[p],
        key="nav_radio",
        label_visibility="collapsed",
    )
    st.session_state["active_page"] = selected_page

    st.markdown("---")
    model_ready, _ = is_model_ready()
    status_dot = "🟢" if model_ready else "🟠"
    status_text = "AI Model Loaded & Ready" if model_ready else "Model Pending Training"
    st.markdown(
        f"""
        <div class="fg-sidebar-note">
            <strong>{status_dot} System Status</strong><br/>
            {status_text}<br/>
            <span style="opacity:0.85;">Storage: Local SQLite DB</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='font-size:0.72rem;opacity:0.75;margin-top:0.8rem;'>"
        "BTech Academic AI Project<br/>Zero paid APIs · Local &amp; private</p>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page 1: Home
# ---------------------------------------------------------------------------

def page_home() -> None:
    warning_days = get_warning_days()
    items = get_inventory_items()
    kpis = compute_dashboard_kpis(items, warning_days=warning_days)
    scans = get_scan_history(limit=200)

    hero_left, hero_right = st.columns([1.22, 1.0], gap="large")
    with hero_left:
        st.markdown(
            f"""
            <div class="fg-hero">
                <span class="fg-hero-pill">🌿 AI-Powered Food Waste Prevention</span>
                <h1 class="fg-hero-title">{APP_NAME}</h1>
                <div class="fg-hero-tagline">{APP_TAGLINE}</div>
                <p class="fg-hero-desc">
                    An intelligent deep-learning companion built with <strong>MobileNetV2</strong>,
                    <strong>TensorFlow</strong>, and <strong>SQLite</strong> that inspects visible
                    freshness in apples, bananas, and oranges, tracks household expiry dates,
                    and turns soon-to-expire ingredients into safe, practical meals.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns([1, 1])
        with c1:
            st.button(
                "🔍  Scan Food Now",
                type="primary",
                use_container_width=True,
                on_click=navigate_to,
                args=("AI Freshness Scanner",),
            )
        with c2:
            st.button(
                "🧺  Manage Inventory",
                use_container_width=True,
                on_click=navigate_to,
                args=("Food Inventory",),
            )
    with hero_right:
        st.markdown(get_hero_visual_html(), unsafe_allow_html=True)

    # Live KPI snapshot
    st.markdown("### Live Household Snapshot")
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Active Items", kpis["active_items"], "Tracked in SQLite", "green")
    with k2:
        render_kpi_card(
            "Expiring Soon",
            kpis["expiring_soon"],
            f"Within {warning_days} day(s)",
            "orange",
        )
    with k3:
        render_kpi_card("Expired", kpis["expired_active"], "Needs attention", "red")
    with k4:
        render_kpi_card("AI Scans", len(scans), "Logged predictions", "slate")

    # Key features
    st.markdown("### Key Features")
    f1, f2, f3 = st.columns(3)
    with f1:
        render_feature_card(
            "🔍",
            "Deep Learning Freshness Scan",
            "Upload or capture fruit photos for real MobileNetV2 classification across fresh and rotten apples, bananas, and oranges with honest uncertainty alerts.",
        )
        render_feature_card(
            "🧊",
            "Smart Storage Guide",
            "Practical refrigeration, moisture, and ethylene-separation guidance across fruits, vegetables, dairy, grains, herbs, and bakery items.",
        )
    with f2:
        render_feature_card(
            "🧺",
            "Persistent Food Inventory",
            "Add, edit, search, filter, consume, or discard items anytime. Every record is stored safely in a local SQLite database across restarts.",
        )
        render_feature_card(
            "🍳",
            "Safe Recipe Suggestions",
            "Local recipe matching prioritizes fresh ingredients nearing expiry while strictly excluding expired, spoiled, or questionable items.",
        )
    with f3:
        render_feature_card(
            "⏰",
            "Expiry Date Tracker",
            "Color-coded urgency indicators (Green, Orange, Red) with customizable warning windows to catch items before they spoil.",
        )
        render_feature_card(
            "📊",
            "Waste Analytics Dashboard",
            "Interactive Plotly charts reveal category distribution, consumed vs. discarded trends, and AI scan history from your real data.",
        )

    # How the AI System Works
    st.markdown("### How the AI System Works")
    s1, s2, s3, s4 = st.columns(4)
    steps = [
        ("1", "Capture Image", "Upload a JPG/PNG photo or snap a fruit image with your camera."),
        ("2", "Preprocess", "Resize to the model input shape and normalize RGB pixel values to [-1, 1]."),
        ("3", "MobileNetV2 CNN", "Extract visual cues of color, bruising, dark spots, and mold with transfer learning."),
        ("4", "Confidence Check", "Verify confidence & entropy; show fresh/spoiled status or flag uncertain inputs."),
    ]
    for col, (num, title, desc) in zip([s1, s2, s3, s4], steps):
        with col:
            st.markdown(
                f"""
                <div class="fg-step">
                    <div class="fg-step-num">{num}</div>
                    <h4 style="margin:0 0 0.35rem 0;font-size:1rem;">{title}</h4>
                    <p style="margin:0;font-size:0.86rem;color:#4B635B;line-height:1.5;">{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Benefits of reducing food waste
    st.markdown("### Why Reducing Food Waste Matters")
    b1, b2, b3 = st.columns(3)
    with b1:
        render_feature_card(
            "🌍",
            "Environmental Protection",
            "Food decomposing in landfills releases methane, a potent greenhouse gas. Eating what you buy helps conserve soil, water, and energy.",
        )
    with b2:
        render_feature_card(
            "💰",
            "Household Savings",
            "Tracking quantities and expiry dates cuts duplicate grocery purchases and helps households save money on food they actually consume.",
        )
    with b3:
        render_feature_card(
            "🥗",
            "Smarter Meal Planning",
            "Using fresh ingredients at peak ripeness improves nutrition and encourages creative, simple cooking with items already at home.",
        )

    # Quick navigation strip
    st.markdown("### Quick Navigation")
    q1, q2, q3, q4 = st.columns(4)
    nav_cards = [
        (q1, "⏰  Expiry Tracker", "Expiry Tracker"),
        (q2, "🍳  Smart Recipes", "Smart Recipes"),
        (q3, "📊  Waste Analytics", "Waste Analytics"),
        (q4, "📘  About Project", "About Project"),
    ]
    for col, label, target in nav_cards:
        with col:
            st.button(label, use_container_width=True, on_click=navigate_to, args=(target,))


# ---------------------------------------------------------------------------
# Page 2: AI Food Freshness Scanner
# ---------------------------------------------------------------------------

def page_scanner() -> None:
    render_page_header(
        "🔍",
        "AI Food Freshness Scanner",
        "Upload or capture a photo of an apple, banana, or orange for real MobileNetV2 freshness analysis.",
    )

    st.markdown(
        f'<div class="fg-disclaimer"><strong>⚠️ Food Safety Disclaimer:</strong> {SAFETY_DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )

    ready, status_msg = is_model_ready()
    if not ready:
        st.warning(
            f"**AI Model Not Ready Yet:** {status_msg}\n\n"
            "FoodGuard AI strictly refuses to generate fake predictions or random confidence scores. "
            "Once you complete **Phase 3 (Dataset Preparation & MobileNetV2 Training)**, "
            "this scanner will automatically activate with your real trained model."
        )
        st.info(
            "**Supported classes after training:** Fresh Apple · Rotten Apple · "
            "Fresh Banana · Rotten Banana · Fresh Orange · Rotten Orange"
        )
        with st.expander("How to train the model (CLI steps)"):
            st.code(
                "python prepare_dataset.py\npython train_model.py",
                language="bash",
            )
    else:
        st.success(
            "🟢 Trained **MobileNetV2** model detected in `models/`. Ready for real inference."
        )

    # Confidence threshold control (persisted)
    with st.expander("Scanner Sensitivity Settings", expanded=False):
        current_thresh = get_confidence_threshold()
        new_thresh = st.slider(
            "Minimum confidence threshold (below this, result is flagged as Uncertain)",
            min_value=0.40,
            max_value=0.90,
            value=current_thresh,
            step=0.05,
            format="%.2f",
        )
        if abs(new_thresh - current_thresh) > 1e-6:
            set_setting("confidence_threshold", f"{new_thresh:.2f}")
            st.toast(f"Confidence threshold updated to {int(new_thresh * 100)}%")

    tab_upload, tab_camera = st.tabs(["📁 Upload Image", "📷 Capture with Camera"])
    uploaded_source = None
    source_name = "uploaded_image"

    with tab_upload:
        file_upload = st.file_uploader(
            "Choose a food image (JPG, JPEG, or PNG)",
            type=["jpg", "jpeg", "png"],
            help="Use a clear, well-lit close-up of a single apple, banana, or orange.",
        )
        if file_upload is not None:
            uploaded_source = file_upload
            source_name = file_upload.name

    with tab_camera:
        cam_photo = st.camera_input("Take a photo of the fruit")
        if cam_photo is not None:
            uploaded_source = cam_photo
            source_name = f"camera_{date.today().isoformat()}.png"

    if uploaded_source is not None:
        try:
            pil_image = validate_and_open_image(uploaded_source)
        except ValueError as err:
            st.error(str(err))
            pil_image = None

        if pil_image is not None:
            col_img, col_res = st.columns([1.0, 1.15], gap="large")
            with col_img:
                st.markdown("#### Image Preview")
                st.image(pil_image, caption=f"{source_name} ({pil_image.width}×{pil_image.height}px)", use_container_width=True)
                analyze_clicked = st.button(
                    "🧠  Analyse Food",
                    type="primary",
                    use_container_width=True,
                    disabled=not ready,
                )

            with col_res:
                st.markdown("#### Analysis Output")
                if analyze_clicked and ready:
                    with st.spinner("Running MobileNetV2 freshness analysis..."):
                        try:
                            model, class_names, img_size = get_cached_model()
                            result = predict_food_image(
                                pil_image,
                                model=model,
                                class_names=class_names,
                                image_size=img_size,
                                confidence_threshold=get_confidence_threshold(),
                            )
                            log_scan_result(
                                image_name=source_name,
                                predicted_class=result["predicted_class"],
                                food_category=result["food_category"],
                                freshness_status=result["freshness_status"],
                                confidence=result["confidence"],
                                entropy=result["normalized_entropy"],
                                is_uncertain=result["is_uncertain"],
                                top_predictions=result["top_predictions"],
                            )
                            st.session_state["last_scan_result"] = result
                            st.session_state["last_scan_name"] = source_name
                        except Exception as exc:
                            st.error(f"Inference failed: {exc}")

                last = st.session_state.get("last_scan_result")
                if last and st.session_state.get("last_scan_name") == source_name:
                    conf_pct = last["confidence"] * 100.0
                    if last["is_uncertain"]:
                        st.markdown(
                            f"""
                            <div class="fg-result-card fg-result-uncertain">
                                {badge_html("Uncertain Result", "orange")}
                                <h2 style="margin:0.55rem 0 0.3rem 0;color:#92400E;">Unable to Confirm Freshness</h2>
                                <p style="margin:0 0 0.45rem 0;font-size:0.92rem;color:#78350F;">
                                    {last['uncertain_reason']}
                                </p>
                                <p style="margin:0;font-size:0.84rem;color:#78350F;">
                                    <strong>Highest score:</strong> {conf_pct:.1f}% ·
                                    <strong>Entropy:</strong> {last['normalized_entropy']:.2f}
                                </p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    elif "Spoiled" in last["freshness_status"]:
                        st.markdown(
                            f"""
                            <div class="fg-result-card fg-result-spoiled">
                                {badge_html("Spoiled-Looking", "red")}
                                <h2 style="margin:0.55rem 0 0.25rem 0;color:#991B1B;">
                                    {last['food_category']} — {last['freshness_status']}
                                </h2>
                                <p style="margin:0;font-size:0.95rem;color:#7F1D1D;">
                                    <strong>Model Confidence:</strong> {conf_pct:.1f}%
                                </p>
                                <p style="margin:0.55rem 0 0 0;font-size:0.86rem;color:#7F1D1D;">
                                    Visible signs resemble spoilage. Do <strong>not</strong> use this item in recipes;
                                    inspect carefully and consider discarding/composting it safely.
                                </p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f"""
                            <div class="fg-result-card fg-result-fresh">
                                {badge_html("Fresh-Looking", "green")}
                                <h2 style="margin:0.55rem 0 0.25rem 0;color:#065F46;">
                                    {last['food_category']} — {last['freshness_status']}
                                </h2>
                                <p style="margin:0;font-size:0.95rem;color:#065F46;">
                                    <strong>Model Confidence:</strong> {conf_pct:.1f}%
                                </p>
                                <p style="margin:0.55rem 0 0 0;font-size:0.86rem;color:#065F46;">
                                    Surface appearance matches fresh examples. Store properly and always
                                    check smell and firmness before eating.
                                </p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    if last["top_predictions"]:
                        st.plotly_chart(
                            chart_scan_probabilities(last["top_predictions"]),
                            use_container_width=True,
                        )

                    # Storage recommendation for recognized fruit
                    if not last["is_uncertain"] and last["food_category"]:
                        tip = get_storage_tip_for_food(last["food_category"])
                        with st.container(border=True):
                            st.markdown(f"**🧊 Storage Recommendation for {tip['item']}**")
                            st.write(f"**Best method:** {tip['method']} ({tip['temp_hint']})")
                            st.write(tip["tips"])
                elif not ready:
                    st.info("Train the MobileNetV2 model in Phase 3 to enable analysis.")
                else:
                    st.info("Click **Analyse Food** to run real MobileNetV2 freshness detection.")

    # Scan history section
    st.markdown("---")
    h_col, c_col = st.columns([4, 1])
    with h_col:
        st.markdown("### Prediction History")
    with c_col:
        scans = get_scan_history(limit=50)
        if scans and st.button("🗑️ Clear History", use_container_width=True):
            clear_scan_history()
            st.toast("Scan history cleared.")
            st.rerun()

    if not scans:
        render_empty_state(
            "🕘",
            "No Scans Recorded Yet",
            "Real AI predictions you run above will automatically be saved here in SQLite.",
        )
    else:
        rows = [
            {
                "Time": s["scanned_at"].replace("T", " "),
                "Image": s["image_name"],
                "Category": s["food_category"] or "—",
                "Classification": s["freshness_status"],
                "Confidence (%)": round(s["confidence"] * 100, 1),
                "Uncertain": "Yes" if s["is_uncertain"] else "No",
            }
            for s in scans
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Page 3: Food Inventory Management
# ---------------------------------------------------------------------------

def page_inventory() -> None:
    render_page_header(
        "🧺",
        "Food Inventory Management",
        "Add, edit, search, and track household food items persistently using SQLite.",
    )

    warning_days = get_warning_days()

    # Add Item Form
    with st.expander("➕  Add New Food Item", expanded=True):
        with st.form("add_item_form", clear_on_submit=True):
            c1, c2, c3, c4 = st.columns([1.8, 1.2, 0.8, 0.8])
            name = c1.text_input("Food Item Name *", placeholder="e.g., Red Apples, Milk, Spinach")
            category = c2.selectbox("Category *", FOOD_CATEGORIES)
            quantity = c3.number_input("Quantity *", min_value=0.1, value=1.0, step=0.5)
            unit = c4.selectbox("Unit", QUANTITY_UNITS)

            d1, d2, d3 = st.columns([1, 1, 1.1])
            purchase_date = d1.date_input("Purchase Date", value=date.today())
            expiry_date = d2.date_input("Expiry Date", value=date.today() + timedelta(days=5))
            freshness_note = d3.selectbox(
                "Observed Condition",
                options=["fresh", "questionable", "spoiled"],
                format_func=lambda x: x.title(),
                help="Items marked questionable or spoiled are automatically excluded from recipe suggestions.",
            )
            notes = st.text_input("Notes (optional)", placeholder="e.g., Stored in crisper drawer")
            submitted = st.form_submit_button("💾  Save Food Item", type="primary")

            if submitted:
                try:
                    add_inventory_item(
                        name=name,
                        category=category,
                        quantity=quantity,
                        unit=unit,
                        purchase_date=purchase_date.isoformat(),
                        expiry_date=expiry_date.isoformat(),
                        notes=notes,
                        freshness_note=freshness_note,
                    )
                    st.success(f"Added **{name.strip()}** to your inventory!")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

    # Search & filter bar
    st.markdown("### Saved Inventory")
    f1, f2, f3 = st.columns([1.8, 1.1, 1.0])
    search_text = f1.text_input("Search items", placeholder="Type item name or notes...")
    filter_cat = f2.selectbox("Filter by Category", ["All"] + FOOD_CATEGORIES)
    filter_status = f3.selectbox(
        "Filter by Status",
        ["All", "active", "consumed", "discarded"],
        index=1,
        format_func=lambda s: s.title(),
    )

    items = get_inventory_items(
        status=filter_status,
        category=filter_cat,
        search=search_text,
    )

    if not items:
        render_empty_state(
            "🧺",
            "No Matching Inventory Items",
            "Use the form above to add food items, or adjust your search and filter selections.",
        )
        return

    df = build_inventory_dataframe(items, warning_days=warning_days)

    for _, row in df.iterrows():
        item_id = int(row["id"])
        status = row["status"]
        expiry_tone = row["expiry_color"] if status == "active" else "slate"
        status_tone = {"active": "green", "consumed": "slate", "discarded": "red"}.get(status, "slate")

        with st.container(border=True):
            left, right = st.columns([2.6, 1.4])
            with left:
                freshness_badge = ""
                if row["freshness_note"] in {"spoiled", "questionable"}:
                    freshness_badge = " " + badge_html(row["freshness_note"].title(), "red")

                st.markdown(
                    f"**{row['name']}** &nbsp; "
                    f"{badge_html(row['category'], 'slate')} "
                    f"{badge_html(row['expiry_label'] if status == 'active' else status.title(), expiry_tone)} "
                    f"{badge_html(status.title(), status_tone)}"
                    f"{freshness_badge}",
                    unsafe_allow_html=True,
                )
                st.caption(
                    f"Qty: {row['quantity']:g} {row['unit']}  |  "
                    f"Purchased: {row['purchase_date']}  |  "
                    f"Expiry: {row['expiry_date']}"
                    + (f"  |  Note: {row['notes']}" if row.get("notes") else "")
                )

            with right:
                a1, a2, a3 = st.columns(3)
                if status == "active":
                    if a1.button("✔ Used", key=f"consume_{item_id}", help="Mark as consumed", use_container_width=True):
                        update_item_status(item_id, "consumed")
                        st.toast(f"Marked '{row['name']}' as consumed!")
                        st.rerun()
                    if a2.button("✖ Toss", key=f"discard_{item_id}", help="Mark as discarded", use_container_width=True):
                        update_item_status(item_id, "discarded")
                        st.toast(f"Marked '{row['name']}' as discarded.")
                        st.rerun()
                else:
                    if a1.button("↩ Restore", key=f"restore_{item_id}", help="Move back to active", use_container_width=True):
                        update_item_status(item_id, "active")
                        st.rerun()
                    a2.write("")
                if a3.button("🗑", key=f"delete_{item_id}", help="Delete permanently", use_container_width=True):
                    delete_inventory_item(item_id)
                    st.toast(f"Deleted '{row['name']}'.")
                    st.rerun()

            with st.expander(f"Edit '{row['name']}'", expanded=False):
                with st.form(f"edit_form_{item_id}"):
                    ec1, ec2, ec3, ec4 = st.columns([1.8, 1.2, 0.8, 0.8])
                    e_name = ec1.text_input("Name", value=row["name"])
                    cat_idx = FOOD_CATEGORIES.index(row["category"]) if row["category"] in FOOD_CATEGORIES else 0
                    e_cat = ec2.selectbox("Category", FOOD_CATEGORIES, index=cat_idx)
                    e_qty = ec3.number_input("Quantity", min_value=0.1, value=float(row["quantity"]), step=0.5)
                    unit_idx = QUANTITY_UNITS.index(row["unit"]) if row["unit"] in QUANTITY_UNITS else 0
                    e_unit = ec4.selectbox("Unit", QUANTITY_UNITS, index=unit_idx)

                    ed1, ed2, ed3 = st.columns([1, 1, 1.1])
                    e_pdate = ed1.date_input("Purchase Date", value=parse_iso_date(row["purchase_date"]))
                    e_edate = ed2.date_input("Expiry Date", value=parse_iso_date(row["expiry_date"]))
                    fresh_opts = ["fresh", "questionable", "spoiled"]
                    f_idx = fresh_opts.index(row["freshness_note"]) if row["freshness_note"] in fresh_opts else 0
                    e_fresh = ed3.selectbox("Observed Condition", fresh_opts, index=f_idx, format_func=lambda x: x.title())
                    e_notes = st.text_input("Notes", value=row.get("notes") or "")

                    if st.form_submit_button("Update Item", type="primary"):
                        try:
                            update_inventory_item(
                                item_id=item_id,
                                name=e_name,
                                category=e_cat,
                                quantity=e_qty,
                                unit=e_unit,
                                purchase_date=e_pdate.isoformat(),
                                expiry_date=e_edate.isoformat(),
                                notes=e_notes,
                                freshness_note=e_fresh,
                            )
                            st.success(f"Updated **{e_name.strip()}**.")
                            st.rerun()
                        except ValueError as exc:
                            st.error(str(exc))


# ---------------------------------------------------------------------------
# Page 4: Expiry Date Tracker
# ---------------------------------------------------------------------------

def page_expiry_tracker() -> None:
    render_page_header(
        "⏰",
        "Expiry Date Tracker",
        "Monitor days remaining on active inventory with color-coded alerts and configurable thresholds.",
    )

    current_warn = get_warning_days()
    with st.container(border=True):
        s1, s2 = st.columns([2.2, 1.0])
        with s1:
            new_warn = st.slider(
                "Orange Warning Threshold (days remaining)",
                min_value=1,
                max_value=14,
                value=max(1, current_warn),
                help="Green: more than threshold days left · Orange: 0 to threshold days · Red: past expiry.",
            )
        with s2:
            st.markdown(
                f"""
                <div style="padding-top:0.4rem;font-size:0.84rem;line-height:1.7;">
                    {badge_html(f"Green: > {new_warn} days", "green")}<br/>
                    {badge_html(f"Orange: 0–{new_warn} days", "orange")}<br/>
                    {badge_html("Red: Expired (< 0 days)", "red")}
                </div>
                """,
                unsafe_allow_html=True,
            )
        if new_warn != current_warn:
            set_setting("expiry_warning_days", str(new_warn))
            current_warn = new_warn
            st.toast(f"Expiry alert threshold saved: {new_warn} days.")

    active_items = get_inventory_items(status="active")
    if not active_items:
        render_empty_state(
            "📅",
            "No Active Items to Track",
            "Add food items on the Food Inventory page to see live countdowns and expiry alerts.",
        )
        return

    df = build_inventory_dataframe(active_items, warning_days=current_warn)
    expired_df = df[df["expiry_code"] == "expired"].sort_values("days_remaining")
    soon_df = df[df["expiry_code"] == "expiring_soon"].sort_values("days_remaining")
    safe_df = df[df["expiry_code"] == "safe"].sort_values("days_remaining")

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Expired (Red)", len(expired_df), "Discard or inspect immediately", "red")
    with k2:
        render_kpi_card(
            "Expiring Soon (Orange)",
            len(soon_df),
            f"Within {current_warn} day(s)",
            "orange",
        )
    with k3:
        render_kpi_card("Fresh Window (Green)", len(safe_df), f"More than {current_warn} day(s)", "green")

    if not expired_df.empty:
        st.error(f"⚠️ **{len(expired_df)} expired item(s)** found in your active inventory.")
        for _, r in expired_df.iterrows():
            c1, c2 = st.columns([3.5, 1])
            c1.markdown(
                f"{badge_html('RED', 'red')} &nbsp; **{r['name']}** ({r['quantity']:g} {r['unit']}) — "
                f"{r['expiry_label']} *(Expiry: {r['expiry_date']})*",
                unsafe_allow_html=True,
            )
            if c2.button("Mark Discarded", key=f"exp_toss_{int(r['id'])}", use_container_width=True):
                update_item_status(int(r["id"]), "discarded")
                st.rerun()

    if not soon_df.empty:
        st.warning(f"⏳ **{len(soon_df)} item(s)** expiring within {current_warn} day(s). Check **Smart Recipes**!")
        for _, r in soon_df.iterrows():
            c1, c2 = st.columns([3.5, 1])
            c1.markdown(
                f"{badge_html('ORANGE', 'orange')} &nbsp; **{r['name']}** ({r['quantity']:g} {r['unit']}) — "
                f"{r['expiry_label']} *(Expiry: {r['expiry_date']})*",
                unsafe_allow_html=True,
            )
            if c2.button("Mark Consumed", key=f"soon_eat_{int(r['id'])}", use_container_width=True):
                update_item_status(int(r["id"]), "consumed")
                st.rerun()

    if not safe_df.empty:
        st.success(f"✅ **{len(safe_df)} item(s)** have more than {current_warn} days remaining.")
        table = safe_df[["name", "category", "quantity", "unit", "expiry_date", "expiry_label"]].rename(
            columns={
                "name": "Item",
                "category": "Category",
                "quantity": "Qty",
                "unit": "Unit",
                "expiry_date": "Expiry Date",
                "expiry_label": "Remaining",
            }
        )
        st.dataframe(table, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Page 5: Smart Storage Recommendations
# ---------------------------------------------------------------------------

def page_storage_guide() -> None:
    render_page_header(
        "🧊",
        "Smart Storage Recommendations",
        "Practical refrigeration, moisture, and pantry tips to keep common foods fresher — without fake shelf-life guarantees.",
    )

    guides = load_storage_guides()
    if not guides:
        st.error("Storage guide dataset (`data/storage_guides.json`) was not found.")
        return

    categories = list(guides.keys())
    col_sel, col_search = st.columns([1.2, 1.8])
    chosen = col_sel.selectbox("Choose Food Category", ["All Categories"] + categories)
    query = col_search.text_input("Search food item or tip", placeholder="e.g., apple, milk, spinach, rice...")

    shown = 0
    for cat_name, cat_data in guides.items():
        if chosen != "All Categories" and cat_name != chosen:
            continue

        entries = cat_data.get("guidelines", [])
        if query.strip():
            q = query.strip().lower()
            entries = [
                e for e in entries
                if q in e.get("item", "").lower()
                or q in e.get("tips", "").lower()
                or q in e.get("method", "").lower()
                or q in cat_name.lower()
            ]
        if not entries:
            continue

        shown += 1
        st.markdown(f"### {cat_data.get('icon', '📦')} {cat_name}")
        st.caption(cat_data.get("summary", ""))

        cols = st.columns(2)
        for idx, entry in enumerate(entries):
            with cols[idx % 2]:
                st.markdown(
                    f"""
                    <div class="fg-card">
                        <h3>{entry['item']}</h3>
                        <p style="margin-bottom:0.45rem;">{badge_html(entry['method'], 'green')}</p>
                        <p style="font-size:0.82rem;color:#059669;font-weight:600;margin-bottom:0.45rem;">
                            Zone: {entry['temp_hint']}
                        </p>
                        <p>{entry['tips']}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        if cat_data.get("avoid"):
            st.info(f"**What to avoid ({cat_name}):** {cat_data['avoid']}")

    if shown == 0:
        render_empty_state(
            "🔎",
            "No Matching Storage Tips",
            "Try another search keyword or switch to 'All Categories'.",
        )


# ---------------------------------------------------------------------------
# Page 6: Smart Recipe Suggestions
# ---------------------------------------------------------------------------

def page_recipes() -> None:
    render_page_header(
        "🍳",
        "Smart Recipe Suggestions",
        "Local recipe matching powered by your safe, non-expired ingredients — no paid API keys required.",
    )

    warning_days = get_warning_days()
    all_items = get_inventory_items(status="active")

    c1, c2 = st.columns([2, 1])
    expiring_only = c1.toggle(
        f"Only match ingredients expiring within {warning_days} day(s)",
        value=False,
    )
    max_time = c2.slider("Max prep time (minutes)", min_value=5, max_value=40, value=30, step=5)

    result = suggest_recipes(
        inventory_items=all_items,
        warning_days=warning_days,
        prioritize_expiring_only=expiring_only,
    )

    # Always be transparent about excluded unsafe items
    if result["excluded_items"]:
        excluded_names = ", ".join(
            f"{it['name']} ({it['exclude_reason']})" for it in result["excluded_items"]
        )
        st.warning(
            f"**Excluded for Safety:** The following items were automatically excluded from "
            f"recipe suggestions: {excluded_names}."
        )

    if not result["safe_items"]:
        render_empty_state(
            "🥗",
            "No Safe Active Ingredients Found",
            "Add fresh, non-expired food items in Food Inventory (e.g., apple, banana, orange, bread, milk, spinach) to receive recipe ideas.",
        )
        return

    recs = [r for r in result["recommendations"] if r["prep_time_min"] <= max_time]
    if not recs:
        render_empty_state(
            "🍲",
            "No Matching Recipes for Current Filter",
            "Try turning off the 'expiring only' toggle, increasing max prep time, or adding more pantry items.",
        )
        return

    st.success(
        f"Showing **{len(recs)} recipe idea(s)** matched from your safe inventory "
        f"({len(result['expiring_safe_items'])} fresh item(s) expiring within {warning_days} day(s))."
    )

    for rec in recs:
        exp_tags = " ".join(badge_html(f"Rescues {e}", "orange") for e in rec["matched_expiring"])
        matched_tags = " ".join(badge_html(f"Have: {m}", "green") for m in rec["matched_key"])
        missing_text = ", ".join(rec["missing_key"]) if rec["missing_key"] else "None — all key ingredients ready!"

        st.markdown(
            f"""
            <div class="fg-recipe-card">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;">
                    <h3 style="margin:0;color:#064E3B;">🍽️ {rec['name']}</h3>
                    <div>
                        {badge_html(rec['category'], 'slate')}
                        {badge_html(f"⏱ {rec['prep_time_min']} min", 'green')}
                        {badge_html(f"{rec['match_percent']}% key match", 'slate')}
                    </div>
                </div>
                <div style="margin:0.55rem 0 0.35rem 0;">{exp_tags} {matched_tags}</div>
                <p style="margin:0.2rem 0;font-size:0.86rem;color:#4B635B;">
                    <strong>Key ingredients:</strong> {', '.join(rec['key_ingredients'])} &nbsp;|&nbsp;
                    <strong>Missing:</strong> {missing_text}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander(f"View preparation steps — {rec['name']}"):
            if rec.get("optional_ingredients"):
                st.write(f"**Optional add-ins:** {', '.join(rec['optional_ingredients'])}")
            for idx, step in enumerate(rec.get("steps", []), start=1):
                st.write(f"**{idx}.** {step}")
            if rec.get("tip"):
                st.caption(f"💡 Tip: {rec['tip']}")


# ---------------------------------------------------------------------------
# Page 7: Food Waste Analytics Dashboard
# ---------------------------------------------------------------------------

def page_analytics() -> None:
    render_page_header(
        "📊",
        "Food Waste Analytics Dashboard",
        "Interactive charts built directly from your real SQLite inventory records and AI scan history.",
    )

    warning_days = get_warning_days()
    items = get_inventory_items()
    scans = get_scan_history(limit=500)
    kpis = compute_dashboard_kpis(items, warning_days=warning_days)

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Total Logged", kpis["total_items"], "All time items", "slate")
    with k2:
        render_kpi_card("Approaching Expiry", kpis["expiring_soon"], f"≤ {warning_days} days", "orange")
    with k3:
        render_kpi_card("Expired Active", kpis["expired_active"], "Past expiry", "red")
    with k4:
        render_kpi_card("Consumed", kpis["consumed"], "Waste prevented", "green")
    with k5:
        render_kpi_card("Discarded", kpis["discarded"], "Recorded waste", "red")

    if not items and not scans:
        render_empty_state(
            "📈",
            "No Data Yet — Start Tracking!",
            "Add household food items in Food Inventory or scan fruit in the AI Freshness Scanner to populate real interactive analytics.",
        )
        return

    if items:
        df = build_inventory_dataframe(items, warning_days=warning_days)
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(chart_category_distribution(df), use_container_width=True)
        with c2:
            st.plotly_chart(chart_status_breakdown(df), use_container_width=True)

        trend_fig = chart_waste_trends(df)
        if trend_fig is not None:
            st.plotly_chart(trend_fig, use_container_width=True)
        else:
            st.info(
                "Mark items as **Consumed** or **Discarded** in Food Inventory to visualize "
                "your food waste trend over time."
            )

        # Quick waste-prevention rate calculation
        closed_total = kpis["consumed"] + kpis["discarded"]
        if closed_total > 0:
            saved_rate = (kpis["consumed"] / closed_total) * 100.0
            st.success(
                f"🌱 **Consumption Rate:** You have consumed **{saved_rate:.1f}%** "
                f"({kpis['consumed']} of {closed_total}) of your completed food items."
            )
    else:
        render_empty_state(
            "🧺",
            "Inventory Charts Waiting for Data",
            "Add food items on the Food Inventory page to see category and waste charts.",
        )

    st.markdown("### AI Scan History Insights")
    if not scans:
        render_empty_state(
            "🔍",
            "No AI Scans Logged Yet",
            "Once you run predictions on the AI Freshness Scanner page, outcome statistics will appear here.",
        )
    else:
        sc1, sc2 = st.columns([1.0, 1.35])
        with sc1:
            st.plotly_chart(chart_scan_history_summary(scans), use_container_width=True)
        with sc2:
            scan_df = pd.DataFrame(
                [
                    {
                        "Date": s["scanned_at"][:10],
                        "Image": s["image_name"],
                        "Prediction": s["freshness_status"],
                        "Food": s["food_category"] or "—",
                        "Confidence %": round(s["confidence"] * 100, 1),
                    }
                    for s in scans[:15]
                ]
            )
            st.dataframe(scan_df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Page 8: About Project
# ---------------------------------------------------------------------------

def page_about() -> None:
    render_page_header(
        "📘",
        "About FoodGuard AI",
        f"{APP_SUBTITLE} — BTech Academic AI Project Overview",
    )

    c1, c2 = st.columns(2)
    with c1:
        render_feature_card(
            "🎯",
            "Problem Statement",
            "Every year, households discard large amounts of edible food due to poor expiry visibility, uncertain freshness assessment, and improper storage. Manual tracking is error-prone and reactive.",
        )
        render_feature_card(
            "🧠",
            "AI Methodology",
            "FoodGuard AI applies MobileNetV2 transfer learning pretrained on ImageNet, fine-tuned on labeled fresh and rotten apple, banana, and orange images using stratified train/validation/test splits, data augmentation, and uncertainty gating via confidence and entropy thresholds.",
        )
    with c2:
        render_feature_card(
            "🚀",
            "Project Objectives",
            "Build a CPU-friendly deep learning scanner for visible fruit spoilage, pair it with persistent SQLite inventory and expiry tracking, suggest safe recipes from expiring items, and present honest food-waste analytics.",
        )
        render_feature_card(
            "🛠️",
            "Technologies Used",
            "Python 3.10 · Streamlit · TensorFlow & Keras (CPU) · MobileNetV2 · NumPy · Pandas · Pillow · Plotly · SQLite · Scikit-learn · Matplotlib · ReportLab · Custom CSS.",
        )

    # Real Model Evaluation Metrics (only shown if genuinely trained!)
    st.markdown("### Real Model Evaluation Metrics")
    metrics = load_training_metrics()
    if metrics:
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_kpi_card("Test Accuracy", f"{metrics.get('test_accuracy', 0) * 100:.2f}%", "Held-out test split", "green")
        with m2:
            render_kpi_card("Test Loss", f"{metrics.get('test_loss', 0):.4f}", "Cross-entropy loss", "slate")
        with m3:
            render_kpi_card("Train Images", metrics.get("num_train", "—"), "Augmented on the fly", "green")
        with m4:
            render_kpi_card("Test Images", metrics.get("num_test", "—"), "Unseen evaluation set", "orange")

        p1, p2 = st.columns(2)
        if HISTORY_PLOT_PATH.exists():
            with p1:
                st.image(str(HISTORY_PLOT_PATH), caption="Training & Validation Accuracy / Loss", use_container_width=True)
        if CONFUSION_MATRIX_PATH.exists():
            with p2:
                st.image(str(CONFUSION_MATRIX_PATH), caption="Test Set Confusion Matrix", use_container_width=True)
        if CLASSIFICATION_REPORT_PATH.exists():
            with st.expander("View Full Classification Report"):
                st.code(CLASSIFICATION_REPORT_PATH.read_text(encoding="utf-8"), language="text")
    else:
        st.info(
            "Real evaluation metrics, training curves, confusion matrix, and classification report "
            "will appear here automatically once `train_model.py` completes. No placeholder numbers are shown."
        )

    st.markdown("### Dataset Status")
    if DATASET_CSV_PATH.exists():
        ds_df = pd.read_csv(DATASET_CSV_PATH)
        st.success(f"`dataset.csv` loaded with **{len(ds_df)} real labeled image records**.")
        st.dataframe(ds_df.groupby(["split", "class_label"]).size().unstack(fill_value=0), use_container_width=True)
    else:
        st.info("`dataset.csv` has not been generated yet. Run `prepare_dataset.py` in Phase 3.")

    l1, l2 = st.columns(2)
    with l1:
        render_feature_card(
            "⚠️",
            "Model Limitations",
            "Currently trained on 6 visible classes (fresh/rotten apples, bananas, oranges). Cannot detect invisible microbial contamination, toxins, odors, or internal decay. Lighting, occlusion, and out-of-distribution foods may trigger uncertain predictions.",
        )
    with l2:
        render_feature_card(
            "🔮",
            "Environmental Benefits & Future Scope",
            "Reducing household waste lowers methane emissions, saves water, and cuts grocery bills. Future work can expand to more produce categories, mobile deployment via TensorFlow Lite, barcode expiry scanning, and multi-stage ripeness estimation.",
        )


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

ROUTES = {
    "Home": page_home,
    "AI Freshness Scanner": page_scanner,
    "Food Inventory": page_inventory,
    "Expiry Tracker": page_expiry_tracker,
    "Storage Guide": page_storage_guide,
    "Smart Recipes": page_recipes,
    "Waste Analytics": page_analytics,
    "About Project": page_about,
}

ROUTES.get(st.session_state["active_page"], page_home)()
