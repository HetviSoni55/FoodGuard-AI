"""Analytics DataFrame builders and Plotly charts powered by real SQLite data."""

from __future__ import annotations

from datetime import date
from typing import Any, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from utils.config import DEFAULT_EXPIRY_WARNING_DAYS, PALETTE
from utils.database import classify_expiry_status, compute_days_remaining

_PLOTLY_FONT = dict(family="Inter, Segoe UI, sans-serif", color=PALETTE["text_dark"])


def _apply_theme(fig: go.Figure, title: str = "", height: int = 330) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=PALETTE["emerald_dark"]), x=0.02),
        font=_PLOTLY_FONT,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.85)",
        height=height,
        margin=dict(l=20, r=20, t=48, b=24),
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
    )
    fig.update_xaxes(showgrid=False, linecolor="#DCEBE3")
    fig.update_yaxes(gridcolor="#EAF3EE", zerolinecolor="#DCEBE3")
    return fig


def build_inventory_dataframe(
    items: list[dict[str, Any]],
    warning_days: int = DEFAULT_EXPIRY_WARNING_DAYS,
    today: Optional[date] = None,
) -> pd.DataFrame:
    """Convert raw SQLite inventory rows into an enriched Pandas DataFrame."""
    if not items:
        return pd.DataFrame(
            columns=[
                "id",
                "name",
                "category",
                "quantity",
                "unit",
                "purchase_date",
                "expiry_date",
                "status",
                "freshness_note",
                "days_remaining",
                "expiry_code",
                "expiry_label",
                "expiry_color",
            ]
        )

    ref = today or date.today()
    rows = []
    for item in items:
        days_left = compute_days_remaining(item["expiry_date"], today=ref)
        code, label, color = classify_expiry_status(days_left, warning_days=warning_days)
        rows.append(
            {
                **item,
                "days_remaining": days_left,
                "expiry_code": code,
                "expiry_label": label,
                "expiry_color": color,
            }
        )
    return pd.DataFrame(rows)


def compute_dashboard_kpis(
    items: list[dict[str, Any]],
    warning_days: int = DEFAULT_EXPIRY_WARNING_DAYS,
    today: Optional[date] = None,
) -> dict[str, int]:
    """Calculate real headline KPIs for the analytics dashboard and Home page."""
    df = build_inventory_dataframe(items, warning_days=warning_days, today=today)
    if df.empty:
        return {
            "total_items": 0,
            "active_items": 0,
            "safe_items": 0,
            "expiring_soon": 0,
            "expired_active": 0,
            "consumed": 0,
            "discarded": 0,
        }

    active = df[df["status"] == "active"]
    return {
        "total_items": int(len(df)),
        "active_items": int(len(active)),
        "safe_items": int((active["expiry_code"] == "safe").sum()),
        "expiring_soon": int((active["expiry_code"] == "expiring_soon").sum()),
        "expired_active": int((active["expiry_code"] == "expired").sum()),
        "consumed": int((df["status"] == "consumed").sum()),
        "discarded": int((df["status"] == "discarded").sum()),
    }


def chart_category_distribution(df: pd.DataFrame) -> go.Figure:
    """Bar chart showing inventory item counts by food category."""
    counts = (
        df.groupby("category", as_index=False)["id"]
        .count()
        .rename(columns={"id": "count"})
        .sort_values("count", ascending=True)
    )
    fig = px.bar(
        counts,
        x="count",
        y="category",
        orientation="h",
        color_discrete_sequence=[PALETTE["emerald"]],
        text="count",
    )
    fig.update_traces(textposition="outside", marker_line_width=0)
    return _apply_theme(fig, "Food Category Distribution")


def chart_status_breakdown(df: pd.DataFrame) -> go.Figure:
    """Donut chart showing active, consumed, and discarded items."""
    counts = (
        df.groupby("status", as_index=False)["id"]
        .count()
        .rename(columns={"id": "count"})
    )
    label_map = {"active": "Active", "consumed": "Consumed", "discarded": "Discarded"}
    color_map = {
        "Active": PALETTE["emerald_light"],
        "Consumed": PALETTE["emerald_dark"],
        "Discarded": PALETTE["red"],
    }
    counts["Status"] = counts["status"].map(lambda s: label_map.get(s, s.title()))

    fig = px.pie(
        counts,
        names="Status",
        values="count",
        hole=0.55,
        color="Status",
        color_discrete_map=color_map,
    )
    fig.update_traces(textinfo="label+percent", pull=[0.02] * len(counts))
    return _apply_theme(fig, "Inventory Outcome Breakdown")


def chart_waste_trends(df: pd.DataFrame) -> Optional[go.Figure]:
    """Line/bar trend chart of consumed vs discarded items over time."""
    closed = df[df["status"].isin(["consumed", "discarded"])].copy()
    if closed.empty:
        return None
    ts_col = closed["status_changed_at"].fillna(closed["updated_at"])
    closed["date"] = pd.to_datetime(ts_col, errors="coerce").dt.date
    closed = closed.dropna(subset=["date"])
    if closed.empty:
        return None

    grouped = (
        closed.groupby(["date", "status"], as_index=False)["id"]
        .count()
        .rename(columns={"id": "count"})
    )
    grouped["Outcome"] = grouped["status"].str.title()
    fig = px.bar(
        grouped,
        x="date",
        y="count",
        color="Outcome",
        barmode="group",
        color_discrete_map={"Consumed": PALETTE["emerald"], "Discarded": PALETTE["red"]},
    )
    fig.update_xaxes(title="Date")
    fig.update_yaxes(title="Items", dtick=1)
    return _apply_theme(fig, "Consumed vs. Discarded Trend")


def chart_scan_probabilities(top_predictions: list[dict[str, Any]]) -> go.Figure:
    """Horizontal bar chart of top-3 real softmax probabilities from the CNN."""
    labels = [
        f"{p['food_category']} ({p['freshness_label'].replace('-looking', '')})"
        for p in top_predictions
    ][::-1]
    scores = [round(float(p["probability"]) * 100.0, 2) for p in top_predictions][::-1]
    colors = [
        PALETTE["red"] if "Spoiled" in lbl else PALETTE["emerald"]
        for lbl in labels
    ]
    fig = go.Figure(
        go.Bar(
            x=scores,
            y=labels,
            orientation="h",
            marker=dict(color=colors),
            text=[f"{s:.1f}%" for s in scores],
            textposition="auto",
        )
    )
    fig.update_xaxes(range=[0, 105], title="Model Softmax Probability (%)")
    return _apply_theme(fig, "Top Predicted Class Probabilities", height=240)


def chart_scan_history_summary(scans: list[dict[str, Any]]) -> go.Figure:
    """Breakdown of AI scan outcomes from SQLite scan_history."""
    df = pd.DataFrame(scans)

    def _bucket(row: pd.Series) -> str:
        if row.get("is_uncertain", 0):
            return "Uncertain"
        status = str(row.get("freshness_status", ""))
        if "Fresh" in status:
            return "Fresh-looking"
        if "Spoiled" in status:
            return "Spoiled-looking"
        return "Other"

    df["Outcome"] = df.apply(_bucket, axis=1)
    counts = df.groupby("Outcome", as_index=False)["id"].count().rename(columns={"id": "count"})
    color_map = {
        "Fresh-looking": PALETTE["emerald"],
        "Spoiled-looking": PALETTE["red"],
        "Uncertain": PALETTE["orange"],
        "Other": PALETTE["slate"],
    }
    fig = px.pie(
        counts,
        names="Outcome",
        values="count",
        hole=0.5,
        color="Outcome",
        color_discrete_map=color_map,
    )
    fig.update_traces(textinfo="label+value")
    return _apply_theme(fig, "AI Scan History Outcomes")
