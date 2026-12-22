"""Reusable HTML/CSS UI components for a consistent FoodGuard AI design."""

from __future__ import annotations

import base64
from pathlib import Path

import streamlit as st

from utils.config import APP_NAME, APP_TAGLINE, CSS_PATH, HERO_VISUAL_PATH, LOGO_PATH


def _svg_to_data_uri(path: Path) -> str:
    if not path.exists():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def load_custom_css() -> None:
    """Inject the custom emerald/sage/cream stylesheet into Streamlit."""
    if CSS_PATH.exists():
        css = CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_sidebar_brand() -> None:
    """Render the FoodGuard AI shield-leaf logo and brand title in the sidebar."""
    logo_uri = _svg_to_data_uri(LOGO_PATH)
    img_html = f'<img src="{logo_uri}" class="fg-brand-logo" alt="FoodGuard AI">' if logo_uri else "🛡️"
    st.markdown(
        f"""
        <div class="fg-brand-box">
            {img_html}
            <div>
                <div class="fg-brand-title">{APP_NAME}</div>
                <div class="fg-brand-sub">{APP_TAGLINE}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def get_hero_visual_html() -> str:
    """Return an <img> tag embedding assets/hero_visual.svg cleanly."""
    uri = _svg_to_data_uri(HERO_VISUAL_PATH)
    if not uri:
        return ""
    return (
        f'<div style="text-align:center;">'
        f'<img src="{uri}" alt="AI food freshness scanner illustration" '
        f'style="width:100%;max-width:460px;height:auto;border-radius:20px;">'
        f"</div>"
    )


def render_page_header(icon: str, title: str, subtitle: str) -> None:
    """Render a consistent header card at the top of each inner page."""
    st.markdown(
        f"""
        <div class="fg-page-header">
            <h1>{icon} {title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str | int, subtext: str = "", tone: str = "green") -> None:
    """Render a styled KPI metric card (tone: green, orange, red, slate)."""
    tone_cls = f"fg-kpi-{tone}" if tone in {"green", "orange", "red", "slate"} else "fg-kpi-green"
    st.markdown(
        f"""
        <div class="fg-kpi {tone_cls}">
            <div class="fg-kpi-label">{label}</div>
            <div class="fg-kpi-value">{value}</div>
            <div class="fg-kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_feature_card(icon: str, title: str, description: str) -> None:
    """Render a rounded feature/benefit card."""
    st.markdown(
        f"""
        <div class="fg-card">
            <div class="fg-card-icon">{icon}</div>
            <h3>{title}</h3>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(icon: str, title: str, message: str) -> None:
    """Render a helpful empty-state placeholder card."""
    st.markdown(
        f"""
        <div class="fg-empty">
            <div class="fg-empty-icon">{icon}</div>
            <h4>{title}</h4>
            <p>{message}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def badge_html(text: str, tone: str = "green") -> str:
    """Return an inline status pill badge HTML snippet."""
    tone_cls = tone if tone in {"green", "orange", "red", "slate"} else "slate"
    return f'<span class="fg-badge fg-badge-{tone_cls}">{text}</span>'
