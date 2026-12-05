# ChillGuard - Cold-chain and food-loss decision system dashboard
"""
Streamlit dashboard for ChillGuard.
Run with: streamlit run app.py
"""

from __future__ import annotations

import html
import time
from datetime import datetime
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
from streamlit import config as st_config

from data_sources import (
    CITIES,
    blended_outside_temp,
    fetch_all_product_prices,
    fetch_weather_for_lots,
    get_api_key_status,
    get_first_raw_price_record,
)
from engine import (
    current_lot_consumption,
    evaluate_lot_options,
    format_inr,
    load_products,
    rate_multiplier,
    run_policy_evaluation,
    shelf_life_trace,
)
from simulator import (
    apply_reroute,
    create_custom_lot,
    create_sample_lots,
    get_lot_temperature_series,
    step_fleet,
    trigger_cooler_fault,
    trigger_door_open,
)

# ---------------------------------------------------------------------------
# Page setup & dynamic Light / Dark theme system
# ---------------------------------------------------------------------------
st.set_page_config(
    layout="wide",
    page_title="ChillGuard",
    initial_sidebar_state="expanded",
)

if "theme_mode" not in st.session_state:
    st.session_state.theme_mode = "light"

IS_DARK = st.session_state.theme_mode == "dark"

THEMES: dict[str, dict[str, str]] = {
    "light": {
        "color_scheme": "light",
        "primary": "#1F5C66",
        "primary_dark": "#153F46",
        "primary_hover": "#153F46",
        "heading": "#153F46",
        "bg": "#F5F7F7",
        "surface": "#FFFFFF",
        "surface_alt": "#F1F4F5",
        "row_hover": "#F8FAFA",
        "row_highlight": "#EDF5F6",
        "row_divider": "#EDF1F2",
        "text": "#1B2326",
        "muted": "#5A686E",
        "border": "#DDE4E5",
        "input_border": "#C9D3D6",
        "accent": "#3B6E8C",
        "area_fill": "#DCE7EE",
        "safe_fg": "#1E6F50",
        "safe_bg": "#EDF7F2",
        "safe_bd": "#B7DEC9",
        "warn_fg": "#9A6300",
        "warn_bg": "#FEF7E6",
        "warn_bd": "#F2D59B",
        "risk_fg": "#B42318",
        "risk_bg": "#FEF2F2",
        "risk_bd": "#F5C2BE",
        "neutral_fg": "#4B585E",
        "neutral_bg": "#EFF3F4",
        "neutral_bd": "#CFD8DA",
        "teal_fg": "#153F46",
        "teal_bg": "#E9F1F2",
        "teal_bd": "#BDD3D6",
        "notice_fg": "#153F46",
        "notice_bg": "#EDF4F6",
        "notice_bd": "#BDD3D6",
        "code_bg": "#EEF2F3",
        "code_fg": "#153F46",
        "btn_sec_hover": "#EFF3F4",
        "btn_dis_bg": "#F2F5F6",
        "btn_dis_fg": "#8A979D",
        "btn_dis_bd": "#E2E8EA",
        "menu_hover": "#EEF3F4",
        "slider_track": "#DCE3E5",
        "bar_bg": "#E7ECEE",
        "map_bg": "#EDF1F2",
        "chart_primary": "#1F5C66",
        "chart_warn": "#B47300",
        "chart_safe": "#1E6F50",
        "chart_risk": "#B42318",
        "chart_grid": "#EBF0F1",
        "chart_domain": "#CFD8DA",
        "chart_diag": "#9AA5AA",
    },
    "dark": {
        "color_scheme": "dark",
        "primary": "#2B7E8C",
        "primary_dark": "#7ED3DE",
        "primary_hover": "#226672",
        "heading": "#7ED3DE",
        "bg": "#0E1417",
        "surface": "#162025",
        "surface_alt": "#1C2A30",
        "row_hover": "#1E2E35",
        "row_highlight": "#18343C",
        "row_divider": "#223138",
        "text": "#E6EEF0",
        "muted": "#9BAEB5",
        "border": "#26363D",
        "input_border": "#32464F",
        "accent": "#69A9CE",
        "area_fill": "#223C4B",
        "safe_fg": "#5FD1A2",
        "safe_bg": "#122D24",
        "safe_bd": "#215442",
        "warn_fg": "#F2C15A",
        "warn_bg": "#2E2411",
        "warn_bd": "#5C461B",
        "risk_fg": "#F67B72",
        "risk_bg": "#331817",
        "risk_bd": "#692B28",
        "neutral_fg": "#B4C3C9",
        "neutral_bg": "#1E2A30",
        "neutral_bd": "#31434C",
        "teal_fg": "#82D7E2",
        "teal_bg": "#152E34",
        "teal_bd": "#285761",
        "notice_fg": "#CBE8EC",
        "notice_bg": "#142A30",
        "notice_bd": "#26525C",
        "code_bg": "#1D2B31",
        "code_fg": "#82D7E2",
        "btn_sec_hover": "#1E2E35",
        "btn_dis_bg": "#1A2429",
        "btn_dis_fg": "#5D7078",
        "btn_dis_bd": "#26353C",
        "menu_hover": "#22333B",
        "slider_track": "#2A3B43",
        "bar_bg": "#1F2D33",
        "map_bg": "#121B1F",
        "chart_primary": "#4EB8C7",
        "chart_warn": "#F2C15A",
        "chart_safe": "#5FD1A2",
        "chart_risk": "#F67B72",
        "chart_grid": "#24343B",
        "chart_domain": "#3B505A",
        "chart_diag": "#6C828C",
    },
}

THEME = THEMES["dark" if IS_DARK else "light"]

# Sync Streamlit theme config with active light/dark selection
try:
    st_config.set_option("theme.base", "dark" if IS_DARK else "light")
    st_config.set_option("theme.primaryColor", THEME["primary"])
    st_config.set_option("theme.backgroundColor", THEME["bg"])
    st_config.set_option("theme.secondaryBackgroundColor", THEME["surface"])
    st_config.set_option("theme.textColor", THEME["text"])
except Exception:
    pass


def _build_custom_css(t: dict[str, str]) -> str:
    """Build theme-aware CSS for light and dark modes."""
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {{
    color-scheme: {t['color_scheme']} !important;
    --primary-color: {t['primary']};
    --background-color: {t['bg']};
    --secondary-background-color: {t['surface']};
    --text-color: {t['text']};
    --cg-primary: {t['primary']};
    --cg-primary-dark: {t['primary_dark']};
    --cg-primary-hover: {t['primary_hover']};
    --cg-heading: {t['heading']};
    --cg-bg: {t['bg']};
    --cg-surface: {t['surface']};
    --cg-surface-alt: {t['surface_alt']};
    --cg-row-hover: {t['row_hover']};
    --cg-row-highlight: {t['row_highlight']};
    --cg-row-divider: {t['row_divider']};
    --cg-text: {t['text']};
    --cg-muted: {t['muted']};
    --cg-border: {t['border']};
    --cg-input-border: {t['input_border']};
    --cg-accent: {t['accent']};
    --cg-safe-fg: {t['safe_fg']};
    --cg-safe-bg: {t['safe_bg']};
    --cg-safe-bd: {t['safe_bd']};
    --cg-warn-fg: {t['warn_fg']};
    --cg-warn-bg: {t['warn_bg']};
    --cg-warn-bd: {t['warn_bd']};
    --cg-risk-fg: {t['risk_fg']};
    --cg-risk-bg: {t['risk_bg']};
    --cg-risk-bd: {t['risk_bd']};
    --cg-neutral-fg: {t['neutral_fg']};
    --cg-neutral-bg: {t['neutral_bg']};
    --cg-neutral-bd: {t['neutral_bd']};
    --cg-teal-fg: {t['teal_fg']};
    --cg-teal-bg: {t['teal_bg']};
    --cg-teal-bd: {t['teal_bd']};
    --cg-notice-fg: {t['notice_fg']};
    --cg-notice-bg: {t['notice_bg']};
    --cg-notice-bd: {t['notice_bd']};
}}

html, body, [class*="css"] {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    color: var(--cg-text);
}}

.stApp, [data-testid="stAppViewContainer"] {{
    background-color: var(--cg-bg) !important;
    color: var(--cg-text) !important;
}}

header[data-testid="stHeader"] {{
    background-color: var(--cg-bg) !important;
    border-bottom: 1px solid var(--cg-border);
}}

header[data-testid="stHeader"] button,
header[data-testid="stHeader"] svg,
header[data-testid="stHeader"] span {{
    color: var(--cg-neutral-fg) !important;
    fill: currentColor;
}}

section[data-testid="stSidebar"] {{
    background-color: var(--cg-surface) !important;
    border-right: 1px solid var(--cg-border);
    color: var(--cg-text) !important;
}}

section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] div {{
    color: var(--cg-text);
}}

section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{
    color: var(--cg-muted) !important;
}}

hr {{
    border-color: var(--cg-border) !important;
}}

.block-container {{
    padding-top: 1.25rem;
    padding-bottom: 2.5rem;
    max-width: 1440px;
}}

@media (max-width: 768px) {{
    .block-container {{
        padding-top: 3.5rem !important;
    }}
}}

/* Readable text across native Streamlit markdown, headings, labels */
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] strong,
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label {{
    color: var(--cg-text) !important;
}}

[data-testid="stCaptionContainer"] p {{
    color: var(--cg-muted) !important;
}}

code {{
    background-color: {t['code_bg']} !important;
    color: {t['code_fg']} !important;
    border: 1px solid var(--cg-border);
    padding: 0.1rem 0.35rem;
    border-radius: 3px;
    font-size: 0.84em;
}}

/* Native Tabs - teal indicator, high-contrast labels */
[data-testid="stTabs"] [role="tablist"] {{
    border-bottom: 1px solid var(--cg-border);
    gap: 1.25rem;
}}
[data-testid="stTabs"] button[role="tab"] {{
    color: var(--cg-muted) !important;
    background: transparent !important;
    font-weight: 500;
    padding-left: 0.25rem;
    padding-right: 0.25rem;
}}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {{
    color: var(--cg-heading) !important;
    font-weight: 600;
}}
[data-testid="stTabs"] button[role="tab"]:focus {{
    outline: none !important;
    box-shadow: none !important;
}}
[data-testid="stTabs"] button[role="tab"]:focus-visible {{
    outline: 2px solid var(--cg-primary) !important;
    outline-offset: 2px;
}}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{
    background-color: {t['chart_primary']} !important;
}}
[data-testid="stTabs"] [data-baseweb="tab-border"] {{
    background-color: var(--cg-border) !important;
}}

/* Native Inputs, Selectboxes, NumberInputs */
[data-baseweb="select"] > div,
[data-baseweb="select"] div,
[data-baseweb="input"] > div,
[data-baseweb="base-input"],
[data-testid="stNumberInput"] > div > div {{
    background-color: var(--cg-surface) !important;
    color: var(--cg-text) !important;
    border-color: var(--cg-input-border) !important;
    border-radius: 5px !important;
}}
[data-baseweb="select"] span,
[data-baseweb="select"] svg,
[data-baseweb="input"] input,
[data-testid="stNumberInput"] input,
[data-testid="stNumberInput"] button {{
    color: var(--cg-text) !important;
    background-color: transparent !important;
}}
/* Dropdown menu popover */
[data-baseweb="popover"] ul,
[data-baseweb="menu"] {{
    background-color: var(--cg-surface) !important;
    color: var(--cg-text) !important;
    border: 1px solid var(--cg-border) !important;
}}
[data-baseweb="menu"] li {{
    color: var(--cg-text) !important;
    background-color: var(--cg-surface) !important;
}}
[data-baseweb="menu"] li:hover {{
    background-color: {t['menu_hover']} !important;
}}

/* Native Sliders - teal accent */
[data-testid="stSlider"] div[role="slider"],
div[data-baseweb="slider"] div[role="slider"] {{
    background-color: {t['chart_primary']} !important;
    border-color: {t['chart_primary']} !important;
}}
[data-testid="stSlider"] [data-testid="stThumbValue"],
[data-testid="stSlider"] [data-testid="stTickBarMin"],
[data-testid="stSlider"] [data-testid="stTickBarMax"] {{
    color: var(--cg-heading) !important;
    background-color: transparent !important;
}}
div[data-baseweb="slider"] > div > div {{
    background-color: {t['slider_track']} !important;
}}
div[data-baseweb="slider"] > div > div > div {{
    background-color: {t['chart_primary']} !important;
    background: {t['chart_primary']} !important;
}}

/* Native Expanders */
[data-testid="stExpander"] {{
    background-color: var(--cg-surface) !important;
    border: 1px solid var(--cg-border) !important;
    border-radius: 6px !important;
}}
[data-testid="stExpander"] details summary {{
    background-color: var(--cg-surface) !important;
    color: var(--cg-heading) !important;
    border-radius: 6px !important;
}}
[data-testid="stExpander"] details summary p,
[data-testid="stExpander"] details summary svg {{
    color: var(--cg-heading) !important;
    fill: currentColor;
}}

/* Native Containers with border=True */
[data-testid="stVerticalBlockBorderWrapper"] {{
    background-color: var(--cg-surface) !important;
    border-color: var(--cg-border) !important;
    border-radius: 6px !important;
}}

/* JSON viewer in expander */
[data-testid="stJson"] {{
    background-color: var(--cg-surface-alt) !important;
    border-radius: 5px;
    padding: 0.4rem;
}}

/* Alerts (st.info, st.error, st.success) */
[data-testid="stAlert"] {{
    border-radius: 6px !important;
}}
div[data-baseweb="notification"] {{
    background-color: var(--cg-notice-bg) !important;
    color: var(--cg-notice-fg) !important;
    border: 1px solid var(--cg-notice-bd) !important;
}}

/* Buttons - consistent heights, clear primary/secondary/disabled states */
.stButton > button,
[data-testid="stFormSubmitButton"] > button {{
    border-radius: 5px !important;
    font-weight: 500 !important;
    font-size: 0.86rem !important;
    min-height: 2.25rem !important;
    transition: background-color 0.12s ease, border-color 0.12s ease;
}}
.stButton > button[kind="secondary"],
[data-testid="stBaseButton-secondary"] {{
    background-color: var(--cg-surface) !important;
    color: var(--cg-text) !important;
    border: 1px solid var(--cg-input-border) !important;
}}
.stButton > button[kind="secondary"]:hover,
[data-testid="stBaseButton-secondary"]:hover {{
    background-color: {t['btn_sec_hover']} !important;
    border-color: var(--cg-primary) !important;
    color: var(--cg-heading) !important;
}}
.stButton > button[kind="primary"],
[data-testid="stBaseButton-primary"],
[data-testid="stFormSubmitButton"] > button {{
    background-color: var(--cg-primary) !important;
    border: 1px solid var(--cg-primary) !important;
    color: #FFFFFF !important;
}}
.stButton > button[kind="primary"] p,
[data-testid="stFormSubmitButton"] > button p {{
    color: #FFFFFF !important;
}}
.stButton > button[kind="primary"]:hover,
[data-testid="stBaseButton-primary"]:hover,
[data-testid="stFormSubmitButton"] > button:hover {{
    background-color: var(--cg-primary-hover) !important;
    border-color: var(--cg-primary-hover) !important;
}}
.stButton > button:disabled,
[data-testid="stBaseButton-secondary"]:disabled {{
    background-color: {t['btn_dis_bg']} !important;
    color: {t['btn_dis_fg']} !important;
    border: 1px solid {t['btn_dis_bd']} !important;
    opacity: 1 !important;
}}
.stButton > button:disabled p {{
    color: {t['btn_dis_fg']} !important;
}}
.stButton > button:focus-visible {{
    outline: 2px solid var(--cg-primary) !important;
    outline-offset: 2px;
}}

/* Tabular figures everywhere numbers appear */
.tabular, table, td, th {{
    font-variant-numeric: tabular-nums;
}}

/* Header masthead */
.cg-masthead {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 1rem;
    padding-bottom: 0.85rem;
    margin-bottom: 0.75rem;
    border-bottom: 1px solid var(--cg-border);
}}
.cg-brand-title {{
    margin: 0 !important;
    font-size: 1.65rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em;
    color: var(--cg-heading) !important;
    line-height: 1.2 !important;
}}
.cg-brand-tagline {{
    margin: 0.2rem 0 0 0 !important;
    font-size: 0.92rem !important;
    color: var(--cg-muted) !important;
    font-weight: 400;
}}
.cg-status-strip {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    align-items: center;
}}

/* Semantic badges */
.cg-badge {{
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    padding: 0.18rem 0.5rem;
    font-size: 0.73rem;
    font-weight: 600;
    border-radius: 4px;
    border: 1px solid var(--cg-border);
    line-height: 1.3;
    white-space: nowrap;
}}
.cg-badge-safe {{ color: var(--cg-safe-fg); background: var(--cg-safe-bg); border-color: var(--cg-safe-bd); }}
.cg-badge-warn {{ color: var(--cg-warn-fg); background: var(--cg-warn-bg); border-color: var(--cg-warn-bd); }}
.cg-badge-risk {{ color: var(--cg-risk-fg); background: var(--cg-risk-bg); border-color: var(--cg-risk-bd); }}
.cg-badge-neutral {{ color: var(--cg-neutral-fg); background: var(--cg-neutral-bg); border-color: var(--cg-neutral-bd); }}
.cg-badge-teal {{ color: var(--cg-teal-fg); background: var(--cg-teal-bg); border-color: var(--cg-teal-bd); }}

/* Restrained equal-height KPI cards */
.cg-kpi-card {{
    background: var(--cg-surface);
    border: 1px solid var(--cg-border);
    border-radius: 6px;
    padding: 0.85rem 1.0rem;
    min-height: 108px;
    height: 100%;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}}
.cg-kpi-label {{
    font-size: 0.73rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--cg-muted);
    margin-bottom: 0.25rem;
}}
.cg-kpi-value {{
    font-size: 1.38rem;
    font-weight: 700;
    color: var(--cg-text);
    font-variant-numeric: tabular-nums;
    line-height: 1.2;
}}
.cg-kpi-sub {{
    font-size: 0.77rem;
    color: var(--cg-muted);
    margin-top: 0.28rem;
    line-height: 1.35;
}}

/* Section headers */
.cg-section-title {{
    font-size: 1.0rem;
    font-weight: 600;
    color: var(--cg-heading);
    margin: 0.5rem 0 0.25rem 0;
}}
.cg-section-sub {{
    font-size: 0.82rem;
    color: var(--cg-muted);
    margin: 0 0 0.6rem 0;
}}

/* Clean custom HTML tables */
.cg-table-wrap {{
    width: 100%;
    overflow-x: auto;
    background: var(--cg-surface);
    border: 1px solid var(--cg-border);
    border-radius: 6px;
}}
.cg-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.82rem;
    color: var(--cg-text);
}}
.cg-table thead th {{
    background: var(--cg-surface-alt);
    color: var(--cg-heading);
    font-weight: 600;
    text-align: left;
    padding: 0.55rem 0.65rem;
    border-bottom: 1px solid var(--cg-border);
    white-space: nowrap;
}}
.cg-table tbody td {{
    padding: 0.46rem 0.55rem;
    border-bottom: 1px solid var(--cg-row-divider);
    color: var(--cg-text);
    vertical-align: top;
}}
.cg-table tbody td:first-child {{
    white-space: nowrap;
}}
.cg-table tbody tr:last-child td {{
    border-bottom: none;
}}
.cg-table tbody tr:hover {{
    background: var(--cg-row-hover);
}}
.cg-table tbody tr.cg-row-highlight {{
    background: var(--cg-row-highlight);
    font-weight: 500;
}}

/* Human review flag */
.cg-review-flag {{
    display: inline-block;
    background: #B42318;
    color: #FFFFFF;
    font-size: 0.71rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    padding: 0.16rem 0.5rem;
    border-radius: 4px;
}}

/* Shelf-life bar */
.cg-bar-wrap {{
    width: 100%;
    height: 12px;
    background: {t['bar_bg']};
    border-radius: 4px;
    overflow: hidden;
    border: 1px solid var(--cg-border);
}}
.cg-bar-fill {{
    height: 100%;
    border-radius: 3px;
}}

/* Pydeck offline fallback canvas background */
div[data-testid="stDeckGlJsonChart"] {{
    border: 1px solid var(--cg-border);
    border-radius: 6px;
    background-color: {t['map_bg']};
    overflow: hidden;
}}

/* Legend strip */
.cg-legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.9rem;
    font-size: 0.78rem;
    color: var(--cg-muted);
    margin-top: 0.45rem;
    align-items: center;
}}
.cg-dot {{
    display: inline-block;
    width: 9px;
    height: 9px;
    border-radius: 50%;
    margin-right: 0.35rem;
}}

/* Notice banner for simulated evaluation */
.cg-notice-box {{
    background: var(--cg-notice-bg);
    border: 1px solid var(--cg-notice-bd);
    color: var(--cg-notice-fg);
    border-radius: 6px;
    padding: 0.75rem 1.0rem;
    font-size: 0.86rem;
    line-height: 1.45;
    margin-bottom: 0.85rem;
}}
.cg-error-box {{
    background: var(--cg-risk-bg);
    border: 1px solid var(--cg-risk-bd);
    color: var(--cg-risk-fg);
    border-radius: 6px;
    padding: 0.75rem 1.0rem;
    font-size: 0.86rem;
    font-weight: 600;
    margin-bottom: 0.85rem;
}}
</style>
"""


st.markdown(_build_custom_css(THEME), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# SVG inline icon helper & HTML formatting helpers
# ---------------------------------------------------------------------------
def svg_icon(name: str, color: str | None = None) -> str:
    """Return a clean minimal SVG icon string without relying on emojis."""
    stroke_color = color or THEME["chart_primary"]
    paths = {
        "truck": '<path d="M10 17h4V5H2v12h3m15 0h2v-3.34a4 4 0 0 0-1.17-2.83L19 9h-5v8h1"/><circle cx="7.5" cy="17.5" r="2.5"/><circle cx="17.5" cy="17.5" r="2.5"/>',
        "alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
    }
    inner = paths.get(name, "")
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="15" height="15" viewBox="0 0 24 24" '
        f'fill="none" stroke="{stroke_color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" '
        f'style="vertical-align:-2px;margin-right:5px;">{inner}</svg>'
    )


def source_badge_html(label: str, text_prefix: str = "") -> str:
    """Render a small honest provenance badge: live, cached, default, estimated, or simulated."""
    norm = label.lower()
    cls = "cg-badge-neutral"
    if norm == "live":
        cls = "cg-badge-safe"
    elif norm == "cached":
        cls = "cg-badge-warn"
    elif norm in ("simulated", "paused"):
        cls = "cg-badge-teal"
    content = html.escape(f"{text_prefix}{label.upper()}" if text_prefix else label.upper())
    return f'<span class="cg-badge {cls}">{content}</span>'


def risk_badge_html(risk_label: str, risk_pct: float | None = None) -> str:
    """Render semantic badge for Low, Medium, or High spoilage risk."""
    norm = risk_label.lower()
    cls = "cg-badge-safe" if norm == "low" else ("cg-badge-warn" if norm == "medium" else "cg-badge-risk")
    label_txt = f"{risk_label} ({risk_pct:.1f}%)" if risk_pct is not None else risk_label
    return f'<span class="cg-badge {cls}">{html.escape(label_txt)}</span>'


def render_html_table(
    rows: list[dict[str, Any]],
    columns: list[str],
    highlight_col: str | None = None,
    highlight_val: str | None = None,
    max_height_px: int | None = None,
) -> None:
    """Render a crisp, light-themed HTML table with tabular numerals and no dark canvas clipping."""
    header_cells = "".join(f"<th>{html.escape(col)}</th>" for col in columns)
    body_rows = []
    for row in rows:
        is_hl = bool(highlight_col and highlight_val and str(row.get(highlight_col, "")) == highlight_val)
        tr_cls = ' class="cg-row-highlight"' if is_hl else ""
        cells = "".join(f"<td>{html.escape(str(row.get(col, '')))}</td>" for col in columns)
        body_rows.append(f"<tr{tr_cls}>{cells}</tr>")
    wrap_style = f' style="max-height:{max_height_px}px;overflow-y:auto;"' if max_height_px else ""
    table_html = (
        f'<div class="cg-table-wrap"{wrap_style}>'
        f'<table class="cg-table"><thead><tr>{header_cells}</tr></thead>'
        f'<tbody>{"".join(body_rows)}</tbody></table></div>'
    )
    st.markdown(table_html, unsafe_allow_html=True)


def _style_altair(chart: alt.Chart) -> alt.Chart:
    """Configure theme-aware surfaces, axes, and legends for Altair charts."""
    return (
        chart.configure(
            background=THEME["surface"],
            padding={"top": 12, "right": 18, "bottom": 12, "left": 10},
        )
        .configure_view(stroke=THEME["border"], strokeWidth=1, fill=THEME["surface"])
        .configure_axis(
            labelColor=THEME["muted"],
            titleColor=THEME["text"],
            gridColor=THEME["chart_grid"],
            domainColor=THEME["chart_domain"],
            tickColor=THEME["chart_domain"],
            labelFont="Inter, sans-serif",
            titleFont="Inter, sans-serif",
            labelFontSize=11,
            titleFontSize=12,
        )
        .configure_legend(
            labelColor=THEME["text"],
            titleColor=THEME["text"],
            orient="bottom",
            direction="horizontal",
            columns=2,
            labelLimit=200,
            padding=6,
        )
    )


# ---------------------------------------------------------------------------
# Session state initialization & data helpers
# ---------------------------------------------------------------------------
def _init_session_state(force_reset: bool = False) -> None:
    """Initialize simulation fleet, caches, logs, and UI control state."""
    if force_reset or "lots" not in st.session_state:
        base_lots = create_sample_lots(seed=42)
        if force_reset or "weather_by_city" not in st.session_state:
            st.session_state.weather_by_city = fetch_weather_for_lots(base_lots)
            base_lots = create_sample_lots(weather_by_city=st.session_state.weather_by_city, seed=42)
        st.session_state.lots = base_lots
        st.session_state.selected_lot_id = base_lots[0]["lot_id"]
        st.session_state.is_playing = False
        st.session_state.tick_minutes = 10
        st.session_state.tick_count = 0
        st.session_state.last_tick_wall = time.time()
        st.session_state.rng = np.random.default_rng(101)
        st.session_state.action_log = []
        st.session_state.event_notice = ""

    if "prices_by_product" not in st.session_state:
        st.session_state.prices_by_product = fetch_all_product_prices(default_state="Karnataka")

    if "eval_result" not in st.session_state:
        st.session_state.eval_result = None


def _get_lot_price(lot: dict[str, Any]) -> dict[str, Any]:
    """Retrieve live/cached/default price dict for a lot's product."""
    prices = st.session_state.prices_by_product
    prod = lot["product"]
    if prod in prices:
        return prices[prod]
    return {
        "price_per_kg": float(lot["default_price_per_kg"]),
        "source": "default",
        "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "status_note": "products.csv fallback",
    }


def _evaluate_all_lots() -> list[tuple[dict[str, Any], dict[str, Any], float, str, str, float, str]]:
    """Evaluate risk, outside temperature, and price for every lot, sorted by spoilage risk descending."""
    weather_map = st.session_state.weather_by_city
    rows = []
    for lot in st.session_state.lots:
        outside_temp, w_src, w_ts = blended_outside_temp(
            lot["origin_city"], lot["dest_city"], lot["progress"], weather_map
        )
        price_info = _get_lot_price(lot)
        price_kg = float(price_info["price_per_kg"])
        decision = evaluate_lot_options(lot, price_per_kg=price_kg, outside_temp_c=outside_temp)
        rows.append((lot, decision, outside_temp, w_src, w_ts, price_kg, price_info["source"]))

    rows.sort(
        key=lambda item: (
            1 if item[0]["status"] in ("Delivered", "Sold Early") else 0,
            -float(item[1]["spoilage_risk"]),
            item[0]["lot_id"],
        )
    )
    return rows


def _execute_lot_action(lot: dict[str, Any], decision: dict[str, Any]) -> None:
    """Apply the recommended action to a lot and record it in the action history log."""
    option = decision.get("recommended_option")
    if not option:
        return
    action_name = option["action"]
    now_str = lot["sim_time"].strftime("%Y-%m-%d %H:%M:%S")
    prev_risk = decision["spoilage_risk"]

    if action_name.startswith("Reroute") and option.get("target_city"):
        apply_reroute(lot, option["target_city"], float(option["est_hours"]))
        st.session_state.weather_by_city.update(fetch_weather_for_lots([lot]))
        outcome_status = "Action Taken — Rerouted"
    elif action_name.startswith("Sell early"):
        discount = float(option.get("discount_rate", 0.15))
        lot["status"] = "Sold Early"
        lot["sold_discount"] = discount
        lot["sold_value_rs"] = round(decision["lot_value_rs"] * (1.0 - discount), 2)
        lot["last_action_taken"] = action_name
        outcome_status = "Resolved — Sold Early"
    else:
        lot["last_action_taken"] = action_name
        outcome_status = f"Logged — {action_name}"

    st.session_state.action_log.insert(
        0,
        {
            "Sim Time": now_str,
            "Lot ID": lot["lot_id"],
            "Product": lot["product"],
            "Trigger": f"Risk {prev_risk*100:.1f}% ({decision['risk_label']})",
            "Action Applied": action_name,
            "Status": outcome_status,
            "Action Cost": format_inr(option["action_cost_rs"]),
            "Notes": decision["reason"],
        },
    )


def _format_eta(lot: dict[str, Any]) -> str:
    """Return clear ETA string for a shipment."""
    if lot["status"] == "Delivered":
        return "Arrived"
    if lot["status"] == "Sold Early":
        return "Settled early"
    rem = max(0.0, float(lot["planned_duration_hours"]) - float(lot["elapsed_hours"]))
    hrs = int(rem)
    mins = int(round((rem - hrs) * 60))
    if mins == 60:
        hrs += 1
        mins = 0
    return f"{hrs}h {mins:02d}m"


_init_session_state()


# ---------------------------------------------------------------------------
# Sidebar controls: Playback, Event Injection, Data Sources, Roadmap
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div style="padding-bottom:0.55rem;border-bottom:1px solid var(--cg-border);margin-bottom:0.85rem;">'
        '<div style="font-size:1.25rem;font-weight:700;color:var(--cg-heading);letter-spacing:-0.01em;">ChillGuard</div>'
        '<div style="font-size:0.78rem;color:var(--cg-muted);">Cold-chain control &amp; diagnostics</div>'
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown('<div style="font-size:0.86rem;font-weight:600;color:var(--cg-heading);margin-bottom:0.35rem;">Simulation Playback</div>', unsafe_allow_html=True)
    play_badge = (
        '<span class="cg-badge cg-badge-safe">PLAYING (2s/tick)</span>'
        if st.session_state.is_playing
        else '<span class="cg-badge cg-badge-neutral">PAUSED</span>'
    )
    st.markdown(
        f"{play_badge} &nbsp;<span style='font-size:0.78rem;color:var(--cg-muted);' class='tabular'>Ticks: {st.session_state.tick_count}</span>",
        unsafe_allow_html=True,
    )

    c_play, c_pause, c_reset = st.columns(3)
    if c_play.button("Play", type="primary", use_container_width=True):
        st.session_state.is_playing = True
        st.session_state.last_tick_wall = time.time() - 2.0
        st.rerun()
    if c_pause.button("Pause", use_container_width=True):
        st.session_state.is_playing = False
        st.rerun()
    if c_reset.button("Reset", use_container_width=True):
        _init_session_state(force_reset=True)
        st.rerun()

    st.session_state.tick_minutes = st.select_slider(
        "Minutes per tick",
        options=[5, 10, 20, 30, 60],
        value=int(st.session_state.tick_minutes),
    )

    st.divider()
    st.markdown('<div style="font-size:0.86rem;font-weight:600;color:var(--cg-heading);margin-bottom:0.35rem;">Inject Vehicle Event</div>', unsafe_allow_html=True)
    lot_ids = [lot["lot_id"] for lot in st.session_state.lots]
    if st.session_state.selected_lot_id not in lot_ids:
        st.session_state.selected_lot_id = lot_ids[0]

    sb_lot_id = st.selectbox(
        "Target lot",
        options=lot_ids,
        index=lot_ids.index(st.session_state.selected_lot_id),
        format_func=lambda lid: next(
            f"{x['lot_id']} · {x['product']} ({x['vehicle_id']})"
            for x in st.session_state.lots
            if x["lot_id"] == lid
        ),
        key="sidebar_lot_select",
    )
    st.session_state.selected_lot_id = sb_lot_id
    sb_lot = next(x for x in st.session_state.lots if x["lot_id"] == sb_lot_id)

    if st.button("Trigger cooler fault", use_container_width=True):
        trigger_cooler_fault(sb_lot)
        st.session_state.event_notice = f"Cooler fault injected on {sb_lot['lot_id']} ({sb_lot['vehicle_id']})."
        st.session_state.action_log.insert(
            0,
            {
                "Sim Time": sb_lot["sim_time"].strftime("%Y-%m-%d %H:%M:%S"),
                "Lot ID": sb_lot["lot_id"],
                "Product": sb_lot["product"],
                "Trigger": "Manual event injection",
                "Action Applied": "Cooler fault triggered",
                "Status": "Detected — Fault Active",
                "Action Cost": "₹0",
                "Notes": "Internal temp will drift toward ambient outside temperature (tau = 2h).",
            },
        )
        st.rerun()

    if st.button("Open door for 20 min", use_container_width=True):
        trigger_door_open(sb_lot, duration_minutes=20.0)
        st.session_state.event_notice = f"Door-open (+5 C for 20 min) injected on {sb_lot['lot_id']}."
        st.session_state.action_log.insert(
            0,
            {
                "Sim Time": sb_lot["sim_time"].strftime("%Y-%m-%d %H:%M:%S"),
                "Lot ID": sb_lot["lot_id"],
                "Product": sb_lot["product"],
                "Trigger": "Manual event injection",
                "Action Applied": "Door opened (20 min)",
                "Status": "Detected — +5 C Spike",
                "Action Cost": "₹0",
                "Notes": "Temporary +5 C heat load added for 20 simulated minutes.",
            },
        )
        st.rerun()

    if st.session_state.event_notice:
        st.markdown(
            f'<div style="font-size:0.78rem;color:var(--cg-notice-fg);background:var(--cg-notice-bg);border:1px solid var(--cg-notice-bd);'
            f'border-radius:4px;padding:0.4rem 0.55rem;margin-top:0.35rem;">{html.escape(st.session_state.event_notice)}</div>',
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown('<div style="font-size:0.86rem;font-weight:600;color:var(--cg-heading);margin-bottom:0.35rem;">Data Sources</div>', unsafe_allow_html=True)
    key_status = get_api_key_status()
    st.markdown(
        f"<div style='font-size:0.8rem;color:var(--cg-text);line-height:1.6;'>"
        f"OpenWeather key loaded: <strong>{'yes' if key_status['OPENWEATHER_API_KEY'] else 'no'}</strong><br>"
        f"data.gov.in key loaded: <strong>{'yes' if key_status['DATA_GOV_API_KEY'] else 'no'}</strong>"
        f"</div>",
        unsafe_allow_html=True,
    )

    sample_w = next(iter(st.session_state.weather_by_city.values()), {})
    sample_p = next(iter(st.session_state.prices_by_product.values()), {})
    w_src_now = str(sample_w.get("source", "estimated"))
    p_src_now = str(sample_p.get("source", "default"))

    st.markdown(
        f"<div style='margin-top:0.45rem;font-size:0.78rem;color:var(--cg-muted);line-height:1.55;'>"
        f"Weather API: {source_badge_html(w_src_now)}<br>"
        f"<span class='tabular'>Fetched: {html.escape(str(sample_w.get('fetched_at', 'n/a')))}</span><br>"
        f"Note: {html.escape(str(sample_w.get('status_note', 'n/a')))}<br><br>"
        f"Agmarknet Prices: {source_badge_html(p_src_now)}<br>"
        f"<span class='tabular'>Fetched: {html.escape(str(sample_p.get('fetched_at', 'n/a')))}</span><br>"
        f"Note: {html.escape(str(sample_p.get('status_note', 'n/a')))}"
        f"</div>",
        unsafe_allow_html=True,
    )

    if st.button("Refresh API data", use_container_width=True):
        st.session_state.weather_by_city = fetch_weather_for_lots(st.session_state.lots, force_refresh=True)
        st.session_state.prices_by_product = fetch_all_product_prices(default_state="Karnataka", force_refresh=True)
        st.rerun()

    with st.expander("Debug: First raw price record"):
        raw_rec = get_first_raw_price_record()
        if raw_rec:
            st.json(raw_rec)
        else:
            st.caption("No raw Agmarknet price record cached yet (using default prices).")

    with st.expander("Roadmap"):
        st.markdown(
            "Future hardware integrations plug into the exact same two schemas:\n"
            "- **Temperature loggers**: `{timestamp, lot_id, temp_c, source}`\n"
            "- **GPS trackers**: `{timestamp, vehicle_id, lat, lon}`\n\n"
            "Planned upgrades include real BLE/cellular probe ingestion, live truck telematics webhooks, "
            "and local shelf-life calibration from destination quality inspections."
        )


# ---------------------------------------------------------------------------
# Masthead Header (ChillGuard + tagline + provenance strip + theme toggle)
# ---------------------------------------------------------------------------
sample_weather_top = next(iter(st.session_state.weather_by_city.values()), {})
sample_price_top = next(iter(st.session_state.prices_by_product.values()), {})
mh_left, mh_toggle = st.columns([5.4, 1.0], vertical_alignment="bottom")
with mh_left:
    st.markdown(
        f"""
        <div class="cg-masthead" style="border-bottom:none;margin-bottom:0;padding-bottom:0.35rem;">
            <div>
                <h1 class="cg-brand-title">ChillGuard</h1>
                <p class="cg-brand-tagline">Cold-chain and food-loss decision system</p>
            </div>
            <div class="cg-status-strip">
                {source_badge_html("simulated", "VEHICLE TELEMETRY: ")}
                {source_badge_html(str(sample_weather_top.get("source", "estimated")), "WEATHER: ")}
                {source_badge_html(str(sample_price_top.get("source", "default")), "MANDI PRICES: ")}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with mh_toggle:
    toggle_label = "Light mode" if IS_DARK else "Dark mode"
    if st.button(
        toggle_label,
        key="theme_toggle_btn",
        use_container_width=True,
        help="Switch between light mode and dark mode",
    ):
        st.session_state.theme_mode = "light" if IS_DARK else "dark"
        st.rerun()

st.markdown(
    '<div style="border-bottom:1px solid var(--cg-border);margin:0.35rem 0 0.75rem 0;"></div>',
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Shared Live Fleet renderer (inside st.fragment so map ticks without full reload)
# ---------------------------------------------------------------------------
def _build_fleet_deck(evaluated_rows: list[tuple]) -> pdk.Deck:
    """Build pydeck map with planned routes, rerouted legs, risk-colored markers, and crisp labels."""
    planned_paths = []
    rerouted_paths = []
    vehicle_points = []
    selected_points = []
    city_points = []

    seen_cities = set()
    all_lats = []
    all_lons = []

    for lot, decision, _, _, _, _, _ in evaluated_rows:
        orig_info = CITIES[lot["origin_city"]]
        dest_info = CITIES[lot["dest_city"]]
        curr_pos = lot["positions"][-1]
        v_lat = float(curr_pos["lat"])
        v_lon = float(curr_pos["lon"])

        all_lats.extend([orig_info["lat"], dest_info["lat"], v_lat])
        all_lons.extend([orig_info["lon"], dest_info["lon"], v_lon])

        for cname in (lot["origin_city"], lot["dest_city"]):
            if cname not in seen_cities:
                seen_cities.add(cname)
                city_points.append(
                    {
                        "name": cname,
                        "lon": float(CITIES[cname]["lon"]),
                        "lat": float(CITIES[cname]["lat"]),
                    }
                )

        if lot.get("rerouted"):
            orig_dest = CITIES.get(lot.get("original_dest_city", lot["dest_city"]), dest_info)
            planned_paths.append(
                {
                    "path": [
                        [float(orig_info["lon"]), float(orig_info["lat"])],
                        [float(orig_dest["lon"]), float(orig_dest["lat"])],
                    ],
                    "lot_id": lot["lot_id"],
                }
            )
            rerouted_paths.append(
                {
                    "path": [
                        [float(lot["route_origin_lon"]), float(lot["route_origin_lat"])],
                        [float(lot["route_dest_lon"]), float(lot["route_dest_lat"])],
                    ],
                    "lot_id": lot["lot_id"],
                }
            )
        else:
            planned_paths.append(
                {
                    "path": [
                        [float(lot["route_origin_lon"]), float(lot["route_origin_lat"])],
                        [float(lot["route_dest_lon"]), float(lot["route_dest_lat"])],
                    ],
                    "lot_id": lot["lot_id"],
                }
            )

        risk_val = float(decision["spoilage_risk"])
        if lot["status"] in ("Delivered", "Sold Early"):
            color = [82, 96, 102, 225]
        elif risk_val < 0.05:
            color = [30, 111, 80, 235]
        elif risk_val <= 0.25:
            color = [180, 115, 0, 235]
        else:
            color = [180, 35, 24, 240]

        point_rec = {
            "lot_id": lot["lot_id"],
            "vehicle_id": lot["vehicle_id"],
            "product": lot["product"],
            "route": f"{lot['origin_city']} to {lot['dest_city']}",
            "status": lot["status"],
            "risk_text": f"{risk_val*100:.1f}% ({decision['risk_label']})",
            "lon": v_lon,
            "lat": v_lat,
            "color": color,
        }
        vehicle_points.append(point_rec)
        if lot["lot_id"] == st.session_state.selected_lot_id:
            selected_points.append(point_rec)

    # Frame using exact bounding-box midpoint with padding so edge labels (e.g. Chennai) never clip
    min_lat, max_lat = (min(all_lats), max(all_lats)) if all_lats else (12.0, 18.6)
    min_lon, max_lon = (min(all_lons), max(all_lons)) if all_lons else (74.8, 80.3)
    center_lat = (min_lat + max_lat) / 2.0
    center_lon = (min_lon + max_lon) / 2.0
    span = max(max_lat - min_lat, max_lon - min_lon)
    zoom = 5.5 if span < 3.5 else (5.05 if span < 6.0 else 4.7)

    planned_color = [138, 162, 173, 170] if IS_DARK else [130, 146, 153, 180]
    reroute_color = [78, 184, 199, 245] if IS_DARK else [31, 92, 102, 245]
    city_dot_color = [155, 174, 181, 215] if IS_DARK else [98, 112, 117, 210]
    city_txt_color = [180, 198, 205, 235] if IS_DARK else [90, 104, 110, 225]
    sel_fill_color = [78, 184, 199, 70] if IS_DARK else [31, 92, 102, 55]
    sel_line_color = [126, 211, 222, 245] if IS_DARK else [21, 63, 70, 245]
    veh_line_color = [14, 20, 23, 255] if IS_DARK else [255, 255, 255, 255]
    veh_txt_color = [230, 238, 240, 255] if IS_DARK else [21, 63, 70, 255]
    veh_txt_bg = [22, 32, 37, 235] if IS_DARK else [255, 255, 255, 230]

    layers = [
        pdk.Layer(
            "PathLayer",
            data=planned_paths,
            get_path="path",
            get_color=planned_color,
            width_scale=1,
            width_min_pixels=2,
            pickable=False,
        ),
        pdk.Layer(
            "PathLayer",
            data=rerouted_paths,
            get_path="path",
            get_color=reroute_color,
            width_scale=1,
            width_min_pixels=4,
            pickable=False,
        ),
        pdk.Layer(
            "ScatterplotLayer",
            data=city_points,
            get_position="[lon, lat]",
            get_fill_color=city_dot_color,
            get_radius=7000,
            radius_min_pixels=4,
            radius_max_pixels=7,
            pickable=False,
        ),
        pdk.Layer(
            "TextLayer",
            data=city_points,
            get_position="[lon, lat]",
            get_text="name",
            get_color=city_txt_color,
            get_size=11,
            get_alignment_baseline="'top'",
            get_pixel_offset=[0, 10],
        ),
        pdk.Layer(
            "ScatterplotLayer",
            data=selected_points,
            get_position="[lon, lat]",
            get_fill_color=sel_fill_color,
            get_line_color=sel_line_color,
            stroked=True,
            line_width_min_pixels=2.5,
            get_radius=26000,
            radius_min_pixels=13,
            radius_max_pixels=20,
        ),
        pdk.Layer(
            "ScatterplotLayer",
            data=vehicle_points,
            get_position="[lon, lat]",
            get_fill_color="color",
            get_line_color=veh_line_color,
            stroked=True,
            line_width_min_pixels=1.5,
            get_radius=14000,
            radius_min_pixels=7,
            radius_max_pixels=11,
            pickable=True,
        ),
        pdk.Layer(
            "TextLayer",
            data=vehicle_points,
            get_position="[lon, lat]",
            get_text="vehicle_id",
            get_color=veh_txt_color,
            get_size=11,
            background=True,
            get_background_color=veh_txt_bg,
            background_padding=[4, 2, 4, 2],
            get_alignment_baseline="'bottom'",
            get_pixel_offset=[0, -12],
        ),
    ]

    view_state = pdk.ViewState(
        latitude=center_lat,
        longitude=center_lon,
        zoom=zoom,
        pitch=0,
    )

    return pdk.Deck(
        layers=layers,
        initial_view_state=view_state,
        map_provider="carto",
        map_style="dark" if IS_DARK else "light",
        tooltip={
            "html": "<b>{vehicle_id}</b> ({lot_id})<br/>{product} · {route}<br/>Status: {status}<br/>Spoilage risk: {risk_text}",
            "style": {
                "backgroundColor": "#1C2A30" if IS_DARK else "#153F46",
                "color": "#FFFFFF",
                "fontSize": "12px",
                "border": "1px solid #32464F" if IS_DARK else "none",
            },
        },
    )


def _render_live_fleet_fragment_body() -> None:
    """Advance simulation if playing, then render KPIs, live map, telemetry table, and action list."""
    if st.session_state.is_playing:
        now_wall = time.time()
        if now_wall - float(st.session_state.last_tick_wall) >= 1.6:
            step_fleet(
                st.session_state.lots,
                tick_minutes=int(st.session_state.tick_minutes),
                weather_by_city=st.session_state.weather_by_city,
                rng=st.session_state.rng,
            )
            st.session_state.tick_count += 1
            st.session_state.last_tick_wall = now_wall

    evaluated = _evaluate_all_lots()

    # Top operational KPIs (consistent 1-line sublabels so heights match cleanly)
    active_rows = [row for row in evaluated if row[0]["status"] not in ("Delivered", "Sold Early")]
    at_risk_rows = [row for row in active_rows if row[1]["spoilage_risk"] >= 0.05]
    high_risk_count = sum(1 for row in active_rows if row[1]["spoilage_risk"] > 0.25)
    total_expected_loss = sum(float(row[1]["expected_loss_rs"]) for row in active_rows)
    delivered_count = sum(1 for row in evaluated if row[0]["status"] == "Delivered")
    sold_early_count = sum(1 for row in evaluated if row[0]["status"] == "Sold Early")
    latest_sim_ts = max(row[0]["positions"][-1]["timestamp"] for row in evaluated)

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        f'<div class="cg-kpi-card">'
        f'<div><div class="cg-kpi-label">Lots at Risk (&gt; 5%)</div>'
        f'<div class="cg-kpi-value">{len(at_risk_rows)} <span style="font-size:0.88rem;font-weight:500;color:var(--cg-muted);">of {len(active_rows)} active</span></div></div>'
        f'<div class="cg-kpi-sub">{high_risk_count} high risk (&gt;25%)</div>'
        f"</div>",
        unsafe_allow_html=True,
    )
    k2.markdown(
        f'<div class="cg-kpi-card">'
        f'<div><div class="cg-kpi-label">Total Expected Loss</div>'
        f'<div class="cg-kpi-value">{format_inr(total_expected_loss)}</div></div>'
        f'<div class="cg-kpi-sub">Monte Carlo risk x mandi value</div>'
        f"</div>",
        unsafe_allow_html=True,
    )
    k3.markdown(
        f'<div class="cg-kpi-card">'
        f'<div><div class="cg-kpi-label">Lots Delivered</div>'
        f'<div class="cg-kpi-value">{delivered_count} <span style="font-size:0.88rem;font-weight:500;color:var(--cg-muted);">of {len(evaluated)}</span></div></div>'
        f'<div class="cg-kpi-sub">{sold_early_count} settled via early sale</div>'
        f"</div>",
        unsafe_allow_html=True,
    )
    k4.markdown(
        f'<div class="cg-kpi-card">'
        f'<div><div class="cg-kpi-label">Last Telemetry Update</div>'
        f'<div class="cg-kpi-value" style="font-size:1.15rem;padding-top:0.15rem;">{latest_sim_ts[-8:]}</div></div>'
        f'<div class="cg-kpi-sub">Simulated · Tick #{st.session_state.tick_count} ({latest_sim_ts[:10]})</div>'
        f"</div>",
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    # Map + synchronized vehicle telemetry table
    col_map, col_pos = st.columns([1.08, 1.0], gap="medium")

    with col_map:
        st.markdown('<div class="cg-section-title">Corridor Tracking Map</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="cg-section-sub">Straight-line simulated corridors. Selecting a lot highlights its vehicle.</div>',
            unsafe_allow_html=True,
        )
        deck = _build_fleet_deck(evaluated)
        st.pydeck_chart(deck, use_container_width=True, height=390)
        st.markdown(
            f"""
            <div class="cg-legend">
                <span><span class="cg-dot" style="background:{THEME['chart_safe']};"></span>Low risk (&lt;5%)</span>
                <span><span class="cg-dot" style="background:{THEME['chart_warn']};"></span>Medium (5–25%)</span>
                <span><span class="cg-dot" style="background:{THEME['chart_risk']};"></span>High (&gt;25%)</span>
                <span><span class="cg-dot" style="background:{THEME['chart_primary']};"></span>Rerouted path</span>
                <span><span class="cg-dot" style="background:#526066;"></span>Delivered / Settled</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_pos:
        st.markdown('<div class="cg-section-title">Vehicle Positions &amp; ETA</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="cg-section-sub">Sorted by spoilage risk (highest first). Positions are software-simulated.</div>',
            unsafe_allow_html=True,
        )
        pos_rows = []
        for lot, _, _, _, _, _, _ in evaluated:
            pos = lot["positions"][-1]
            pos_rows.append(
                {
                    "Vehicle": lot["vehicle_id"],
                    "Lot": lot["lot_id"],
                    "Lat": f"{pos['lat']:.4f}",
                    "Lon": f"{pos['lon']:.4f}",
                    "Progress": f"{lot['progress']*100:.1f}%",
                    "ETA": _format_eta(lot),
                    "Updated": pos["timestamp"][-8:],
                }
            )
        render_html_table(
            pos_rows,
            columns=["Vehicle", "Lot", "Lat", "Lon", "Progress", "ETA", "Updated"],
            highlight_col="Lot",
            highlight_val=st.session_state.selected_lot_id,
            max_height_px=390,
        )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # Decision & Action Table sorted by risk (highest first)
    st.markdown(
        '<div class="cg-section-title">Recommended Actions by Shipment (Highest Risk First)</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="cg-section-sub">'
        'Safety rule: options above 5% spoilage risk are excluded before comparing cost. '
        'If all options exceed 5%, the lowest-risk option is flagged for human review.'
        "</div>",
        unsafe_allow_html=True,
    )

    for lot, decision, _, _, _, price_kg, p_src in evaluated:
        is_selected = lot["lot_id"] == st.session_state.selected_lot_id
        risk_pct = decision["spoilage_risk"] * 100.0
        rem_pct = decision["remaining_shelf_life"] * 100.0
        cons = current_lot_consumption(lot)

        status_badges = []
        if lot["status"] == "Delivered":
            status_badges.append('<span class="cg-badge cg-badge-neutral">DELIVERED</span>')
        elif lot["status"] == "Sold Early":
            status_badges.append('<span class="cg-badge cg-badge-teal">SOLD EARLY</span>')
        elif lot["rerouted"]:
            status_badges.append('<span class="cg-badge cg-badge-teal">REROUTED</span>')

        if lot["cooler_status"] == "fault" and lot["status"] == "In Transit":
            status_badges.append('<span class="cg-badge cg-badge-risk">COOLER FAULT</span>')
        if float(lot.get("door_open_remaining_min", 0.0)) > 0 and lot["status"] == "In Transit":
            status_badges.append('<span class="cg-badge cg-badge-warn">DOOR OPEN +5C</span>')
        if decision["needs_human_review"]:
            status_badges.append('<span class="cg-review-flag">NEEDS HUMAN REVIEW</span>')

        with st.container(border=True):
            c_info, c_metrics, c_rec, c_btn = st.columns([2.1, 1.6, 2.6, 1.1])
            with c_info:
                selected_tag = " · <span style='color:var(--cg-heading);font-weight:700;'>Selected</span>" if is_selected else ""
                st.markdown(
                    f"<div style='font-weight:600;font-size:0.94rem;color:var(--cg-heading);'>"
                    f"{svg_icon('truck')}{html.escape(lot['lot_id'])} · {html.escape(lot['product'])} ({lot['quantity_kg']:,} kg){selected_tag}</div>"
                    f"<div style='font-size:0.8rem;color:var(--cg-muted);margin:0.18rem 0 0.35rem 0;'>"
                    f"{html.escape(lot['vehicle_id'])} · {html.escape(lot['origin_city'])} &rarr; {html.escape(lot['dest_city'])} · "
                    f"Price: {format_inr(price_kg)}/kg {source_badge_html(p_src)}"
                    f"</div>"
                    f"<div>{' '.join(status_badges)}</div>",
                    unsafe_allow_html=True,
                )

            with c_metrics:
                st.markdown(
                    f"<div style='font-size:0.82rem;line-height:1.62;color:var(--cg-text);' class='tabular'>"
                    f"<span style='color:var(--cg-muted);'>Risk:</span> {risk_badge_html(decision['risk_label'], risk_pct)}<br>"
                    f"<span style='color:var(--cg-muted);'>Expected loss:</span> <strong style='color:var(--cg-text);'>{format_inr(decision['expected_loss_rs'])}</strong><br>"
                    f"<span style='color:var(--cg-muted);'>Shelf life left:</span> <strong style='color:var(--cg-text);'>{rem_pct:.1f}%</strong> · "
                    f"<span style='color:var(--cg-muted);'>Temp:</span> <strong style='color:var(--cg-text);'>{cons['latest_temp_c']:.1f}°C</strong><br>"
                    f"<span style='color:var(--cg-muted);'>Confidence:</span> <strong style='color:var(--cg-text);'>{decision['confidence']}</strong> ({decision['confidence_share']*100:.0f}%)"
                    f"</div>",
                    unsafe_allow_html=True,
                )

            with c_rec:
                st.markdown(
                    f"<div style='font-size:0.85rem;font-weight:600;color:var(--cg-heading);'>"
                    f"{html.escape(decision['recommended_action'])}"
                    f"</div>"
                    f"<div style='font-size:0.8rem;color:var(--cg-muted);margin-top:0.2rem;line-height:1.4;'>"
                    f"{html.escape(decision['reason'])}"
                    f"</div>",
                    unsafe_allow_html=True,
                )

            with c_btn:
                if st.button("Select", key=f"sel_{lot['lot_id']}", use_container_width=True):
                    st.session_state.selected_lot_id = lot["lot_id"]
                    st.rerun()

                can_apply = (
                    lot["status"] == "In Transit"
                    and decision["recommended_action"] != "Continue"
                )
                if st.button(
                    "Apply action",
                    key=f"apply_{lot['lot_id']}",
                    type="primary" if can_apply else "secondary",
                    disabled=not can_apply,
                    use_container_width=True,
                ):
                    _execute_lot_action(lot, decision)
                    st.rerun()


@st.fragment(run_every=2)
def render_live_fleet_playing() -> None:
    """Auto-refreshing live fleet fragment active only when simulation playback is Playing."""
    _render_live_fleet_fragment_body()


@st.fragment
def render_live_fleet_paused() -> None:
    """Static live fleet fragment when simulation playback is Paused."""
    _render_live_fleet_fragment_body()


# ---------------------------------------------------------------------------
# Three Main Tabs: Live Fleet, Lot Detail, Evaluation
# ---------------------------------------------------------------------------
tab_fleet, tab_detail, tab_eval = st.tabs(["Live Fleet", "Lot Detail", "Evaluation"])

with tab_fleet:
    if st.session_state.is_playing:
        render_live_fleet_playing()
    else:
        render_live_fleet_paused()

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

    with st.expander("Add shipment or batch"):
        products_df = load_products()
        with st.form("add_lot_form", clear_on_submit=False):
            fc1, fc2, fc3 = st.columns(3)
            with fc1:
                new_lot_id = st.text_input("Lot ID", value=f"CG-{101 + len(st.session_state.lots)}")
                new_product = st.selectbox("Product", options=products_df["product"].tolist())
                new_qty = st.number_input("Quantity (kg)", min_value=100, max_value=20000, value=1200, step=100)
            with fc2:
                new_vehicle = st.text_input("Vehicle ID", value=f"KA-19-N-{200 + len(st.session_state.lots)}")
                city_list = list(CITIES.keys())
                new_origin = st.selectbox("Origin city", options=city_list, index=city_list.index("Mangaluru"))
                new_dest = st.selectbox("Destination city", options=city_list, index=city_list.index("Bengaluru"))
            with fc3:
                new_duration = st.slider("Planned duration (hours)", min_value=4.0, max_value=16.0, value=8.5, step=0.5)
                default_sp = 4.0 if new_product == "Coriander" else 8.0
                new_setpoint = st.number_input("Cooler setpoint (°C)", min_value=0.0, max_value=20.0, value=default_sp, step=0.5)
                new_cooler = st.selectbox("Initial cooler status", options=["ok", "fault"], index=0)

            submitted = st.form_submit_button("Dispatch shipment", type="primary")
            if submitted:
                existing_ids = {l["lot_id"] for l in st.session_state.lots}
                if not new_lot_id.strip() or not new_vehicle.strip():
                    st.error("Lot ID and Vehicle ID are required.")
                elif new_lot_id.strip() in existing_ids:
                    st.error(f"Lot ID '{new_lot_id}' already exists.")
                elif new_origin == new_dest:
                    st.error("Origin and destination cities must be different.")
                else:
                    created = create_custom_lot(
                        lot_id=new_lot_id,
                        product=new_product,
                        quantity_kg=int(new_qty),
                        vehicle_id=new_vehicle,
                        origin_city=new_origin,
                        dest_city=new_dest,
                        planned_duration_hours=float(new_duration),
                        setpoint_c=float(new_setpoint),
                        cooler_status=new_cooler,
                    )
                    st.session_state.lots.append(created)
                    st.session_state.weather_by_city.update(fetch_weather_for_lots([created]))
                    st.session_state.selected_lot_id = created["lot_id"]
                    st.session_state.action_log.insert(
                        0,
                        {
                            "Sim Time": created["sim_time"].strftime("%Y-%m-%d %H:%M:%S"),
                            "Lot ID": created["lot_id"],
                            "Product": created["product"],
                            "Trigger": "Dispatcher intake",
                            "Action Applied": f"Dispatched {new_origin} -> {new_dest}",
                            "Status": "In Transit",
                            "Action Cost": "₹0",
                            "Notes": f"{new_qty} kg on {new_vehicle}",
                        },
                    )
                    st.success(f"Shipment {created['lot_id']} added to active fleet.")
                    st.rerun()

    with st.expander("Action & alert history"):
        if st.session_state.action_log:
            render_html_table(
                st.session_state.action_log,
                columns=["Sim Time", "Lot ID", "Product", "Trigger", "Action Applied", "Status", "Action Cost", "Notes"],
            )
        else:
            st.caption("No events or actions recorded yet. Trigger a cooler fault or apply a recommended action to populate history.")


with tab_detail:
    all_lot_ids = [lot["lot_id"] for lot in st.session_state.lots]
    if st.session_state.selected_lot_id not in all_lot_ids:
        st.session_state.selected_lot_id = all_lot_ids[0]

    chosen_lot_id = st.selectbox(
        "Select shipment lot",
        options=all_lot_ids,
        index=all_lot_ids.index(st.session_state.selected_lot_id),
        format_func=lambda lid: next(
            f"{x['lot_id']} · {x['product']} · {x['origin_city']} to {x['dest_city']} ({x['status']})"
            for x in st.session_state.lots
            if x["lot_id"] == lid
        ),
        key="detail_lot_select",
    )
    st.session_state.selected_lot_id = chosen_lot_id
    lot = next(x for x in st.session_state.lots if x["lot_id"] == chosen_lot_id)

    outside_temp, w_src, w_ts = blended_outside_temp(
        lot["origin_city"], lot["dest_city"], lot["progress"], st.session_state.weather_by_city
    )
    price_info = _get_lot_price(lot)
    price_kg = float(price_info["price_per_kg"])
    decision = evaluate_lot_options(lot, price_per_kg=price_kg, outside_temp_c=outside_temp)
    cons = current_lot_consumption(lot)

    if decision["needs_human_review"]:
        st.markdown(
            f'<div class="cg-error-box">'
            f"{svg_icon('alert', THEME['risk_fg'])}NEEDS HUMAN REVIEW: No option keeps spoilage risk under 5%. "
            f"Lowest achievable risk is {decision['recommended_option']['spoilage_risk']*100:.1f}% ({html.escape(decision['recommended_action'])})."
            f"</div>",
            unsafe_allow_html=True,
        )

    # Lot header summary strip (equal heights)
    d1, d2, d3, d4, d5 = st.columns(5)
    d1.markdown(
        f'<div class="cg-kpi-card"><div><div class="cg-kpi-label">Shipment</div>'
        f'<div class="cg-kpi-value" style="font-size:1.12rem;">{html.escape(lot["product"])}</div></div>'
        f'<div class="cg-kpi-sub">{lot["quantity_kg"]:,} kg · {html.escape(lot["vehicle_id"])}</div></div>',
        unsafe_allow_html=True,
    )
    d2.markdown(
        f'<div class="cg-kpi-card"><div><div class="cg-kpi-label">Route &amp; Status</div>'
        f'<div class="cg-kpi-value" style="font-size:1.05rem;">{html.escape(lot["origin_city"])} &rarr; {html.escape(lot["dest_city"])}</div></div>'
        f'<div class="cg-kpi-sub">{html.escape(lot["status"])} · {lot["progress"]*100:.0f}% · ETA {_format_eta(lot)}</div></div>',
        unsafe_allow_html=True,
    )
    d3.markdown(
        f'<div class="cg-kpi-card"><div><div class="cg-kpi-label">Spoilage Risk</div>'
        f'<div class="cg-kpi-value" style="font-size:1.15rem;">{decision["spoilage_risk"]*100:.1f}%</div></div>'
        f'<div class="cg-kpi-sub">{risk_badge_html(decision["risk_label"])} · Loss {format_inr(decision["expected_loss_rs"])}</div></div>',
        unsafe_allow_html=True,
    )
    d4.markdown(
        f'<div class="cg-kpi-card"><div><div class="cg-kpi-label">Cargo &amp; Ambient Temp</div>'
        f'<div class="cg-kpi-value" style="font-size:1.15rem;">{cons["latest_temp_c"]:.1f}°C</div></div>'
        f'<div class="cg-kpi-sub">Out {outside_temp:.1f}°C {source_badge_html(w_src)} · {w_ts[-8:]}</div></div>',
        unsafe_allow_html=True,
    )
    d5.markdown(
        f'<div class="cg-kpi-card"><div><div class="cg-kpi-label">Mandi Price &amp; Quality</div>'
        f'<div class="cg-kpi-value" style="font-size:1.15rem;">{format_inr(price_kg)}/kg</div></div>'
        f'<div class="cg-kpi-sub">{source_badge_html(price_info["source"])} · Conf: {decision["confidence"]} ({decision["confidence_share"]*100:.0f}%)</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # Shelf-life remaining bar
    rem_pct = decision["remaining_shelf_life"] * 100.0
    used_pct = min(100.0, decision["consumed_total"] * 100.0)
    bar_color = THEME["chart_safe"] if rem_pct > 25 else (THEME["chart_warn"] if rem_pct > 10 else THEME["chart_risk"])
    st.markdown(
        f"""
        <div class="cg-kpi-card" style="min-height:auto;margin-bottom:0.85rem;">
            <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:0.4rem;">
                <span style="font-size:0.86rem;font-weight:600;color:var(--cg-heading);">Remaining Biological Shelf Life</span>
                <span class="tabular" style="font-size:0.9rem;font-weight:700;color:{bar_color};">
                    {rem_pct:.2f}% remaining ({used_pct:.2f}% consumed)
                </span>
            </div>
            <div class="cg-bar-wrap">
                <div class="cg-bar-fill" style="width:{max(1.0, rem_pct):.1f}%;background:{bar_color};"></div>
            </div>
            <div style="font-size:0.78rem;color:var(--cg-muted);margin-top:0.35rem;">
                Reference shelf life: {lot['ref_shelf_life_hours']:.0f} h at {lot['ref_temp_c']:.0f}°C ·
                Safe max temp: {lot['safe_max_temp_c']:.0f}°C · Cooler status: <strong>{html.escape(lot['cooler_status'].upper())}</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Compute trace for Temperature & Shelf-life charts
    step_temps, dt_values = get_lot_temperature_series(lot)
    if step_temps:
        trace = shelf_life_trace(
            step_temps,
            dt_values,
            lot["ref_shelf_life_hours"],
            lot["ref_temp_c"],
            initial_consumed=lot["initial_consumed"],
        )
        chart_rows = []
        for r, filled_t, flag, rem_val in zip(
            lot["readings"][1:], trace["filled_temps"], trace["flags"], trace["remaining"]
        ):
            chart_rows.append(
                {
                    "Elapsed (h)": round(float(r["elapsed_hours"]), 2),
                    "Temperature (°C)": round(float(filled_t), 2),
                    "Reading Type": "Forward-filled" if flag == "filled" else "Simulated sensor",
                    "Remaining Shelf Life (%)": round(float(rem_val) * 100.0, 2),
                }
            )
    else:
        chart_rows = [
            {
                "Elapsed (h)": 0.0,
                "Temperature (°C)": float(lot["true_temp_c"]),
                "Reading Type": "Simulated sensor",
                "Remaining Shelf Life (%)": round(max(0.0, 1.0 - lot["initial_consumed"]) * 100.0, 2),
            }
        ]
    chart_df = pd.DataFrame(chart_rows)
    max_x = max(0.5, float(chart_df["Elapsed (h)"].max()) * 1.06)

    ch_left, ch_right = st.columns(2, gap="medium")
    with ch_left:
        st.markdown('<div class="cg-section-title">Cargo Temperature History</div>', unsafe_allow_html=True)
        temp_line = (
            alt.Chart(chart_df)
            .mark_line(color=THEME["chart_primary"], strokeWidth=2)
            .encode(
                x=alt.X("Elapsed (h):Q", title="Hours in transit", scale=alt.Scale(domain=[0, max_x])),
                y=alt.Y("Temperature (°C):Q", title="Temperature (°C)", scale=alt.Scale(zero=False, padding=2)),
            )
        )
        temp_pts = (
            alt.Chart(chart_df)
            .mark_point(size=42, filled=True)
            .encode(
                x="Elapsed (h):Q",
                y="Temperature (°C):Q",
                color=alt.Color(
                    "Reading Type:N",
                    scale=alt.Scale(
                        domain=["Simulated sensor", "Forward-filled"],
                        range=[THEME["chart_primary"], THEME["chart_warn"]],
                    ),
                    legend=alt.Legend(title=None),
                ),
                tooltip=["Elapsed (h)", "Temperature (°C)", "Reading Type"],
            )
        )
        ref_label = f"Ref ({lot['ref_temp_c']:.0f}°C)"
        max_label = f"Safe Max ({lot['safe_max_temp_c']:.0f}°C)"
        ref_df = pd.DataFrame(
            [
                {"y": float(lot["ref_temp_c"]), "Threshold": ref_label},
                {"y": float(lot["safe_max_temp_c"]), "Threshold": max_label},
            ]
        )
        ref_rules = (
            alt.Chart(ref_df)
            .mark_rule(strokeDash=[5, 4], strokeWidth=1.5)
            .encode(
                y="y:Q",
                color=alt.Color(
                    "Threshold:N",
                    scale=alt.Scale(domain=[ref_label, max_label], range=[THEME["chart_safe"], THEME["chart_risk"]]),
                    legend=alt.Legend(title=None),
                ),
            )
        )
        temp_chart = _style_altair(
            (temp_line + temp_pts + ref_rules)
            .resolve_scale(color="independent")
            .properties(height=295)
        )
        st.altair_chart(temp_chart, use_container_width=True, theme=None)

    with ch_right:
        st.markdown('<div class="cg-section-title">Remaining Shelf Life Over Time</div>', unsafe_allow_html=True)
        rem_base = (
            alt.Chart(chart_df)
            .mark_area(line={"color": THEME["accent"], "strokeWidth": 2}, color=THEME["area_fill"], opacity=0.55)
            .encode(
                x=alt.X("Elapsed (h):Q", title="Hours in transit", scale=alt.Scale(domain=[0, max_x])),
                y=alt.Y("Remaining Shelf Life (%):Q", title="Remaining (%)", scale=alt.Scale(domain=[0, 100])),
                tooltip=["Elapsed (h)", "Remaining Shelf Life (%)"],
            )
            .properties(height=295)
        )
        st.altair_chart(_style_altair(rem_base), use_container_width=True, theme=None)

    # Formula check expander (clean non-truncating cards + readable code pills)
    with st.expander("Formula check (verify by hand)"):
        pre_rate = rate_multiplier(lot["pre_transit_temp_c"], lot["ref_temp_c"])
        pre_pct = cons["initial_consumed"] * 100.0
        in_pct = cons["in_transit_consumed"] * 100.0
        tot_pct = cons["total_consumed"] * 100.0
        rem_check_pct = cons["remaining"] * 100.0
        last_flag = "forward-filled" if (lot["readings"][-1]["temp_c"] is None) else "measured"

        f1, f2, f3, f4, f5 = st.columns(5)
        f1.markdown(
            f'<div class="cg-kpi-card" style="min-height:84px;">'
            f'<div class="cg-kpi-label">Hours Elapsed</div>'
            f'<div class="cg-kpi-value" style="font-size:1.15rem;">{lot["elapsed_hours"]:.2f} h</div>'
            f'<div class="cg-kpi-sub">In-transit time</div></div>',
            unsafe_allow_html=True,
        )
        f2.markdown(
            f'<div class="cg-kpi-card" style="min-height:84px;">'
            f'<div class="cg-kpi-label">Latest Temp</div>'
            f'<div class="cg-kpi-value" style="font-size:1.15rem;">{cons["latest_temp_c"]:.2f}°C</div>'
            f'<div class="cg-kpi-sub">{last_flag}</div></div>',
            unsafe_allow_html=True,
        )
        f3.markdown(
            f'<div class="cg-kpi-card" style="min-height:84px;">'
            f'<div class="cg-kpi-label">Rate Multiplier</div>'
            f'<div class="cg-kpi-value" style="font-size:1.15rem;">{cons["latest_rate"]:.4f}x</div>'
            f'<div class="cg-kpi-sub">Q10 = 2 rule</div></div>',
            unsafe_allow_html=True,
        )
        f4.markdown(
            f'<div class="cg-kpi-card" style="min-height:84px;">'
            f'<div class="cg-kpi-label">Consumed</div>'
            f'<div class="cg-kpi-value" style="font-size:1.15rem;">{tot_pct:.2f}%</div>'
            f'<div class="cg-kpi-sub">Pre + transit</div></div>',
            unsafe_allow_html=True,
        )
        f5.markdown(
            f'<div class="cg-kpi-card" style="min-height:84px;">'
            f'<div class="cg-kpi-label">Remaining</div>'
            f'<div class="cg-kpi-value" style="font-size:1.15rem;">{rem_check_pct:.2f}%</div>'
            f'<div class="cg-kpi-sub">Clamped 0–100%</div></div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div style="margin-top:0.75rem;font-size:0.84rem;color:var(--cg-text);line-height:1.65;">
                <strong>Fixed Q10=2 formula breakdown:</strong><br>
                • <code>rate_multiplier = 2 ** ((T - ref_temp_c) / 10)</code> → at <code>{cons['latest_temp_c']:.2f}°C</code> vs <code>{lot['ref_temp_c']:.1f}°C</code>: <code>2 ** (({cons['latest_temp_c']:.2f} - {lot['ref_temp_c']:.1f}) / 10) = {cons['latest_rate']:.4f}</code><br>
                • <strong>Pre-transit aging</strong> (<code>{lot['pre_transit_hours']:.1f} h</code> at <code>{lot['pre_transit_temp_c']:.1f}°C</code>, rate <code>{pre_rate:.4f}x</code>): <code>({lot['pre_transit_hours']:.1f} / {lot['ref_shelf_life_hours']:.0f}) * {pre_rate:.4f} = {pre_pct:.2f}%</code><br>
                • <strong>In-transit consumption</strong> (<code>{lot['elapsed_hours']:.2f} h</code> across <code>{max(0, len(lot['readings'])-1)}</code> steps, <code>{cons['filled_count']}</code> forward-filled): <code>{in_pct:.2f}%</code><br>
                • <strong>Total consumed</strong> = <code>{pre_pct:.2f}% + {in_pct:.2f}% = {tot_pct:.2f}%</code><br>
                • <strong>Remaining</strong> = <code>max(0, 100% - {tot_pct:.2f}%) = {rem_check_pct:.2f}%</code>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # All Decision Options Table
    st.markdown('<div class="cg-section-title">Decision Options &amp; Safety Rule Comparison</div>', unsafe_allow_html=True)
    if decision["options"]:
        opt_rows = []
        rec_name = decision["recommended_action"]
        for opt in decision["options"]:
            opt_rows.append(
                {
                    "Option": f"{opt['action']} [RECOMMENDED]" if opt["action"] == rec_name else opt["action"],
                    "Allowed": "Yes" if opt["allowed"] else f"No ({opt['not_allowed_reason']})",
                    "Safety (<=5%)": "Safe" if opt["safe"] else "Above 5% limit",
                    "Spoilage Risk": f"{opt['spoilage_risk']*100:.1f}%",
                    "Expected Loss": format_inr(opt["expected_loss_rs"]),
                    "Action Cost": format_inr(opt["action_cost_rs"]),
                    "Total Cost": format_inr(opt["total_cost_rs"]),
                    "Details": opt["detail"],
                }
            )
        render_html_table(
            opt_rows,
            columns=["Option", "Allowed", "Safety (<=5%)", "Spoilage Risk", "Expected Loss", "Action Cost", "Total Cost", "Details"],
            highlight_col="Option",
            highlight_val=f"{rec_name} [RECOMMENDED]",
        )

        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
        can_apply_detail = lot["status"] == "In Transit" and decision["recommended_action"] != "Continue"
        c_act_btn, c_act_note = st.columns([1.3, 3.7])
        with c_act_btn:
            if st.button(
                f"Apply: {decision['recommended_action']}",
                type="primary",
                disabled=not can_apply_detail,
                use_container_width=True,
                key="detail_apply_btn",
            ):
                _execute_lot_action(lot, decision)
                st.rerun()
        with c_act_note:
            st.caption(decision["reason"])
    else:
        st.markdown(
            f'<div class="cg-notice-box">Lot {html.escape(lot["lot_id"])} is already {html.escape(lot["status"])}. No further routing or disposal actions pending.</div>',
            unsafe_allow_html=True,
        )


with tab_eval:
    st.markdown('<div class="cg-section-title">Policy &amp; Risk Calibration Benchmark</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="cg-notice-box">'
        "<strong>Simulated Evaluation Notice:</strong> The benchmark below runs 200 synthetic shipments using a fixed random seed (2026) "
        "to compare Policy A (Always Continue) against Policy B (Follow ChillGuard). These numbers reflect simulated scenarios, "
        "not real historical customer shipments."
        "</div>",
        unsafe_allow_html=True,
    )

    if st.button("Run 200 simulated lots", type="primary"):
        with st.spinner("Running 200 simulated shipments (500 Monte Carlo paths per decision)..."):
            st.session_state.eval_result = run_policy_evaluation(
                n_lots=200,
                seed=2026,
                prices_by_product=st.session_state.prices_by_product,
            )

    ev = st.session_state.eval_result
    if ev is None:
        st.caption("Click 'Run 200 simulated lots' above to run the Policy A vs Policy B comparison and calibration check.")
    else:
        e1, e2, e3, e4 = st.columns(4)
        e1.markdown(
            f'<div class="cg-kpi-card"><div><div class="cg-kpi-label">Spoiled Rate (Policy A vs B)</div>'
            f'<div class="cg-kpi-value">{ev["share_spoiled_a"]*100:.1f}% &rarr; {ev["share_spoiled_b"]*100:.1f}%</div></div>'
            f'<div class="cg-kpi-sub">Always continue vs ChillGuard</div></div>',
            unsafe_allow_html=True,
        )
        e2.markdown(
            f'<div class="cg-kpi-card"><div><div class="cg-kpi-label">Total Loss (Policy A vs B)</div>'
            f'<div class="cg-kpi-value" style="font-size:1.15rem;">{format_inr(ev["total_loss_a_rs"])} &rarr; {format_inr(ev["total_loss_b_rs"])}</div></div>'
            f'<div class="cg-kpi-sub">Spoilage + intervention costs</div></div>',
            unsafe_allow_html=True,
        )
        e3.markdown(
            f'<div class="cg-kpi-card"><div><div class="cg-kpi-label">Avoidable Loss Reduced</div>'
            f'<div class="cg-kpi-value" style="color:var(--cg-safe-fg);">{ev["avoidable_loss_reduced_pct"]:.1f}%</div></div>'
            f'<div class="cg-kpi-sub">Savings across {ev["n_lots"]} simulated lots</div></div>',
            unsafe_allow_html=True,
        )
        e4.markdown(
            f'<div class="cg-kpi-card"><div><div class="cg-kpi-label">Brier Score</div>'
            f'<div class="cg-kpi-value">{ev["brier_score"]:.4f}</div></div>'
            f'<div class="cg-kpi-sub">0.00 = perfect probability match</div></div>',
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)
        cal_left, cal_right = st.columns([1.2, 1.0], gap="medium")

        with cal_left:
            st.markdown('<div class="cg-section-title">Risk Calibration by Bucket (Predicted vs Actual)</div>', unsafe_allow_html=True)
            cal_df = ev["calibration_df"]
            cal_rows = []
            for _, r in cal_df.iterrows():
                pred_str = "—" if pd.isna(r["Mean Predicted Risk (%)"]) else f"{r['Mean Predicted Risk (%)']:.1f}%"
                act_str = "—" if pd.isna(r["Actual Spoiled (%)"]) else f"{r['Actual Spoiled (%)']:.1f}%"
                cal_rows.append(
                    {
                        "Risk Bucket": r["Risk Bucket"],
                        "Lots": int(r["Lots"]),
                        "Mean Predicted": pred_str,
                        "Actual Spoiled": act_str,
                    }
                )
            render_html_table(cal_rows, columns=["Risk Bucket", "Lots", "Mean Predicted", "Actual Spoiled"])

        with cal_right:
            st.markdown('<div class="cg-section-title">Calibration Reliability Curve</div>', unsafe_allow_html=True)
            valid_cal = cal_df.dropna(subset=["Mean Predicted Risk (%)", "Actual Spoiled (%)"])
            if not valid_cal.empty:
                diag_df = pd.DataFrame({"x": [0, 100], "y": [0, 100]})
                diag_line = alt.Chart(diag_df).mark_line(strokeDash=[5, 4], color=THEME["chart_diag"]).encode(x="x:Q", y="y:Q")
                cal_pts = (
                    alt.Chart(valid_cal)
                    .mark_line(point=alt.OverlayMarkDef(color=THEME["chart_primary"], size=55), color=THEME["chart_primary"], strokeWidth=2)
                    .encode(
                        x=alt.X("Mean Predicted Risk (%):Q", title="Predicted risk (%)", scale=alt.Scale(domain=[0, 100])),
                        y=alt.Y("Actual Spoiled (%):Q", title="Observed spoilage (%)", scale=alt.Scale(domain=[0, 100])),
                        tooltip=["Risk Bucket", "Lots", "Mean Predicted Risk (%)", "Actual Spoiled (%)"],
                    )
                )
                cal_chart = _style_altair((diag_line + cal_pts).properties(height=345))
                st.altair_chart(cal_chart, use_container_width=True, theme=None)

        st.markdown('<div class="cg-section-title">Actions Chosen Under Policy B</div>', unsafe_allow_html=True)
        act_rows = [{"Action": k, "Simulated Lots": int(v)} for k, v in ev["action_counts"].items()]
        render_html_table(act_rows, columns=["Action", "Simulated Lots"])
