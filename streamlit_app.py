"""Nuzul AI (نُزُل) — Executive Guest Recovery & Operations Research Dispatch Console."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from nuzul.ui_state import get_active_router, get_cached_taxonomy

st.set_page_config(
    page_title="Nuzul AI (نُزُل) — Hospitality Triage & OR Dispatch",
    page_icon=":material/concierge:",
    layout="wide",
)

tax = get_cached_taxonomy()
_, router_label = get_active_router()

with st.sidebar:
    st.markdown(f"### :material/concierge: {tax.brand_name_en} · {tax.brand_name_ar}")
    st.caption(tax.tagline_ar)
    st.badge("Commercial Apache-2.0 Stack", icon=":material/verified:", color="green")
    st.caption(f"Active router: `{router_label}`")
    st.caption("OR Solver: `HiGHS MILP (scipy.optimize)`")
    st.caption("Dataset policy: `Zero raw HARD text published`")

nav = st.navigation(
    [
        st.Page(
            "app_pages/triage_desk.py",
            title="Live triage & recovery desk",
            icon=":material/support_agent:",
            default=True,
        ),
        st.Page(
            "app_pages/shift_command.py",
            title="OR shift command center",
            icon=":material/calendar_clock:",
        ),
        st.Page(
            "app_pages/benchmark_explorer.py",
            title="Model & economics benchmark",
            icon=":material/monitoring:",
        ),
    ]
)

nav.run()
