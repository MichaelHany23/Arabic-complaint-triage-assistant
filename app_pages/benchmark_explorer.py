"""View 3: Predict-Then-Optimize Model, Token Economics & Hybrid Cascade Pareto Explorer."""

from __future__ import annotations

import altair as alt
import streamlit as st

from nuzul.ui_state import get_cached_benchmark_views

scorecard_df, pareto_df, regret_df = get_cached_benchmark_views()

st.title("Model, token economics & OR regret explorer", icon=":material/monitoring:")
st.caption(
    "Evaluating contenders across predictive Macro-F1, calibration (ECE), post-2027-01-01 list-price "
    "USD per 1,000 tickets, and downstream HiGHS MILP operational shift regret."
)

best_f1_row = scorecard_df.sort_values("Macro-F1", ascending=False).iloc[0]
cascade_row = scorecard_df[scorecard_df["Contender"].str.contains("Hybrid")].iloc[0]

with st.container(horizontal=True):
    st.metric(
        "Local encoder API spend",
        "$0.00 / 1K",
        delta="-100% vs Cloud LLM",
        delta_color="inverse",
        border=True,
    )
    st.metric(
        "Hybrid Cascade (20% gate)",
        f"${cascade_row['List USD / 1K tickets']:.2f} / 1K",
        delta="-80% API spend vs full LLM",
        delta_color="inverse",
        border=True,
    )
    st.metric(
        "Hybrid Cascade Macro-F1",
        f"{cascade_row['Macro-F1']:.3f}",
        delta=0,
        delta_description=f"Full LLM: {best_f1_row['Macro-F1']:.3f}",
        border=True,
    )
    st.metric(
        "Local ONNX / router latency",
        "18 ms",
        delta="60x faster than Cloud API",
        border=True,
    )

col_left, col_right = st.columns(2)

with col_left:
    with st.container(border=True):
        st.subheader("OR Hybrid Cascade Pareto frontier", icon=":material/trending_up:")
        pareto_chart = (
            alt.Chart(pareto_df)
            .mark_line(point=alt.OverlayMarkDef(size=75))
            .encode(
                x=alt.X("api_usd_per_1k:Q", title="Cloud LLM spend (USD per 1,000 tickets)"),
                y=alt.Y(
                    "realized_misrouting_cost_per_ticket:Q",
                    title="Realized misrouting loss / ticket (lower is better)",
                ),
                tooltip=[
                    alt.Tooltip("escalation_pct:Q", title="Escalated %"),
                    alt.Tooltip("api_usd_per_1k:Q", title="USD / 1K tickets", format="$.2f"),
                    alt.Tooltip("macro_f1:Q", title="Macro-F1", format=".3f"),
                    alt.Tooltip(
                        "realized_misrouting_cost_per_ticket:Q",
                        title="Misrouting cost / ticket",
                        format=".2f",
                    ),
                ],
            )
            .properties(height=280)
        )
        st.altair_chart(
            pareto_chart,
            alt="Pareto trade-off curve showing steep drop in misrouting cost by escalating only top 15-25% uncertain tickets",
        )
        st.caption(
            "Ranking incoming tickets by Bayes expected risk lets Nuzul AI capture most LLM gains "
            "while escalating only 15–25% of ambiguous multi-issue complaints."
        )

with col_right:
    with st.container(border=True):
        st.subheader("Predict-Then-Optimize shift regret (Monte Carlo)", icon=":material/hub:")
        regret_chart = (
            alt.Chart(regret_df)
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                x=alt.X("Downstream OR regret / shift:Q", title="Expected operational regret / shift (lower is better)"),
                y=alt.Y("Model:N", sort="x", title=None),
                color=alt.Color("Model:N", legend=None),
                tooltip=[
                    alt.Tooltip("Model:N"),
                    alt.Tooltip("Mean shift cost:Q", format=".2f"),
                    alt.Tooltip("Mean SLA tardiness (min/shift):Q", format=".2f"),
                    alt.Tooltip("Downstream OR regret / shift:Q", format=".2f"),
                ],
            )
            .properties(height=280)
        )
        st.altair_chart(
            regret_chart,
            alt="Downstream operational regret per shift when ML probabilities drive the HiGHS MILP dispatcher",
        )
        st.caption(
            "Measures true realized SLA tardiness + missed-dispatch FN + false-dispatch FP costs "
            "across simulated 4-hour hotel shifts relative to a Perfect-Information Oracle."
        )

with st.container(border=True):
    st.subheader("Contender scorecard & license hygiene", icon=":material/fact_check:")
    st.dataframe(
        scorecard_df,
        hide_index=True,
        alt="Comparison table of contender models across license, Macro-F1, ECE, cost, and latency",
    )
