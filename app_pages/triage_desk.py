"""View 1: Live Arabic guest complaint triage, OR selective escalation gate, and guarded reply."""

from __future__ import annotations

import time

import altair as alt
import pandas as pd
import streamlit as st

from nuzul.data.cleaning import clean_review_text, detect_praise_signal
from nuzul.or_engine.selective_triage import evaluate_ticket_triage
from nuzul.replies.drafter import draft_guarded_arabic_reply
from nuzul.ui_state import get_active_router, get_cached_taxonomy, get_presets

tax = get_cached_taxonomy()
router, router_name = get_active_router()
presets = get_presets()
featured = [p for p in presets if p.get("featured_demo")]

st.title("Live triage & guest recovery desk", icon=":material/support_agent:")
st.caption(
    f"{tax.brand_name_en} ({tax.brand_name_ar}) — {tax.tagline_en}. "
    "All preset scenarios below are purpose-written multi-dialect synthetic examples."
)

preset_map = {f"{p['id']} · {p['title']}": p for p in featured}
preset_keys = ["Custom free-text input"] + list(preset_map.keys())

col_sel, col_urg, col_esc = st.columns([3, 1.3, 1.2], vertical_alignment="bottom")
with col_sel:
    chosen_key = st.selectbox(
        "Select multi-dialect hospitality scenario or enter custom feedback",
        options=preset_keys,
        index=1,
    )
selected_preset = preset_map.get(chosen_key)

with col_urg:
    default_urg = selected_preset["urgency"] if selected_preset else "standard"
    urgency = st.segmented_control(
        "Guest urgency state",
        options=["critical", "standard", "digest"],
        default=default_urg,
        key=f"urg_{chosen_key}",
    ) or "standard"

with col_esc:
    review_cost = st.number_input(
        "Escalation cost (units)",
        min_value=1.0,
        max_value=25.0,
        value=float(tax.human_review_cost),
        step=0.5,
    )

default_text = (
    selected_preset["text"]
    if selected_preset
    else "المكيف ينقط موية في الغرفة والحمام يحتاج تنظيف عاجل"
)

with st.container(border=True):
    if selected_preset:
        with st.container(horizontal=True):
            st.badge(f"Room {selected_preset['room']}", icon=":material/meeting_room:", color="blue")
            st.badge(f"Dialect: {selected_preset['dialect']}", icon=":material/translate:", color="violet")
            if selected_preset.get("has_praise"):
                st.badge("Mixed praise + complaint", icon=":material/sentiment_satisfied:", color="green")
    guest_text = st.text_area(
        "Arabic guest feedback (MSA, Gulf, Egyptian, Levantine, or mixed AR/EN)",
        value=default_text,
        height=105,
        key=f"txt_{chosen_key}",
    )

t0 = time.perf_counter()
cleaned_text, clean_meta = clean_review_text(guest_text, scrub_pii=True)
probs_vec = router.predict_proba([cleaned_text])[0]
infer_ms = (time.perf_counter() - t0) * 1000.0
probs_dict = {slug: float(probs_vec[i]) for i, slug in enumerate(tax.slugs)}
triage = evaluate_ticket_triage(probs_dict, taxonomy=tax, review_cost_override=review_cost)

with st.container(horizontal=True):
    st.metric(
        "Router latency",
        f"{infer_ms:.1f} ms",
        border=True,
    )
    st.metric(
        "Active teams routed",
        str(len(triage["auto_routed_slugs"])),
        border=True,
    )
    st.metric(
        "Expected auto-triage risk",
        f"{triage['total_auto_risk']:.2f}",
        border=True,
    )
    st.metric(
        "OR escalation savings",
        f"{triage['net_escalation_savings']:.2f}",
        border=True,
    )

if clean_meta["leaked_title_stripped"] or clean_meta["pii_masked"]:
    notes = []
    if clean_meta["leaked_title_stripped"]:
        notes.append(f"Stripped rating-leaking prefix `{clean_meta['leaked_title_stripped']}`")
    if clean_meta["pii_masked"]:
        notes.append("Masked personal staff/contact PII before downstream processing")
    st.info(" · ".join(notes), title="Preprocessor hygiene applied", icon=":material/shield:")

left_col, right_col = st.columns([1.15, 1.0])

with left_col:
    with st.container(border=True):
        st.subheader("Calibrated department probabilities & OR thresholds", icon=":material/tune:")
        cat_df = pd.DataFrame(triage["per_category"])
        cat_df["Decision"] = cat_df["auto_active"].map(
            {True: "Route (p >= tau*)", False: "Skip (p < tau*)"}
        )

        bars = (
            alt.Chart(cat_df)
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                x=alt.X("probability:Q", title="Calibrated probability", scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("name_en:N", sort="-x", title=None),
                color=alt.Color("Decision:N"),
                tooltip=[
                    alt.Tooltip("name_en:N", title="Department"),
                    alt.Tooltip("name_ar:N", title="Arabic team"),
                    alt.Tooltip("probability:Q", title="Probability", format=".3f"),
                    alt.Tooltip("bayes_threshold:Q", title="Bayes threshold tau*", format=".3f"),
                    alt.Tooltip("expected_risk:Q", title="Expected risk", format=".2f"),
                ],
            )
        )
        ticks = (
            alt.Chart(cat_df)
            .mark_tick(thickness=3, size=22, color="#B91C1C")
            .encode(
                x="bayes_threshold:Q",
                y=alt.Y("name_en:N", sort="-x"),
                tooltip=[alt.Tooltip("bayes_threshold:Q", title="OR Bayes threshold tau*", format=".3f")],
            )
        )
        st.altair_chart(
            (bars + ticks).properties(height=250),
            alt="Department probabilities compared against cost-sensitive Bayes thresholds",
        )
        st.caption(
            "Vertical crimson ticks mark each team's cost-sensitive OR threshold "
            r"$\tau^*_k = C^{\text{FP}}_k / (C^{\text{FN}}_k + C^{\text{FP}}_k)$."
        )

        if triage["verdict"] == "escalate_review":
            st.warning(
                f"Expected misrouting cost ({triage['total_auto_risk']:.2f}) exceeds review cost "
                f"({triage['escalation_cost']:.2f}). Duty manager verification is optimal before dispatch.",
                title="OR gate verdict: Escalate to duty manager",
                icon=":material/person_alert:",
            )
        elif triage["verdict"] == "no_actionable_issue":
            st.info(
                "No operational floor team exceeded its dispatch threshold. Zero technician work orders created.",
                title="OR gate verdict: Non-actionable / courtesy follow-up only",
                icon=":material/check_circle:",
            )
        else:
            routed_names = [tax.by_slug[s].name_en for s in triage["auto_routed_slugs"]]
            if "maintenance" in triage["auto_routed_slugs"] and "housekeeping" in triage["auto_routed_slugs"]:
                prec_note = " Precedence rule active: Engineering completes repair before Housekeeping turnover."
            else:
                prec_note = ""
            st.success(
                f"Auto-dispatching to: {', '.join(routed_names)}.{prec_note}",
                title="OR gate verdict: Confident auto-dispatch",
                icon=":material/bolt:",
            )

with right_col:
    with st.container(border=True):
        st.subheader("Duty manager override & guarded Arabic reply", icon=":material/mark_chat_read:")

        slug_labels = {c.slug: f"{c.name_en} ({c.name_ar})" for c in tax.categories}
        label_to_slug = {v: k for k, v in slug_labels.items()}
        default_labels = [slug_labels[s] for s in triage["auto_routed_slugs"]]

        final_labels = st.pills(
            "Verified departments for floor dispatch & reply acknowledgment",
            options=list(slug_labels.values()),
            default=default_labels,
            selection_mode="multi",
            key=f"override_{chosen_key}_{round(review_cost, 1)}",
        )
        final_slugs = [label_to_slug[lbl] for lbl in (final_labels or [])]

        with st.container(horizontal=True):
            allow_comp = st.toggle(
                "Authorize compensation gesture (manager override)",
                value=False,
            )
            prefer_groq = st.toggle(
                "Use Groq live LLM if GROQ_API_KEY is set",
                value=False,
            )

        draft = draft_guarded_arabic_reply(
            guest_text=cleaned_text,
            routed_slugs=final_slugs,
            urgency=urgency,
            allow_compensation=allow_comp,
            prefer_llm=prefer_groq,
        )
        audit = draft["verification"]

        with st.container(horizontal=True):
            if audit["passed"]:
                st.badge(
                    "Policy verified: Zero unauthorized promises",
                    icon=":material/verified_user:",
                    color="green",
                )
            else:
                st.badge("Policy violation flagged", icon=":material/gpp_bad:", color="red")
            st.badge(f"{audit['word_count']} words", icon=":material/short_text:", color="gray")
            st.badge(f"Source: {draft['source']}", color="blue")
            if detect_praise_signal(cleaned_text):
                st.badge("Praise acknowledged", icon=":material/favorite:", color="green")

        st.container(border=True).markdown(draft["reply_ar"], text_alignment="right")
        st.caption(
            "Guardrail verifier deterministically blocks unauthorized refunds, discounts, free nights, "
            "upgrades, and missing department acknowledgments."
        )
