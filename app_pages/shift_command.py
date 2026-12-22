"""View 2: Operations Research HiGHS MILP Shift Dispatch & Precedence Command Center."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from nuzul.or_engine.milp_dispatcher import dispatch_fifo_baseline, solve_shift_dispatch_milp
from nuzul.ui_state import build_shift_ticket_batch, get_cached_taxonomy

tax = get_cached_taxonomy()

st.title("OR shift command center (HiGHS MILP)", icon=":material/calendar_clock:")
st.caption(
    "Mixed-Integer Linear Programming floor scheduler minimizing probability-weighted SLA tardiness "
    "with non-overlapping agent routes and cross-department room precedence "
    "(Engineering finishes leak/AC repair before Housekeeping cleans the room)."
)

with st.container(border=True):
    st.subheader("Shift staffing capacity & incoming complaint wave", icon=":material/tune:")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        batch_size = st.slider("Incoming tickets", min_value=8, max_value=24, value=14, step=2)
    with c2:
        hk_staff = st.slider("Housekeeping staff", min_value=1, max_value=5, value=2)
    with c3:
        maint_staff = st.slider("Maintenance staff", min_value=1, max_value=4, value=2)
    with c4:
        fd_staff = st.slider("Front desk staff", min_value=1, max_value=4, value=2)
    with c5:
        fb_staff = st.slider("F&B staff", min_value=1, max_value=3, value=2)
    with c6:
        it_staff = st.slider("IT / Facilities staff", min_value=1, max_value=3, value=1)

staff_roster = {
    "housekeeping": hk_staff,
    "maintenance": maint_staff,
    "front_desk": fd_staff,
    "food_beverage": fb_staff,
    "facilities_it": it_staff,
}

tickets = build_shift_ticket_batch(batch_size=batch_size, seed=42)
milp_res = solve_shift_dispatch_milp(
    tickets=tickets,
    taxonomy=tax,
    staff_by_dept=staff_roster,
    shift_horizon_min=240.0,
)
fifo_res = dispatch_fifo_baseline(
    tickets=tickets,
    taxonomy=tax,
    staff_by_dept=staff_roster,
    shift_horizon_min=240.0,
)

fifo_tard = float(fifo_res["total_sla_tardiness_min"])
milp_tard = float(milp_res["total_sla_tardiness_min"])
tard_saved = round(milp_tard - fifo_tard, 1)

with st.container(horizontal=True):
    st.metric(
        "HiGHS MILP solve time",
        f"{milp_res['solve_ms']:.1f} ms",
        delta=0,
        delta_description=f"Status: {milp_res['status']}",
        border=True,
    )
    st.metric(
        "MILP SLA tardiness",
        f"{milp_tard:.1f} min",
        delta=f"{tard_saved:+.1f} min vs FIFO" if tard_saved != 0 else 0,
        delta_color="inverse",
        border=True,
    )
    st.metric(
        "FIFO uncoordinated tardiness",
        f"{fifo_tard:.1f} min",
        delta=f"{fifo_res['precedence_collisions']} room rework collisions",
        delta_color="inverse",
        border=True,
    )
    st.metric(
        "Precedence pairs enforced",
        str(milp_res["precedence_pairs_enforced"]),
        delta=0,
        delta_description="Maint -> Housekeeping",
        border=True,
    )

sched_df: pd.DataFrame = milp_res["schedule_df"]
active_df = sched_df[sched_df["staff_agent"] != "OVERFLOW"].copy() if not sched_df.empty else pd.DataFrame()

with st.container(border=True):
    st.subheader("Optimal floor dispatch Gantt schedule (4-hour shift clock)", icon=":material/view_timeline:")
    if active_df.empty:
        st.info("No floor tasks required dispatch in this batch.", title="Empty schedule")
    else:
        active_df["task_label"] = "Room " + active_df["room"].astype(str) + " (" + active_df["urgency"] + ")"
        gantt = (
            alt.Chart(active_df)
            .mark_bar(cornerRadius=4, height=20)
            .encode(
                x=alt.X(
                    "start_min:Q",
                    title="Shift timeline (minutes from shift start)",
                    scale=alt.Scale(domain=[0, 240]),
                ),
                x2="end_min:Q",
                y=alt.Y("staff_agent:N", title="Assigned shift agent", sort="ascending"),
                color=alt.Color("department_name:N", title="Department"),
                tooltip=[
                    alt.Tooltip("ticket_id:N", title="Ticket"),
                    alt.Tooltip("room:N", title="Room"),
                    alt.Tooltip("department_name:N", title="Department"),
                    alt.Tooltip("staff_agent:N", title="Agent"),
                    alt.Tooltip("urgency:N", title="Urgency"),
                    alt.Tooltip("start_min:Q", title="Start (min)"),
                    alt.Tooltip("end_min:Q", title="End (min)"),
                    alt.Tooltip("sla_deadline_min:Q", title="SLA deadline (min)"),
                    alt.Tooltip("sla_tardiness_min:Q", title="SLA tardiness (min)"),
                ],
            )
            .properties(height=max(260, 34 * active_df["staff_agent"].nunique()))
        )
        st.altair_chart(
            gantt,
            alt="HiGHS MILP Gantt schedule across hotel departments enforcing non-overlap and room precedence",
        )
        st.caption(
            "Verify precedence on multi-label rooms (such as Room 304, 215, 204, 419): "
            "Housekeeping never starts before Engineering & Maintenance finishes."
        )

with st.container(border=True):
    st.subheader("Dispatched work-order ledger", icon=":material/table_chart:")
    st.dataframe(
        sched_df,
        hide_index=True,
        alt="Detailed MILP work-order assignments, start/end minutes, and SLA compliance",
    )
