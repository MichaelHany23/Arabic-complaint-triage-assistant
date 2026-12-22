"""Mathematical and operational tests for the Operations Research engine (LP & HiGHS MILP)."""

from __future__ import annotations

import numpy as np

from nuzul.config import load_taxonomy
from nuzul.or_engine.milp_dispatcher import (
    ShiftTicket,
    dispatch_fifo_baseline,
    solve_shift_dispatch_milp,
)
from nuzul.or_engine.selective_triage import (
    compute_bayes_thresholds,
    evaluate_ticket_triage,
    solve_batch_selective_escalation,
)


def test_bayes_thresholds_reflect_asymmetric_costs() -> None:
    tax = load_taxonomy()
    taus = compute_bayes_thresholds(tax)
    # Maintenance FN cost (52) >> FP cost (11), so tau* = 11/63 < 0.25 < 0.50
    assert 0.15 < taus["maintenance"] < 0.25
    for val in taus.values():
        assert 0.0 < val < 0.5


def test_selective_escalation_lp_respects_capacity_budget() -> None:
    tax = load_taxonomy()
    rng = np.random.default_rng(7)
    y_prob = rng.uniform(0.05, 0.55, size=(20, len(tax.slugs)))
    res = solve_batch_selective_escalation(y_prob, taxonomy=tax, budget_fraction=0.25)
    assert res["escalated_count"] <= 5
    assert res["expected_total_cost"] <= res["pure_auto_expected_cost"] + 1e-6


def test_ticket_triage_gate_verdicts() -> None:
    tax = load_taxonomy()
    # Confident non-actionable review -> near-zero risk, no escalation, zero floor dispatch
    low_probs = {slug: 0.01 for slug in tax.slugs}
    v_empty = evaluate_ticket_triage(low_probs, taxonomy=tax)
    assert v_empty["verdict"] == "no_actionable_issue"
    assert v_empty["auto_routed_slugs"] == []

    # Highly uncertain multi-department probabilities -> risk exceeds review cost -> escalate
    ambig_probs = {slug: 0.22 for slug in tax.slugs}
    v_esc = evaluate_ticket_triage(ambig_probs, taxonomy=tax, review_cost_override=4.0)
    assert v_esc["verdict"] == "escalate_review"
    assert v_esc["should_escalate"] is True


def test_milp_enforces_maintenance_before_housekeeping_and_non_overlap() -> None:
    tax = load_taxonomy()
    tickets = [
        ShiftTicket(
            ticket_id="T-304",
            room="304",
            urgency="critical",
            probabilities={
                "housekeeping": 0.92,
                "maintenance": 0.95,
                "front_desk": 0.02,
                "food_beverage": 0.02,
                "facilities_it": 0.02,
                "commercial_digest": 0.01,
            },
            arrival_min=0.0,
        ),
        ShiftTicket(
            ticket_id="T-215",
            room="215",
            urgency="standard",
            probabilities={
                "housekeeping": 0.88,
                "maintenance": 0.90,
                "front_desk": 0.02,
                "food_beverage": 0.01,
                "facilities_it": 0.01,
                "commercial_digest": 0.01,
            },
            arrival_min=5.0,
        ),
    ]

    res = solve_shift_dispatch_milp(
        tickets=tickets,
        taxonomy=tax,
        staff_by_dept={"housekeeping": 1, "maintenance": 1},
        shift_horizon_min=240.0,
    )
    assert res["status"] == "optimal"
    assert res["precedence_pairs_enforced"] == 2
    df = res["schedule_df"]
    assert len(df) == 4

    # Check precedence on EVERY dual-label room: housekeeping start >= maintenance end
    for tid in ("T-304", "T-215"):
        m_row = df[(df["ticket_id"] == tid) & (df["department"] == "maintenance")].iloc[0]
        h_row = df[(df["ticket_id"] == tid) & (df["department"] == "housekeeping")].iloc[0]
        assert h_row["start_min"] >= m_row["end_min"] - 1e-3

    # Check non-overlap + travel buffer (5 min) on single maintenance agent
    m_tasks = df[df["department"] == "maintenance"].sort_values("start_min")
    assert m_tasks.iloc[1]["start_min"] >= m_tasks.iloc[0]["end_min"] + 5.0 - 1e-3

    # Compare against uncoordinated FIFO baseline (which suffers precedence collision on T-304)
    fifo = dispatch_fifo_baseline(
        tickets=tickets,
        taxonomy=tax,
        staff_by_dept={"housekeeping": 1, "maintenance": 1},
    )
    assert fifo["precedence_collisions"] >= 1
