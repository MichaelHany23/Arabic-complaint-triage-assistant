"""OR Module 1: Cost-sensitive selective triage, LP escalation allocation, and Hybrid Cascade."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from sklearn.metrics import f1_score

from nuzul.config import TaxonomyConfig


def compute_bayes_thresholds(taxonomy: TaxonomyConfig) -> dict[str, float]:
    """Closed-form Bayes-optimal threshold tau*_k = C_FP / (C_FN + C_FP) per department."""
    return {
        cat.slug: round(cat.fp_cost / (cat.fn_cost + cat.fp_cost), 4)
        for cat in taxonomy.categories
    }


def evaluate_ticket_triage(
    probabilities: dict[str, float],
    taxonomy: TaxonomyConfig,
    review_cost_override: float | None = None,
) -> dict[str, Any]:
    """Evaluate per-department Bayes risk and selective human/LLM escalation verdict."""
    thresholds = compute_bayes_thresholds(taxonomy)
    esc_cost = (
        float(review_cost_override)
        if review_cost_override is not None
        else taxonomy.human_review_cost
    )

    per_category: list[dict[str, Any]] = []
    auto_routed_slugs: list[str] = []
    naive_routed_slugs: list[str] = []
    total_auto_risk = 0.0

    for cat in taxonomy.categories:
        p_k = float(probabilities.get(cat.slug, 0.0))
        tau_k = thresholds[cat.slug]
        auto_fire = p_k >= tau_k
        naive_fire = p_k >= 0.50

        # Expected misrouting cost under the optimal binary action:
        # If dispatched -> (1 - p_k) * C_FP; if not dispatched -> p_k * C_FN
        risk_k = (1.0 - p_k) * cat.fp_cost if auto_fire else p_k * cat.fn_cost
        total_auto_risk += risk_k

        if auto_fire:
            auto_routed_slugs.append(cat.slug)
        if naive_fire:
            naive_routed_slugs.append(cat.slug)

        per_category.append(
            {
                "slug": cat.slug,
                "name_en": cat.name_en,
                "name_ar": cat.name_ar,
                "dispatchable": cat.dispatchable,
                "probability": round(p_k, 4),
                "bayes_threshold": tau_k,
                "auto_active": auto_fire,
                "naive_active": naive_fire,
                "expected_risk": round(risk_k, 3),
            }
        )

    net_escalation_gain = total_auto_risk - esc_cost
    should_escalate = net_escalation_gain > 0.0

    if should_escalate:
        verdict = "escalate_review"
    elif not auto_routed_slugs:
        verdict = "no_actionable_issue"
    else:
        verdict = "auto_dispatch"

    return {
        "verdict": verdict,
        "should_escalate": should_escalate,
        "auto_routed_slugs": auto_routed_slugs,
        "naive_routed_slugs": naive_routed_slugs,
        "dispatchable_routed_slugs": [
            s for s in auto_routed_slugs if taxonomy.by_slug[s].dispatchable
        ],
        "total_auto_risk": round(total_auto_risk, 3),
        "escalation_cost": round(esc_cost, 3),
        "net_escalation_savings": round(max(0.0, net_escalation_gain), 3),
        "per_category": per_category,
    }


def solve_batch_selective_escalation(
    y_prob: np.ndarray,
    taxonomy: TaxonomyConfig,
    budget_fraction: float = 0.20,
    escalation_cost: float | None = None,
) -> dict[str, Any]:
    """Solve exact HiGHS Linear Program allocating human/LLM review capacity across N tickets.

    Decision variable z_i in [0, 1] indicates escalating ticket i.
    Minimizes sum_i [ (1 - z_i) * R_auto(i) + z_i * C_esc ]
    subject to sum_i z_i <= floor(budget_fraction * N).
    """
    probs = np.asarray(y_prob, dtype=np.float64)
    n_tickets = probs.shape[0]
    c_esc = float(escalation_cost) if escalation_cost is not None else taxonomy.human_review_cost

    fn_vec = np.asarray([c.fn_cost for c in taxonomy.categories], dtype=np.float64)
    fp_vec = np.asarray([c.fp_cost for c in taxonomy.categories], dtype=np.float64)

    # Ticket auto-triage risk R_i = sum_k min(p_ik * FN_k, (1 - p_ik) * FP_k)
    risk_matrix = np.minimum(probs * fn_vec[None, :], (1.0 - probs) * fp_vec[None, :])
    ticket_risks = risk_matrix.sum(axis=1)

    max_escalations = int(np.floor(np.clip(budget_fraction, 0.0, 1.0) * n_tickets))
    if max_escalations == 0 or n_tickets == 0:
        z_sol = np.zeros(n_tickets, dtype=np.int32)
    else:
        # Objective coefficient for z_i is (C_esc - R_i)
        c_obj = c_esc - ticket_risks
        a_ub = np.ones((1, n_tickets), dtype=np.float64)
        b_ub = np.array([float(max_escalations)], dtype=np.float64)
        res = linprog(
            c=c_obj,
            A_ub=a_ub,
            b_ub=b_ub,
            bounds=[(0.0, 1.0)] * n_tickets,
            method="highs",
        )
        if not res.success:
            raise RuntimeError(f"HiGHS selective escalation LP failed: {res.message}")
        # Constraint matrix is totally unimodular -> extreme point is integral
        z_sol = (res.x >= 0.5).astype(np.int32)

    expected_total_cost = float(np.sum((1 - z_sol) * ticket_risks + z_sol * c_esc))
    unoptimized_auto_cost = float(np.sum(ticket_risks))

    return {
        "escalated_mask": z_sol.astype(bool),
        "escalated_count": int(z_sol.sum()),
        "escalation_rate": float(z_sol.mean()) if n_tickets else 0.0,
        "ticket_risks": ticket_risks,
        "expected_total_cost": round(expected_total_cost, 3),
        "pure_auto_expected_cost": round(unoptimized_auto_cost, 3),
        "expected_cost_reduction": round(unoptimized_auto_cost - expected_total_cost, 3),
    }


def compute_hybrid_cascade_pareto(
    y_true: np.ndarray,
    encoder_prob: np.ndarray,
    arbiter_prob: np.ndarray,
    taxonomy: TaxonomyConfig,
    arbiter_usd_per_1k: float = 0.90,
    budgets: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.75, 1.0),
) -> pd.DataFrame:
    """Trace the AI + OR Hybrid Cascade Pareto curve from 0% LLM calls to 100% LLM calls."""
    yt = np.asarray(y_true, dtype=np.int32)
    p_enc = np.asarray(encoder_prob, dtype=np.float64)
    p_arb = np.asarray(arbiter_prob, dtype=np.float64)

    fn_vec = np.asarray([c.fn_cost for c in taxonomy.categories], dtype=np.float64)
    fp_vec = np.asarray([c.fp_cost for c in taxonomy.categories], dtype=np.float64)
    tau_vec = fp_vec / (fn_vec + fp_vec)

    # Rank tickets by encoder expected Bayes risk descending
    enc_risks = np.minimum(p_enc * fn_vec[None, :], (1.0 - p_enc) * fp_vec[None, :]).sum(axis=1)
    order = np.argsort(-enc_risks)
    n = len(yt)

    rows: list[dict[str, float]] = []
    for b in budgets:
        k_esc = int(round(b * n))
        esc_mask = np.zeros(n, dtype=bool)
        if k_esc > 0:
            esc_mask[order[:k_esc]] = True

        blended_prob = np.where(esc_mask[:, None], p_arb, p_enc)
        preds_bayes = (blended_prob >= tau_vec[None, :]).astype(np.int32)
        preds_f1 = (blended_prob >= 0.50).astype(np.int32)

        # Realized asymmetric misrouting loss on ground truth yt
        fn_indicator = (yt == 1) & (preds_bayes == 0)
        fp_indicator = (yt == 0) & (preds_bayes == 1)
        realized_loss = (
            fn_indicator * fn_vec[None, :] + fp_indicator * fp_vec[None, :]
        ).sum() / max(n, 1)

        actual_rate = float(esc_mask.mean()) if n else 0.0
        rows.append(
            {
                "escalation_pct": round(actual_rate * 100.0, 1),
                "macro_f1": round(
                    float(f1_score(yt, preds_f1, average="macro", zero_division=0)), 4
                ),
                "api_usd_per_1k": round(actual_rate * arbiter_usd_per_1k, 4),
                "realized_misrouting_cost_per_ticket": round(float(realized_loss), 3),
            }
        )

    return pd.DataFrame(rows)
