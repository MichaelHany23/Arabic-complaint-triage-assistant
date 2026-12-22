"""Operations Research engine: cost-sensitive selective triage LP and HiGHS MILP shift dispatcher."""

from nuzul.or_engine.milp_dispatcher import (
    ShiftTicket,
    dispatch_fifo_baseline,
    simulate_shifts_and_regret,
    solve_shift_dispatch_milp,
)
from nuzul.or_engine.selective_triage import (
    compute_bayes_thresholds,
    compute_hybrid_cascade_pareto,
    evaluate_ticket_triage,
    solve_batch_selective_escalation,
)

__all__ = [
    "ShiftTicket",
    "compute_bayes_thresholds",
    "compute_hybrid_cascade_pareto",
    "dispatch_fifo_baseline",
    "evaluate_ticket_triage",
    "simulate_shifts_and_regret",
    "solve_batch_selective_escalation",
    "solve_shift_dispatch_milp",
]
