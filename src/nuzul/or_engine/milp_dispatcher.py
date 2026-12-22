"""OR Module 2: HiGHS Mixed-Integer Linear Programming (MILP) Multi-Team Shift Dispatcher.

Schedules active hospitality work orders across per-department shift staff to minimize
probability-weighted SLA tardiness and overflow backlog while enforcing:
1. Single-agent non-overlapping task execution with inter-room travel buffers.
2. Cross-department room precedence (e.g., Engineering finishes fixing AC/plumbing leaks
   BEFORE Housekeeping starts room cleaning on the same room).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from nuzul.config import TaxonomyConfig
from nuzul.or_engine.selective_triage import compute_bayes_thresholds


@dataclass(frozen=True)
class ShiftTicket:
    ticket_id: str
    room: str
    urgency: str  # "critical" | "standard" | "digest"
    probabilities: dict[str, float]
    arrival_min: float = 0.0


@dataclass(frozen=True)
class _TaskNode:
    task_idx: int
    ticket_id: str
    room: str
    dept_slug: str
    dept_name_en: str
    urgency: str
    prob: float
    arrival_min: float
    duration_min: float
    sla_deadline_min: float
    tardiness_weight: float
    overflow_penalty: float
    staff_count: int


def _extract_active_tasks(
    tickets: list[ShiftTicket],
    taxonomy: TaxonomyConfig,
    staff_by_dept: dict[str, int] | None = None,
    use_bayes_threshold: bool = True,
) -> list[_TaskNode]:
    thresholds = compute_bayes_thresholds(taxonomy)
    tasks: list[_TaskNode] = []

    for t in tickets:
        is_crit = t.urgency == "critical"
        for cat in taxonomy.dispatchable_categories:
            p_val = float(t.probabilities.get(cat.slug, 0.0))
            cutoff = thresholds[cat.slug] if use_bayes_threshold else 0.50
            if p_val < cutoff:
                continue
            sla_window = float(cat.sla_critical_min if is_crit else cat.sla_standard_min)
            staff_n = (
                int(staff_by_dept[cat.slug])
                if staff_by_dept and cat.slug in staff_by_dept
                else cat.default_shift_staff
            )
            tasks.append(
                _TaskNode(
                    task_idx=len(tasks),
                    ticket_id=t.ticket_id,
                    room=t.room,
                    dept_slug=cat.slug,
                    dept_name_en=cat.name_en,
                    urgency=t.urgency,
                    prob=max(0.15, p_val),
                    arrival_min=float(t.arrival_min),
                    duration_min=float(cat.service_duration_min),
                    sla_deadline_min=float(t.arrival_min) + sla_window,
                    tardiness_weight=3.0 if is_crit else 1.0,
                    overflow_penalty=float(cat.overflow_penalty),
                    staff_count=max(1, staff_n),
                )
            )
    return tasks


def solve_shift_dispatch_milp(
    tickets: list[ShiftTicket],
    taxonomy: TaxonomyConfig,
    staff_by_dept: dict[str, int] | None = None,
    shift_horizon_min: float = 240.0,
    use_bayes_threshold: bool = True,
    time_limit_sec: float = 3.0,
) -> dict[str, Any]:
    """Formulate and solve the multi-team shift dispatch & precedence MILP with HiGHS."""
    t0 = time.perf_counter()
    tasks = _extract_active_tasks(
        tickets,
        taxonomy=taxonomy,
        staff_by_dept=staff_by_dept,
        use_bayes_threshold=use_bayes_threshold,
    )

    if not tasks:
        return {
            "status": "optimal_empty",
            "solve_ms": (time.perf_counter() - t0) * 1000.0,
            "schedule_df": pd.DataFrame(),
            "total_sla_tardiness_min": 0.0,
            "sla_breach_count": 0,
            "overflow_count": 0,
            "precedence_pairs_enforced": 0,
            "objective_value": 0.0,
        }

    travel_buf = float(taxonomy.travel_buffer_minutes)
    max_dur = max(tk.duration_min for tk in tasks)
    big_m = shift_horizon_min + max_dur + travel_buf + 60.0

    # Index variable layout
    var_lb: list[float] = []
    var_ub: list[float] = []
    var_integrality: list[int] = []  # 1 = binary/integer, 0 = continuous
    obj_c: list[float] = []

    x_idx: dict[tuple[int, int], int] = {}
    u_idx: dict[int, int] = {}
    t_idx: dict[int, int] = {}
    l_idx: dict[int, int] = {}
    o_idx: dict[tuple[int, int], int] = {}

    def _add_var(lb: float, ub: float, is_int: bool, cost: float) -> int:
        vid = len(obj_c)
        var_lb.append(lb)
        var_ub.append(ub)
        var_integrality.append(1 if is_int else 0)
        obj_c.append(cost)
        return vid

    for tk in tasks:
        a = tk.task_idx
        for s in range(tk.staff_count):
            # Tiny symmetry-breaking agent preference (0.0001 * s) keeps schedules crisp
            x_idx[(a, s)] = _add_var(0.0, 1.0, True, 0.0005 * s)
        u_idx[a] = _add_var(0.0, 1.0, True, tk.prob * tk.overflow_penalty)
        t_idx[a] = _add_var(tk.arrival_min, shift_horizon_min, False, tk.prob * 0.01)
        l_idx[a] = _add_var(0.0, shift_horizon_min * 2.0, False, tk.prob * tk.tardiness_weight)

    # Group tasks by department for disjunctive sequencing variables o_{a, b}
    by_dept: dict[str, list[_TaskNode]] = {}
    for tk in tasks:
        by_dept.setdefault(tk.dept_slug, []).append(tk)

    for dept_tasks in by_dept.values():
        for i_pos in range(len(dept_tasks)):
            for j_pos in range(i_pos + 1, len(dept_tasks)):
                a = dept_tasks[i_pos].task_idx
                b = dept_tasks[j_pos].task_idx
                o_idx[(a, b)] = _add_var(0.0, 1.0, True, 0.0)

    n_vars = len(obj_c)
    rows_cols: list[tuple[dict[int, float], float, float]] = []

    def _add_row(coeffs: dict[int, float], lb: float, ub: float) -> None:
        rows_cols.append((coeffs, lb, ub))

    # 1. Assignment / overflow conservation + horizon + SLA tardiness
    for tk in tasks:
        a = tk.task_idx
        assign_map = {x_idx[(a, s)]: 1.0 for s in range(tk.staff_count)}
        assign_map[u_idx[a]] = 1.0
        _add_row(assign_map, 1.0, 1.0)

        # t_a - M * u_a <= H - d_a
        _add_row({t_idx[a]: 1.0, u_idx[a]: -big_m}, -np.inf, shift_horizon_min - tk.duration_min)

        # t_a - L_a - M * u_a <= T_a - d_a
        _add_row(
            {t_idx[a]: 1.0, l_idx[a]: -1.0, u_idx[a]: -big_m},
            -np.inf,
            tk.sla_deadline_min - tk.duration_min,
        )

    # 2. Disjunctive non-overlapping schedule on identical staff members s
    for dept_tasks in by_dept.values():
        if len(dept_tasks) < 2:
            continue
        staff_n = dept_tasks[0].staff_count
        for i_pos in range(len(dept_tasks)):
            tk_a = dept_tasks[i_pos]
            a = tk_a.task_idx
            for j_pos in range(i_pos + 1, len(dept_tasks)):
                tk_b = dept_tasks[j_pos]
                b = tk_b.task_idx
                o_ab = o_idx[(a, b)]
                for s in range(staff_n):
                    # If x_{a,s}=1, x_{b,s}=1, o_{a,b}=1 => t_b >= t_a + d_a + buf
                    # t_a - t_b + M*x_{a,s} + M*x_{b,s} + M*o_{a,b} <= 3M - d_a - buf
                    _add_row(
                        {
                            t_idx[a]: 1.0,
                            t_idx[b]: -1.0,
                            x_idx[(a, s)]: big_m,
                            x_idx[(b, s)]: big_m,
                            o_ab: big_m,
                        },
                        -np.inf,
                        3.0 * big_m - tk_a.duration_min - travel_buf,
                    )
                    # If x_{a,s}=1, x_{b,s}=1, o_{a,b}=0 => t_a >= t_b + d_b + buf
                    # t_b - t_a + M*x_{a,s} + M*x_{b,s} - M*o_{a,b} <= 2M - d_b - buf
                    _add_row(
                        {
                            t_idx[b]: 1.0,
                            t_idx[a]: -1.0,
                            x_idx[(a, s)]: big_m,
                            x_idx[(b, s)]: big_m,
                            o_ab: -big_m,
                        },
                        -np.inf,
                        2.0 * big_m - tk_b.duration_min - travel_buf,
                    )

    # 3. Cross-department room precedence constraints (e.g., maintenance -> housekeeping)
    by_ticket_dept = {(tk.ticket_id, tk.dept_slug): tk for tk in tasks}
    precedence_count = 0
    ticket_ids = {tk.ticket_id for tk in tasks}
    for tid in ticket_ids:
        for rule in taxonomy.precedence_rules:
            pred_tk = by_ticket_dept.get((tid, rule.predecessor))
            succ_tk = by_ticket_dept.get((tid, rule.successor))
            if pred_tk is not None and succ_tk is not None:
                # t_succ >= t_pred + d_pred - M*(u_pred + u_succ)
                # t_pred - t_succ - M*u_pred - M*u_succ <= -d_pred
                _add_row(
                    {
                        t_idx[pred_tk.task_idx]: 1.0,
                        t_idx[succ_tk.task_idx]: -1.0,
                        u_idx[pred_tk.task_idx]: -big_m,
                        u_idx[succ_tk.task_idx]: -big_m,
                    },
                    -np.inf,
                    -pred_tk.duration_min,
                )
                precedence_count += 1

    n_cons = len(rows_cols)
    mat = lil_matrix((n_cons, n_vars), dtype=np.float64)
    con_lb = np.empty(n_cons, dtype=np.float64)
    con_ub = np.empty(n_cons, dtype=np.float64)
    for r_i, (cmap, r_lb, r_ub) in enumerate(rows_cols):
        for c_i, val in cmap.items():
            mat[r_i, c_i] = val
        con_lb[r_i] = r_lb
        con_ub[r_i] = r_ub

    res = milp(
        c=np.asarray(obj_c, dtype=np.float64),
        integrality=np.asarray(var_integrality, dtype=np.int32),
        bounds=Bounds(np.asarray(var_lb), np.asarray(var_ub)),
        constraints=LinearConstraint(mat.tocsc(), con_lb, con_ub),
        options={"time_limit": time_limit_sec, "mip_rel_gap": 0.01},
    )
    solve_ms = (time.perf_counter() - t0) * 1000.0

    if res.x is None:
        raise RuntimeError(f"HiGHS MILP shift solver failed to find solution: {res.message}")

    sol = res.x
    records: list[dict[str, Any]] = []
    total_tardiness = 0.0
    breach_count = 0
    overflow_count = 0

    for tk in tasks:
        a = tk.task_idx
        is_overflow = sol[u_idx[a]] >= 0.5
        if is_overflow:
            overflow_count += 1
            records.append(
                {
                    "ticket_id": tk.ticket_id,
                    "room": tk.room,
                    "department": tk.dept_slug,
                    "department_name": tk.dept_name_en,
                    "staff_agent": "OVERFLOW",
                    "urgency": tk.urgency,
                    "probability": round(tk.prob, 3),
                    "start_min": shift_horizon_min,
                    "end_min": shift_horizon_min,
                    "sla_deadline_min": tk.sla_deadline_min,
                    "sla_tardiness_min": 0.0,
                    "status": "Overflow backlog",
                }
            )
            continue

        chosen_s = max(range(tk.staff_count), key=lambda s: sol[x_idx[(a, s)]])
        st_min = float(sol[t_idx[a]])
        en_min = st_min + tk.duration_min
        tard = max(0.0, en_min - tk.sla_deadline_min)
        total_tardiness += tard
        if tard > 1e-4:
            breach_count += 1

        records.append(
            {
                "ticket_id": tk.ticket_id,
                "room": tk.room,
                "department": tk.dept_slug,
                "department_name": tk.dept_name_en,
                "staff_agent": f"{tk.dept_slug[:5].upper()}-{chosen_s + 1}",
                "urgency": tk.urgency,
                "probability": round(tk.prob, 3),
                "start_min": round(st_min, 1),
                "end_min": round(en_min, 1),
                "sla_deadline_min": round(tk.sla_deadline_min, 1),
                "sla_tardiness_min": round(tard, 1),
                "status": "SLA breached" if tard > 1e-4 else "On time",
            }
        )

    sched_df = pd.DataFrame(records).sort_values(["start_min", "department"]).reset_index(drop=True)
    return {
        "status": "optimal" if res.status == 0 else f"status_{res.status}",
        "solve_ms": round(solve_ms, 2),
        "schedule_df": sched_df,
        "total_sla_tardiness_min": round(total_tardiness, 1),
        "sla_breach_count": breach_count,
        "overflow_count": overflow_count,
        "precedence_pairs_enforced": precedence_count,
        "objective_value": round(float(res.fun), 3),
    }


def dispatch_fifo_baseline(
    tickets: list[ShiftTicket],
    taxonomy: TaxonomyConfig,
    staff_by_dept: dict[str, int] | None = None,
    shift_horizon_min: float = 240.0,
) -> dict[str, Any]:
    """Uncoordinated FIFO baseline (standard manual WhatsApp-group hotel routing).

    Processes tickets strictly in arrival/ID order on naive 0.50 cutoffs without urgency
    jumping or cross-department room precedence. Logs rework collisions when Housekeeping
    starts before Maintenance finishes on the same room.
    """
    tasks = _extract_active_tasks(
        tickets,
        taxonomy=taxonomy,
        staff_by_dept=staff_by_dept,
        use_bayes_threshold=False,
    )
    if not tasks:
        return {
            "schedule_df": pd.DataFrame(),
            "total_sla_tardiness_min": 0.0,
            "sla_breach_count": 0,
            "overflow_count": 0,
            "precedence_collisions": 0,
        }

    travel_buf = float(taxonomy.travel_buffer_minutes)
    # Track earliest available minute per (dept_slug, staff_idx)
    agent_free_at: dict[tuple[str, int], float] = {}
    for tk in tasks:
        for s in range(tk.staff_count):
            agent_free_at.setdefault((tk.dept_slug, s), 0.0)

    # Sort strictly FIFO by arrival_min then task_idx
    ordered = sorted(tasks, key=lambda tk: (tk.arrival_min, tk.task_idx))
    records: list[dict[str, Any]] = []
    task_times: dict[tuple[str, str], tuple[float, float]] = {}
    total_tard = 0.0
    breach_count = 0
    overflow_count = 0

    for tk in ordered:
        best_s = min(range(tk.staff_count), key=lambda s: agent_free_at[(tk.dept_slug, s)])
        avail = agent_free_at[(tk.dept_slug, best_s)]
        start_t = max(tk.arrival_min, avail)
        end_t = start_t + tk.duration_min
        if end_t > shift_horizon_min:
            overflow_count += 1
            continue
        agent_free_at[(tk.dept_slug, best_s)] = end_t + travel_buf
        tard = max(0.0, end_t - tk.sla_deadline_min)
        total_tard += tard
        if tard > 1e-4:
            breach_count += 1
        task_times[(tk.ticket_id, tk.dept_slug)] = (start_t, end_t)
        records.append(
            {
                "ticket_id": tk.ticket_id,
                "room": tk.room,
                "department": tk.dept_slug,
                "staff_agent": f"{tk.dept_slug[:5].upper()}-{best_s + 1}",
                "urgency": tk.urgency,
                "start_min": round(start_t, 1),
                "end_min": round(end_t, 1),
                "sla_deadline_min": round(tk.sla_deadline_min, 1),
                "sla_tardiness_min": round(tard, 1),
            }
        )

    collisions = 0
    tids = {tk.ticket_id for tk in tasks}
    for tid in tids:
        for rule in taxonomy.precedence_rules:
            pred = task_times.get((tid, rule.predecessor))
            succ = task_times.get((tid, rule.successor))
            if pred is not None and succ is not None and succ[0] < pred[1] - 1e-4:
                collisions += 1
                # Rework penalty: housekeeping has to re-visit (~25 extra SLA delay mins)
                total_tard += 25.0

    return {
        "schedule_df": pd.DataFrame(records),
        "total_sla_tardiness_min": round(total_tard, 1),
        "sla_breach_count": breach_count,
        "overflow_count": overflow_count,
        "precedence_collisions": collisions,
    }


def simulate_shifts_and_regret(
    y_true: np.ndarray,
    model_probs_by_name: dict[str, np.ndarray],
    urgencies: list[str],
    taxonomy: TaxonomyConfig,
    n_shifts: int = 40,
    tickets_per_shift: int = 14,
    seed: int = 42,
) -> pd.DataFrame:
    """Monte Carlo Predict-Then-Optimize Shift Evaluation across contender ML models.

    Samples ``n_shifts`` 4-hour shifts, schedules floor teams via HiGHS MILP from each
    model's predicted probabilities, and evaluates realized operational cost (true SLA
    tardiness + missed true tasks FN penalty + unnecessary dispatch FP cost) relative
    to the Perfect-Information Ground-Truth Oracle MILP.
    """
    rng = np.random.default_rng(seed)
    yt = np.asarray(y_true, dtype=np.int32)
    n_pool = len(yt)
    slugs = taxonomy.slugs
    disp_cats = taxonomy.dispatchable_categories

    # Oracle probability matrix: 0.99 for true labels, 0.01 otherwise
    oracle_prob = np.where(yt == 1, 0.99, 0.01)
    all_contenders = {"Oracle (Perfect Info)": oracle_prob, **model_probs_by_name}

    shift_batches: list[tuple[np.ndarray, np.ndarray]] = []
    for _ in range(n_shifts):
        idxs = rng.choice(n_pool, size=min(tickets_per_shift, n_pool), replace=True)
        arrivals = np.sort(rng.uniform(0.0, 110.0, size=len(idxs))).round(1)
        shift_batches.append((idxs, arrivals))

    oracle_costs: list[float] = []
    per_model_costs: dict[str, list[float]] = {name: [] for name in all_contenders}
    per_model_tardiness: dict[str, list[float]] = {name: [] for name in all_contenders}

    for shift_i, (idxs, arrivals) in enumerate(shift_batches):
        for name, prob_mat in all_contenders.items():
            shift_tickets = [
                ShiftTicket(
                    ticket_id=f"S{shift_i:02d}-T{pos + 1:02d}",
                    room=f"{200 + pos}",
                    urgency=urgencies[int(pool_i)],
                    probabilities={
                        slugs[k]: float(prob_mat[int(pool_i), k]) for k in range(len(slugs))
                    },
                    arrival_min=float(arrivals[pos]),
                )
                for pos, pool_i in enumerate(idxs)
            ]

            sol = solve_shift_dispatch_milp(
                shift_tickets,
                taxonomy=taxonomy,
                shift_horizon_min=240.0,
                use_bayes_threshold=True,
                time_limit_sec=0.25,
            )
            sched = sol["schedule_df"]
            dispatched_map: dict[tuple[str, str], float] = {}
            if not sched.empty:
                for _, row in sched.iterrows():
                    if row["staff_agent"] != "OVERFLOW":
                        dispatched_map[(str(row["ticket_id"]), str(row["department"]))] = float(
                            row["sla_tardiness_min"]
                        )

            # Evaluate schedule against ground-truth yt
            realized_cost = 0.0
            realized_tard = 0.0
            for pos, pool_i in enumerate(idxs):
                tid = f"S{shift_i:02d}-T{pos + 1:02d}"
                w_urg = 3.0 if urgencies[int(pool_i)] == "critical" else 1.0
                for cat in disp_cats:
                    k_idx = slugs.index(cat.slug)
                    true_needed = yt[int(pool_i), k_idx] == 1
                    was_dispatched = (tid, cat.slug) in dispatched_map
                    if true_needed and was_dispatched:
                        tard = dispatched_map[(tid, cat.slug)]
                        realized_tard += tard
                        realized_cost += w_urg * tard
                    elif true_needed and not was_dispatched:
                        realized_cost += cat.fn_cost
                    elif (not true_needed) and was_dispatched:
                        realized_cost += cat.fp_cost

            per_model_costs[name].append(realized_cost)
            per_model_tardiness[name].append(realized_tard)
            if name == "Oracle (Perfect Info)":
                oracle_costs.append(realized_cost)

    oracle_arr = np.asarray(oracle_costs, dtype=np.float64)
    summary_rows: list[dict[str, Any]] = []
    for name in all_contenders:
        c_arr = np.asarray(per_model_costs[name], dtype=np.float64)
        t_arr = np.asarray(per_model_tardiness[name], dtype=np.float64)
        regret_arr = np.maximum(0.0, c_arr - oracle_arr)
        summary_rows.append(
            {
                "Model": name,
                "Mean shift cost": round(float(c_arr.mean()), 2),
                "Mean SLA tardiness (min/shift)": round(float(t_arr.mean()), 2),
                "Downstream OR regret / shift": round(float(regret_arr.mean()), 2),
            }
        )

    return pd.DataFrame(summary_rows)
