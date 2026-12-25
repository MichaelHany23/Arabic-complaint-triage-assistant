"""Generate publication-grade Nuzul AI portfolio charts (Pareto, OR Regret, MILP Gantt)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nuzul.config import REPO_ROOT, load_synthetic_presets, load_taxonomy
from nuzul.models.tfidf_baseline import build_synthetic_demo_router
from nuzul.or_engine.milp_dispatcher import ShiftTicket, solve_shift_dispatch_milp

BG_SAND = "#FAF7F2"
INK_DARK = "#0F172A"
BRASS = "#9A6718"
TEAL = "#0F766E"
BLUE = "#1D4ED8"
CRIMSON = "#B91C1C"
VIOLET = "#6D28D9"
SLATE = "#64748B"


def _apply_brand_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_SAND,
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#DED6C8",
            "axes.labelcolor": INK_DARK,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "text.color": INK_DARK,
            "font.family": "DejaVu Sans",
            "axes.grid": True,
            "grid.color": "#E6DFD2",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
        }
    )


def main() -> None:
    _apply_brand_style()
    out_dir = REPO_ROOT / "docs" / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)

    bench = json.loads((REPO_ROOT / "data" / "real_benchmark_results.json").read_text(encoding="utf-8"))
    pareto_df = pd.DataFrame(bench["hybrid_cascade_pareto"])
    regret_df = pd.DataFrame(bench["or_shift_regret"])

    # 1. Hybrid Cascade Pareto + OR Shift Regret side-by-side Executive Visual
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=200)
    fig.suptitle(
        "Nuzul AI — Predict-Then-Optimize Empirical Results (RTX 5070 · 50 Human HARD Reviews)",
        fontsize=13,
        fontweight="bold",
        color=INK_DARK,
        y=0.98,
    )

    # Left panel: Hybrid Cascade Pareto Frontier
    ax1.plot(
        pareto_df["api_usd_per_1k"],
        pareto_df["realized_misrouting_cost_per_ticket"],
        color=BRASS,
        linewidth=2.6,
        marker="o",
        markersize=7,
        markerfacecolor="#FFFFFF",
        markeredgewidth=2.2,
    )
    row20 = pareto_df.loc[pareto_df["escalation_pct"].sub(20.0).abs().idxmin()]
    ax1.scatter(
        [row20["api_usd_per_1k"]],
        [row20["realized_misrouting_cost_per_ticket"]],
        color=TEAL,
        s=140,
        zorder=5,
        label="20% OR Gate ($0.18/1K, -80% LLM calls)",
    )
    ax1.annotate(
        "20% OR Cascade\n($0.18 / 1K tickets)",
        xy=(row20["api_usd_per_1k"], row20["realized_misrouting_cost_per_ticket"]),
        xytext=(row20["api_usd_per_1k"] + 0.14, row20["realized_misrouting_cost_per_ticket"] + 0.6),
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.6},
        fontsize=9.5,
        fontweight="bold",
        color=TEAL,
    )
    ax1.set_title("OR Hybrid Cascade Pareto Frontier", fontsize=11, fontweight="bold", pad=10)
    ax1.set_xlabel("Cloud/Arbiter Cost (USD per 1,000 tickets)")
    ax1.set_ylabel("Realized Misrouting Cost / Ticket (lower is better)")
    ax1.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#DED6C8")

    # Right panel: Predict-Then-Optimize HiGHS MILP Shift Regret
    plot_reg = regret_df[regret_df["Model"] != "Oracle (Perfect Info)"].sort_values(
        "Downstream OR regret / shift", ascending=True
    )
    colors = [
        TEAL if "Cascade" in m else (BRASS if "CAMeLBERT" in m else SLATE)
        for m in plot_reg["Model"]
    ]
    bars = ax2.barh(plot_reg["Model"], plot_reg["Downstream OR regret / shift"], color=colors, height=0.58)
    ax2.invert_yaxis()
    ax2.set_title("Downstream HiGHS MILP Shift Regret (30 Shifts)", fontsize=11, fontweight="bold", pad=10)
    ax2.set_xlabel("Expected Operational Regret / Shift vs. Oracle (lower is better)")
    for bar, val in zip(bars, plot_reg["Downstream OR regret / shift"]):
        ax2.text(
            val + 3.5,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color=INK_DARK,
        )
    ax2.set_xlim(0, float(plot_reg["Downstream OR regret / shift"].max()) * 1.16)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_dir / "predict_then_optimize_results.png", dpi=200)
    plt.close(fig)

    # 2. HiGHS MILP Shift Dispatch Gantt Chart with Room Precedence
    tax = load_taxonomy()
    router = build_synthetic_demo_router(tax)
    presets = [p for p in load_synthetic_presets() if any(s != "commercial_digest" for s in p["labels"])][:12]
    rng = np.random.default_rng(42)
    arrivals = np.sort(rng.uniform(0.0, 85.0, size=len(presets))).round(1)
    probs_mat = router.predict_proba([p["text"] for p in presets])

    tickets = [
        ShiftTicket(
            ticket_id=f"T-{i + 1:02d}",
            room=str(p["room"]),
            urgency=str(p["urgency"]),
            probabilities={slug: float(probs_mat[i, k]) for k, slug in enumerate(tax.slugs)},
            arrival_min=float(arrivals[i]),
        )
        for i, p in enumerate(presets)
    ]
    milp_res = solve_shift_dispatch_milp(
        tickets=tickets,
        taxonomy=tax,
        staff_by_dept={"housekeeping": 2, "maintenance": 2, "front_desk": 2, "food_beverage": 2, "facilities_it": 1},
        shift_horizon_min=240.0,
    )
    sched = milp_res["schedule_df"]
    active = sched[sched["staff_agent"] != "OVERFLOW"].sort_values(["staff_agent", "start_min"])

    dept_colors = {
        "housekeeping": TEAL,
        "maintenance": BRASS,
        "front_desk": BLUE,
        "food_beverage": CRIMSON,
        "facilities_it": VIOLET,
    }
    agents = sorted(active["staff_agent"].unique())
    y_map = {ag: idx for idx, ag in enumerate(agents)}

    fig2, ax = plt.subplots(figsize=(12.5, 5.2), dpi=200)
    for _, row in active.iterrows():
        y_pos = y_map[row["staff_agent"]]
        dur = float(row["end_min"]) - float(row["start_min"])
        ax.barh(
            y_pos,
            dur,
            left=float(row["start_min"]),
            height=0.58,
            color=dept_colors.get(row["department"], SLATE),
            edgecolor="#FFFFFF",
            linewidth=1.2,
        )
        ax.text(
            float(row["start_min"]) + dur / 2,
            y_pos,
            f"Rm {row['room']}",
            ha="center",
            va="center",
            color="#FFFFFF",
            fontsize=8.5,
            fontweight="bold",
        )

    ax.set_axisbelow(True)
    ax.set_yticks(range(len(agents)))
    ax.set_yticklabels(agents, fontweight="bold")
    ax.set_xlabel("Shift Timeline (Minutes from Shift Start)")
    ax.set_xlim(0, 240)
    ax.set_title(
        f"Nuzul AI — HiGHS MILP Optimal Floor Dispatch Gantt "
        f"({milp_res['precedence_pairs_enforced']} Maintenance → Housekeeping Precedence Pairs Enforced)",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=col, label=tax.by_slug[slug].name_en)
        for slug, col in dept_colors.items()
    ]
    ax.legend(handles=handles, loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#DED6C8")
    plt.tight_layout()
    fig2.savefig(out_dir / "milp_shift_gantt.png", dpi=200)
    plt.close(fig2)

    print(f"Saved charts to {out_dir}")


if __name__ == "__main__":
    main()
