# Prototype the triage screen
Label: wayfinder:prototype
Parent: ../map.md
Status: closed
Assignee: Antigravity
Blocked by: 04, 07

## Question

What does someone see and do in the demo: input, predicted team, confidence, draft reply, and when a human takes over?

## Resolution

- **Branded Product Console (`app/Home.py` — Nuzul AI / نُزُل):** Bilingual RTL/LTR custom-styled Streamlit console (Arabian Midnight `#0F172A`, Warm Sandstone `#FAF7F2`, Hospitality Brass `#C6923A`, `IBM Plex Sans Arabic`).
- **Three Interactive Views:**
  1. **Live Triage & Guest Recovery Desk:** 12 synthetic multi-dialect presets + free-text input → calibrated team probability bars → **OR Cost-Sensitive Triage Verdict** (`Auto-Dispatch` vs. `Escalate to Duty Manager` when expected misrouting risk exceeds human verification cost) → human override checkboxes → guarded Arabic reply draft with live `Policy Verified` badge.
  2. **OR Shift Command Center:** Shift staffing & ticket batch controls → live **HiGHS MILP Shift Dispatch Solver** (<100ms) → interactive Plotly Gantt schedule enforcing `maintenance -> housekeeping` room precedence + FIFO vs. MILP SLA breach comparison.
  3. **Model & Economics Explorer:** Interactive Pareto curves (Macro-F1 vs. USD/1K tickets and Escalation % vs. OR Dispatch Regret).
- **Free Legal Hosting:** Hugging Face Spaces Free CPU (ONNX `CAMeLBERT-Mix` + `scipy.optimize.milp` HiGHS + Groq zero-training API with modular fallback). Zero HARD text published; zero EEA/UK Gemini Free-Tier terms violation.
