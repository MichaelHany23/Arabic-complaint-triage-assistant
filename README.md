# Nuzul AI (نُزُل)
**AI & Operations Research Guest Recovery Engine for MENA Hospitality**  
*من شكوى النزيل إلى التوجيه التشغيلي الأمثل في أقل من 50 مللي ثانية*

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-9A6718.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-0F172A.svg)](pyproject.toml)
[![OR Solver: HiGHS MILP](https://img.shields.io/badge/OR_Solver-HiGHS_MILP-0F766E.svg)](src/nuzul/or_engine/milp_dispatcher.py)

> **Executive Summary:** Most NLP complaint systems stop at *"predict a label with 0.50 cutoff."* **Nuzul AI (نُزُل)** bridges **Arabic Multi-Dialect NLP** and **Operations Research (`Predict-Then-Optimize`)**: temperature-calibrated multi-label probabilities drive a **Bayes cost-sensitive selective triage gate** and a **HiGHS Mixed-Integer Linear Programming (MILP) floor dispatch scheduler** (enforcing cross-department room precedence such as *Engineering leak repair before Housekeeping room cleaning*), paired with a **deterministic policy-verified Arabic reply drafter**.

---

## Why Nuzul AI Wins (Business & Decision-Science Thesis)

Mid-to-upscale 3–5★ hotels across **Saudi Arabia, UAE, and Egypt** handle thousands of Arabic guest messages across Booking.com, Google Maps, WhatsApp concierge desks, and post-stay surveys:
1. **Multi-dialect & multi-defect reality:** One Gulf or Egyptian complaint frequently bundles **2–3 distinct operational teams** (e.g., *AC leaking water onto bedroom carpet + ignored front-desk phone calls*).
2. **Cloud LLM wrapper drawbacks:** Sending every ticket to a frontier LLM costs **\$0.90–\$3.00 per 1,000 tickets**, adds `1–3 s` cloud latency, risks guest PII leakage, occasionally hallucinates unauthorized free nights/refunds, and **still dumps an unprioritized queue onto understaffed shift teams**.
3. **The AI + OR Advantage:**
   - **Sub-25ms Apache-2.0 Arabic Encoder (`CAMeLBERT-Mix` ONNX)** handles confident single- and multi-label tickets locally at **\$0.00 marginal API spend**.
   - **OR Module 1 (Selective Triage & Hybrid Cascade LP):** Computes asymmetric Bayes decision thresholds $\tau^*_k = C^{\text{FP}}_k / (C^{\text{FN}}_k + C^{\text{FP}}_k)$ and escalates only the top-$q\%$ highest-expected-regret tickets to a Duty Manager or Cloud LLM—eliminating **~80% of API spend** while matching frontier routing quality.
   - **OR Module 2 (HiGHS MILP Shift Dispatcher):** Schedules active work orders across shift staff minimizing probability-weighted SLA tardiness while guaranteeing non-overlapping routes and **room precedence** (`maintenance` $\rightarrow$ `housekeeping`), eliminating wasted rework visits.
   - **Deterministic Hospitality Policy Verifier:** Guarantees zero unauthorized refunds, discounts, or missing department acknowledgments in drafted Arabic replies.

---

## System Architecture

```mermaid
flowchart LR
    A["Arabic Feedback (MSA / Gulf / Egyptian / Levantine)"] --> B["Hygiene Pipeline (Title-Leak Strip, PII Mask)"]
    B --> C["Multi-Label Router (CAMeLBERT-Mix + Temp Scaling)"]
    C --> D["OR Gate: Bayes Thresholds & Escalation LP"]
    D -->|"Confident Auto-Route"| E["OR HiGHS MILP Shift & Precedence Scheduler"]
    D -->|"High Expected Regret"| F["Duty Manager / LLM Arbiter"]
    F --> E
    C --> G["Modern Standard Hospitality Arabic Drafter"]
    G --> H["Deterministic Policy Verifier (Zero Refund Leak)"]
    H --> I["Nuzul AI Executive Console"]
    E --> I
```

---

## Quickstart

```bash
# 1. Install package + dev tools
pip install -e ".[dev]"

# 2. Run the pytest suite (data hygiene, OR MILP optimality & precedence, guardrails, headless Streamlit AppTest)
pytest

# 3. Launch the branded Nuzul AI Executive Console
streamlit run streamlit_app.py

# 4. Launch the fast blind/active review annotator for the 7-hour HARD labeling sprint
streamlit run tools/annotator.py
```

### Full 14-Day Benchmark CLI Workflow (Local RTX 5070 8GB)

```bash
# Step A: Place HARD unbalanced UTF-16 TSV in data/raw/unbalanced-reviews.txt (gitignored) & create hotel-disjoint splits
python scripts/prepare_hard.py --input data/raw/unbalanced-reviews.txt

# Step B: Fine-tune commercial CAMeLBERT-Mix (Apache-2.0) + export CPU ONNX, and offline MARBERTv2 ablation
pip install -e ".[ml]"
python scripts/train_encoders.py --encoder production --seed 42 --export-onnx
python scripts/train_encoders.py --encoder research_ablation --seed 42

# Step C: Run Predict-Then-Optimize benchmark (Macro-F1, ECE, USD/1K, Hybrid Cascade Pareto, OR MILP shift regret)
python scripts/run_benchmark.py
```

---

## License, Privacy & IP Hygiene

| Component | Choice | Policy & Rationale |
|---|---|---|
| **Production Encoder** | `CAMeLBERT-Mix` (`Apache-2.0`) | Commercial-safe weights exportable to CPU ONNX (`~25 ms` on Hugging Face Spaces Free CPU). |
| **Offline Research Ablation** | `MARBERTv2` (`Research-Only`) | Evaluated strictly offline in benchmark tables to test whether research-only dialect weights change downstream OR regret. |
| **OR Optimization Solver** | `HiGHS` via `scipy.optimize` (`MIT`) | Commercial-safe MILP & LP solver (`<50 ms` per 4-hour hotel shift). |
| **Public Demo LLM** | `Groq` + Verified Modular Fallback | Zero training on user prompts and no EEA/UK free-tier ban (unlike Gemini Free Tier, which is restricted to offline scrubbed benchmarks). |
| **HARD Dataset Protection** | Strictly gitignored (`data/raw/`, `data/processed/`) | HARD carries no redistribution license. Zero raw HARD reviews appear in code, tests, docs, or live presets; all 40 repo scenarios in `data/synthetic_presets.json` are purpose-written. |

---

## Repository Guide

- [triage-map/map.md](triage-map/map.md) — Locked Wayfinder specification (`01` through `09`).
- [docs/case_study.md](docs/case_study.md) — Executive & technical portfolio case study (Business Model, NLP Calibration, Operations Research formulations, and Findings).
- [configs/taxonomy.yaml](configs/taxonomy.yaml) — 6-department routing schema, SLA targets, asymmetric FN/FP costs, and room precedence rules.
- [src/nuzul/or_engine/](src/nuzul/or_engine/) — Cost-sensitive selective triage LP, Hybrid Cascade Pareto analyzer, and HiGHS MILP shift scheduler.
- [src/nuzul/replies/](src/nuzul/replies/) — Hospitality Arabic reply drafter and deterministic compensation/coverage guardrail verifier.
- [streamlit_app.py](streamlit_app.py) & [app_pages/](app_pages/) — Three-view Nuzul AI console (`Live Triage Desk`, `OR Shift Command Center`, `Benchmark Explorer`).
