# Map: Nuzul AI (نُزُل) — Arabic Hospitality Triage & OR Dispatch Engine
Label: wayfinder:map

## Destination

A build-ready spec and commercial-safe portfolio flagship (**Nuzul AI / نُزُل**) that reads multi-dialect Arabic hotel feedback, predicts calibrated multi-label department probabilities, optimizes selective escalation and shift-level floor dispatch via **Operations Research (HiGHS MILP)**, and drafts policy-verified Arabic replies. Headline evaluation compares fine-tuned Arabic encoders (`CAMeLBERT-Mix` / `MARBERTv2`), cloud/local LLMs, and an OR Hybrid Cascade across predictive F1, token economics, latency, and **Predict-Then-Optimize operational regret**.

## Notes

- 14 days of calendar time for the finished demo and executive case study.
- Free budget: verified local `NVIDIA GeForce RTX 5070 Laptop GPU (8,151 MiB VRAM)`, free API tiers, and Hugging Face Spaces Free CPU hosting.
- ~7 hours of human labeling by Michael (`450` blind Gold Test + `1,550` Train/Val + `50` intra-annotator consistency check).
- Data: HARD unbalanced locally (gitignored); 40 purpose-written multi-dialect synthetic hospitality scenarios for public repo, tests, and live demo.

## Locked Decisions

- [Check what HARD actually contains](issues/01-data.md): 52,849 negative (1–2★) + stratified 3★ slice; strip leaking titles; hotel-disjoint split; publish zero HARD review text.
- [Shortlist Arabic models for an 8GB GPU](issues/02-arabic-models.md): `CAMeLBERT-Mix` (Apache-2.0 production model) vs. `MARBERTv2` (offline research-only ablation) on verified 8GB RTX 5070 Laptop GPU.
- [Find free LLM options for Arabic](issues/03-free-llms.md): `Gemini 3.5 Flash-Lite` (offline benchmark), `Groq` (zero-training cloud reference & public demo), and local quantized 8GB LLM; report post-`2027-01-01` list prices per 1,000 tickets.
- [Set the complaint categories and teams](issues/04-categories.md): 6-class multi-label routing (`housekeeping`, `maintenance`, `front_desk`, `food_beverage`, `facilities_it`, `commercial_digest`) + 3-tier urgency + implicit `no_actionable_issue` ($\hat{y}=\mathbf{0}$).
- [Choose how reviews get labeled](issues/05-labeling.md): `450` 100%-blind Gold Test reviews + `1,550` active-assisted Train/Val reviews in custom hotkey annotator (`~7h` total), split by `Hotel name`.
- [Define the model comparison](issues/06-comparison.md): 6 contenders evaluated on Macro-F1, ECE calibration, list-price USD/1K tickets, latency, and downstream HiGHS MILP dispatch regret.
- [Decide how replies are drafted and judged](issues/07-replies.md): Modern Standard Hospitality Arabic drafter + deterministic no-refund/no-unauthorized-promise policy verifier + modular template fallback + 50-pair human rubric.
- [Prototype the triage screen](issues/08-demo.md): Branded 3-view **Nuzul AI** RTL/LTR Streamlit console (Live Triage Desk, Interactive HiGHS MILP Shift Command Center with `maintenance -> housekeeping` Gantt precedence, and Pareto Benchmark Explorer) hosted on HF Spaces CPU.
- [Cut the plan to fit two weeks](issues/09-schedule.md): 14-day schedule with pre-committed cut ladder protecting blind test integrity, OR MILP engine, policy verifier, and branded console.
