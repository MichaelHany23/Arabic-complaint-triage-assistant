# Map: Nuzul AI (نُزُل) — Arabic Hospitality Triage & OR Dispatch Engine
Label: wayfinder:map

> Canonical Wayfinder tracker lives in [triage-map/map.md](triage-map/map.md). All 9 specification tickets (`01`–`09`) are **locked and closed**.

## Locked Decisions Summary

- [01 — HARD Corpus Audit](triage-map/issues/01-data.md): Unbalanced HARD (`52,849` 1–2★ + stratified 3★), strip rating-leaking prefixes, hotel-disjoint split, publish zero raw HARD text.
- [02 — 8GB GPU Arabic Encoders](triage-map/issues/02-arabic-models.md): `CAMeLBERT-Mix` (Apache-2.0 production) & `MARBERTv2` (research-only benchmark) on verified `RTX 5070 Laptop GPU (8GB)`.
- [03 — Free Arabic LLMs](triage-map/issues/03-free-llms.md): `Gemini 3.5 Flash-Lite` (offline benchmark), `Groq` (zero-retention demo & secondary), local 8GB GGUF; post-`2027-01-01` list-price economics.
- [04 — Complaint Taxonomy](triage-map/issues/04-categories.md): 6-class multi-label (`housekeeping`, `maintenance`, `front_desk`, `food_beverage`, `facilities_it`, `commercial_digest`) + urgency + `no_actionable_issue`.
- [05 — 7-Hour Labeling Protocol](triage-map/issues/05-labeling.md): `450` blind Gold Test + `1,550` Train/Val + `50` consistency overlap via hotkey annotator.
- [06 — Predict-Then-Optimize Benchmark](triage-map/issues/06-comparison.md): 6 contenders including **Nuzul Hybrid Cascade**, evaluated on Macro-F1, ECE, USD/1K tickets, latency, and OR MILP dispatch regret.
- [07 — Guarded Reply Drafter](triage-map/issues/07-replies.md): Modern Standard Hospitality Arabic + deterministic no-refund policy verifier + modular fallback.
- [08 — Branded Nuzul AI Console](triage-map/issues/08-demo.md): 3-view RTL/LTR Streamlit console with live HiGHS MILP Gantt shift scheduler, deployable on Hugging Face Spaces Free CPU.
- [09 — 14-Day Execution Plan](triage-map/issues/09-schedule.md): Day-by-day build order and cut-first scope protections.
