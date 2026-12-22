# Cut the plan to fit two weeks
Label: wayfinder:grilling
Parent: ../map.md
Status: closed
Assignee: Antigravity
Blocked by: 05, 06, 08

## Question

What is built in which order, what is dropped first if time runs short, and what goes into the final spec?

## Resolution

- **14-Day Build Order:**
  - **Days 1–2:** Spec lock, `nuzul-ai` package scaffold, synthetic scenarios, HARD cleaning/PII/group-split pipeline, hotkey annotator, 50-item pilot calibration.
  - **Days 3–4:** 7-hour labeling sprint (`450` blind Gold Test + `1,550` Train/Val + `50` delayed self-consistency check).
  - **Days 5–6:** TF-IDF baseline, `CAMeLBERT-Mix` & `MARBERTv2` FP16 fine-tuning on RTX 5070 Laptop (8GB), temperature scaling, ONNX export.
  - **Days 7–8:** Cached `Gemini 3.5 Flash-Lite`, `Groq`, and local 8GB quantized LLM (`Gemma 4 E4B` / `ALLaM-7B`) runs + dated token economics.
  - **Days 9–10:** OR Selective Triage Gate, Hybrid Cascade Pareto curve, HiGHS Shift Dispatch MILP, and 200-shift Monte Carlo Predict-Then-Optimize simulation.
  - **Day 11:** Guarded Arabic reply drafter, deterministic policy verifier, and 50-pair human rubric scoring.
  - **Days 12–14:** Branded Nuzul AI Streamlit console, Hugging Face Spaces CPU deployment, hero README, and executive portfolio case study (`docs/case_study.md`).
- **Cut-First Ladder:** (1) Secondary cloud LLMs → (2) Trim train set from `1,550` to `1,050` (keep `450` blind test intact) → (3) Test one local GGUF instead of two. **Never cut:** Blind test integrity, `CAMeLBERT-Mix` vs. LLM comparison, OR MILP Dispatcher + Cascade, Policy Verifier, and branded Nuzul AI Console.
