# Define the model comparison
Label: wayfinder:grilling
Parent: ../map.md
Status: closed
Assignee: Antigravity
Blocked by: 02, 03, 05

## Question

Which contenders and baseline are compared, on which metrics, how is cost measured when everything used is free, and what result counts as a finding?

Also decide whether the project will ever be commercial, which rules MARBERTv2 in or out.

## Resolution

- **Commercial Positioning & Licensing:** Branded as **Nuzul AI (نُزُل)**, a commercial-ready B2B MENA Hospitality SaaS architecture. Production stack uses **Apache-2.0 `CAMeLBERT-Mix`** + **MIT `HiGHS` MILP solver**. **`MARBERTv2`** (research-only) is included strictly in the offline benchmark ablation to quantify whether dialect-heavy research pretraining outperforms Apache-2.0 weights.
- **6 Contenders on the 450-item Blind Gold Test Set:**
  1. `TF-IDF (char 3-5 + word 1-2) + Calibrated OvR Logistic Regression` (floor baseline)
  2. `CAMeLBERT-Mix` (FP16 fine-tune on local RTX 5070 Laptop 8GB + temperature scaling; 3 seeds)
  3. `MARBERTv2` (offline research upper-bound fine-tune; 3 seeds)
  4. `Cloud Frontier LLM`: `Gemini 3.5 Flash-Lite` (zero-shot & 5-shot JSON) + `Groq` zero-retention reference
  5. `Local 8GB Quantized LLM`: `Gemma 4 E4B` / `ALLaM-7B-Instruct` (Q4 via Ollama / `llama.cpp`)
  6. `Nuzul Hybrid Cascade (AI + OR)`: `CAMeLBERT-Mix` auto-routes low-risk items; OR selective triage gate escalates top-$q\%$ expected-regret items to LLM.
- **Metrics Triad:**
  1. *ML & Calibration:* Macro-F1 (headline, 95% bootstrap CI), Micro-F1, Per-Team F1, Exact-Match, Expected Calibration Error (ECE).
  2. *Economics & Speed:* Measured input/output/thinking tokens priced at dated **post-2027-01-01 USD list price per 1,000 tickets**, plus p50/p95 latency (local RTX 5070 GPU, ONNX CPU, and hosted API reported separately).
  3. *Operations Research Downstream Regret:* **Predict-Then-Optimize Expected Dispatch Regret** (excess SLA breach minutes & wasted dispatch cost per 4-hour shift when model probabilities drive the HiGHS MILP dispatcher vs. ground-truth oracle).
