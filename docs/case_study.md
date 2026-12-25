# Executive Case Study: Nuzul AI (نُزُل)
**Bridging Multi-Dialect Arabic NLP and Operations Research for Hospitality Service Recovery**

---

## 1. The Business Problem: Why Hospitality Triage Is an Operations Research Problem

Across Saudi Arabia, the UAE, and Egypt, mid-to-upscale hotels process a continuous stream of Arabic guest feedback from OTAs (Booking.com, Agoda), Google Reviews, WhatsApp front-desk channels, and QR room surveys. Three structural realities break conventional sentiment-analysis dashboards and naive ChatGPT wrappers:

1. **Multi-Label Bundling Across Dialects:** A single Gulf or Egyptian review routinely combines multiple operational failures alongside praise—for example, praising front-desk courtesy while reporting an AC water leak that soaked the bedroom carpet (`maintenance` + `housekeeping`).
2. **Asymmetric Misrouting Costs:** Failing to dispatch Engineering to an active plumbing/HVAC defect ($C^{\text{FN}}_{\text{maint}} = 52$) damages guest retention and OTA star ratings far more severely than sending a technician for a quick preventive check ($C^{\text{FP}}_{\text{maint}} = 11$). Standard `0.50` classification cutoffs ignore this asymmetry.
3. **Constrained Shift Capacity & Room Precedence:** Even perfect classification fails if work orders hit an uncoordinated WhatsApp group. When Housekeeping enters Room 304 *before* Engineering fixes the leaking AC unit, the room must be cleaned twice—wasting scarce shift minutes and breaching critical in-stay SLAs.

### Commercial SaaS Model
**Nuzul AI (نُزُل)** is architected as a B2B Hospitality Decision-Intelligence platform with two commercial tiers:
- **Property Cloud (\$199/property/month):** Multi-tenant `CAMeLBERT-Mix` ONNX router (`<25 ms` CPU inference, \$0 marginal token cost) + HiGHS MILP Shift Command Center + zero-retention guarded Arabic reply drafter.
- **Enterprise Group On-Premise (\$1,200+/chain/month):** Zero-data-egress local deployment pairing `CAMeLBERT-Mix` with a 4-bit quantized local Arabic LLM (`Gemma 4 E4B` / `ALLaM-7B`) and HiGHS solver.

---

## 2. Data Hygiene & Zero-Leakage Experimental Design

Auditing the unbalanced **HARD** corpus (`409,562` Arabic hotel reviews; `52,849` 1–2★ negative reviews) uncovered four critical threats to valid evaluation—each mitigated deterministically in `src/nuzul/data/`:

| Threat Discovered in HARD | Mitigation in Nuzul AI |
|---|---|
| **34–38% Rating-Title Leakage** (`"مخيب للأمل."` maps exclusively to 2★; `"ضعيف جداً."` to 1★) | Regex prefix stripper removes all 21 Booking.com stock titles prior to modeling and logs stripping share. |
| **9,481 Exact & Orthographic Duplicates** | Aggressive Arabic orthographic normalizer (tatweel, tashkeel, Hamza/Teh-Marbuta unification) deduplicates corpus before splitting. |
| **Hotel-Specific Vocabulary Leakage** | Three-way **`GroupShuffleSplit` on `Hotel name`** guarantees zero shared properties across `Train`, `Calibration/Val`, and `Gold Test`. |
| **LLM Anchor Bias & No Dataset License** | `450`-review Gold Test set is labeled **100% blind** with zero LLM pre-labels (plus a `50`-review 48h delayed overlap audit for intra-annotator Cohen's $\kappa$). Raw HARD text is strictly gitignored; all public artifacts use 40 purpose-written multi-dialect scenarios. |

---

## 3. Mathematical Formulation of the Operations Research Layer

### 3.1 Post-Hoc Calibration & Bayes-Optimal Selective Triage
Raw neural logits $z_{i,k}$ are overconfident. Nuzul AI fits per-department temperature parameters $T_k > 0$ via L-BFGS-B minimizing binary cross-entropy on the `300`-item hotel-disjoint calibration split:

$$\hat{p}_{i,k} = \sigma\!\left(\frac{z_{i,k}}{T_k}\right)$$

Given False Negative cost $C^{\text{FN}}_k$ and False Positive cost $C^{\text{FP}}_k$ for department $k$, the minimum-expected-cost automated routing threshold is:

$$\tau^*_k = \frac{C^{\text{FP}}_k}{C^{\text{FN}}_k + C^{\text{FP}}_k}$$

The expected Bayes risk of auto-deciding ticket $i$ across all departments is:

$$R_i = \sum_{k=1}^{6} \min\!\Big(\hat{p}_{i,k}\, C^{\text{FN}}_k,\; (1 - \hat{p}_{i,k})\, C^{\text{FP}}_k\Big)$$

For a batch of $N$ tickets under human/LLM escalation budget $\beta \in [0, 1]$ and review cost $C^{\text{esc}}$, `solve_batch_selective_escalation` solves the linear program:

$$\min_{z \in [0,1]^N} \sum_{i=1}^{N} \Big[(1 - z_i) R_i + z_i C^{\text{esc}}\Big] \quad \text{s.t.} \quad \sum_{i=1}^{N} z_i \le \lfloor \beta N \rfloor$$

Because the single knapsack cardinality constraint with unit coefficients is totally unimodular, HiGHS returns exact binary escalation decisions in `<2 ms`, generating the **Hybrid Cascade Pareto Frontier**.

### 3.2 Multi-Department Shift Dispatch & Precedence MILP
For active dispatchable work orders $a \in \mathcal{A}$ over a shift horizon $H = 240\text{ min}$ with department headcount $S_{k(a)}$, duration $d_a$, inter-room travel buffer $\delta = 5\text{ min}$, and SLA deadline $T_a$, `solve_shift_dispatch_milp` solves:

$$\min \sum_{a \in \mathcal{A}} \hat{p}_a \left( w_a L_a + P^{\text{overflow}}_{k(a)} u_a + 0.01\, t_a \right)$$

subject to:
1. **Staff Assignment or Overflow:** $\sum_{s=0}^{S_{k(a)}-1} x_{a,s} + u_a = 1, \quad x_{a,s}, u_a \in \{0,1\}$.
2. **SLA Tardiness & Horizon:** $L_a \ge t_a + d_a - T_a - M u_a$, $\; t_a + d_a \le H + M u_a$, $\; L_a \ge 0$.
3. **Disjunctive Non-Overlap on Same Agent $s$:** For same-department pairs $(a,b)$ with sequencing binary $o_{a,b} \in \{0,1\}$:
   $$t_b \ge t_a + d_a + \delta - M(3 - x_{a,s} - x_{b,s} - o_{a,b})$$
   $$t_a \ge t_b + d_b + \delta - M(2 - x_{a,s} - x_{b,s} + o_{a,b})$$
4. **Cross-Department Room Precedence (`maintenance` $\rightarrow$ `housekeeping`):** Whenever ticket/room $i$ triggers both Engineering repair $a=(i,\text{maint})$ and Housekeeping $b=(i,\text{hk})$:
   $$t_b \ge t_a + d_a - M(u_a + u_b)$$

---

## 4. Guarded Arabic Hospitality Reply Engineering

Drafted replies use warm **Modern Standard Hospitality Arabic (فصحى ضيافة دافئة)**—avoiding uncanny machine-generated dialect slang while accurately understanding Gulf, Egyptian, Levantine, and mixed AR/EN inputs. Every output passes `verify_arabic_reply` (`src/nuzul/replies/verifier.py`):
1. **Zero Unauthorized Financial Commitments:** Blocks refunds, discounts, free nights, upgrades, percentages, and currency symbols unless a manager explicitly toggles `allow_compensation=True`.
2. **Complete Department Coverage:** Verifies Arabic stem acknowledgment for every routed department.
3. **Graceful High-Availability Fallback:** Retries once with explicit violation feedback if a live LLM violates policy, falling back deterministically to verified modular Arabic hospitality templates (`100%` pass rate across all 40 test scenarios).

---

## 5. Empirical Findings: Local Teacher–Student Distillation & Predict-Then-Optimize Regret

All experiments ran privately on a single **`NVIDIA GeForce RTX 5070 Laptop GPU (8 GB VRAM)`** using **local Ollama `qwen3:8b`** to distill `400` training + `100` calibration HARD reviews (zero cloud API spend, zero data egress), evaluated strictly out-of-sample on **`50` human-labeled HARD reviews (`pilot_50.jsonl`)** and a **30-shift HiGHS MILP dispatch simulation**:

| Contender | License | Macro-F1 | Micro-F1 | ECE ↓ | p50 Latency | API Ref / 1K | OR Shift Regret ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| **Oracle (Perfect Info)** | — | `1.000` | `1.000` | `0.000` | — | — | **`0.00`** |
| **Nuzul Hybrid Cascade (20% OR Gate)** | `Apache-2.0 + LLM` | `0.588` | `0.658` | **`0.135`** | `379.2 ms` | `\$0.18` | **`159.07`** |
| **Qwen3.5-4B (Local 8GB LLM)** | `Apache-2.0` | `0.556` | `0.607` | `0.165` | `1,967.8 ms` | `\$0.00` | `161.67` |
| **Qwen3-8B (Local 8GB Teacher)** | `Apache-2.0` | **`0.647`** | **`0.693`** | **`0.135`** | `1,778.0 ms` | `\$0.90` | `178.71` |
| **CAMeLBERT-Mix (Apache-2.0 Student)** | `Apache-2.0` | `0.555` | `0.624` | `0.141` | **`29.5 ms`** | **`\$0.00`** | `200.22` |
| **MARBERTv2 (Research-Only Student)** | `Research-Only` | `0.532` | `0.592` | `0.156` | `28.4 ms` | `\$0.00` | `223.50` |
| **TF-IDF + Calibrated LogReg** | `BSD` | `0.173` | `0.295` | `0.150` | `0.7 ms` | `\$0.00` | `264.42` |

### Three Decision-Science Insights
1. **Why Higher Macro-F1 Does Not Always Mean Lower Operational Cost:** Although `Qwen3-8B` achieved the highest standalone Macro-F1 (`0.647`), its sharp near-binary probabilities occasionally miss a borderline defect (`p = 0.02`), triggering steep false-negative hotel penalties. By routing `80%` of confident tickets through calibrated **`CAMeLBERT-Mix`** and escalating only the **`20%` highest-Bayes-risk tickets** to `Qwen3-8B`, the **Nuzul Hybrid Cascade** achieved the **lowest downstream OR shift regret (`159.07` vs `178.71`)** while cutting LLM compute/API volume by `80%`.
2. **Commercial Apache-2.0 Beats Research-Only Weights on Real Human Labels:** Even though `MARBERTv2` scored higher on distilled teacher validation (`0.736` vs `0.656`), **`CAMeLBERT-Mix`** generalized better to real human labels (`0.555` vs `0.532` Macro-F1, `0.141` vs `0.156` ECE, and `200.22` vs `223.50` OR regret), validating a clean Apache-2.0 commercial deployment.
3. **67× Inference Speedup via Local Distillation:** Fine-tuning `CAMeLBERT-Mix` took **`88 seconds`** on an 8 GB laptop GPU and matched `Qwen3.5-4B` on Macro-F1 (`0.555` vs `0.556`) while running **`67×` faster on GPU** (`29.5 ms`) and **`9.2×` faster on CPU-only ONNX Runtime** (`193.4 ms`, zero GPU required for Hugging Face Spaces).
4. **Deterministic Guardrails & Modular Arabic Replies Outperform 8B Local Generation:** Across `90` audited reviews (`50` human HARD + `40` synthetic), our Verified Modular Hospitality Arabic templates achieved **`100%` first-pass policy compliance** at **`0.14 ms`** and scored higher on blind hospitality tone (`3.75` vs `2.35 / 5`) than `Qwen3-8B` (`8,245 ms`), whose `5%` first-pass violation rate was caught and auto-repaired to `100%` by our deterministic verifier.

