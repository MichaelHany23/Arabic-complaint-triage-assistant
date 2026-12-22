# Decide how replies are drafted and judged
Label: wayfinder:grilling
Parent: ../map.md
Status: closed
Assignee: Antigravity
Blocked by: 03, 04

## Question

What generates the reply, which guardrails apply (no invented refunds or promises), and how is reply quality scored in the time available?

## Resolution

- **Generator:** Structured Arabic hospitality drafter conditioned on guest text, active routed teams, urgency tier, and praise presence, writing in warm **Modern Standard Hospitality Arabic (فصحى ضيافة دافئة)** (Groq zero-retention LLM in public demo; modular verified Arabic template fallback when offline or rate-limited).
- **Deterministic Policy Verifier (`src/nuzul/replies/verifier.py`):**
  1. Blocks unauthorized compensation, refunds, discounts, free nights, or room upgrades (`تعويض`, `استرداد`, `خصم`, `ليلة مجانية`, `ترقية مجانية`, `%`, currency terms) unless explicitly enabled by a manager toggle.
  2. Enforces mention/acknowledgment of every routed operational team and 35–90 word conciseness bounds.
  3. Auto-retries once on violation, then falls back deterministically to a verified modular Arabic template.
- **Evaluation:** Automated guardrail pass-rate across all `450` test items + blind human 4-axis rubric evaluation (**Issue Coverage [0-2]**, **Policy Safety [Pass/Fail]**, **Hospitality Tone [1-5]**, **Brevity [Pass/Fail]**) on `50` stratified pairs.
