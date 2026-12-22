# Choose how reviews get labeled
Label: wayfinder:grilling
Parent: ../map.md
Status: closed
Assignee: Antigravity
Blocked by: 01, 03, 04

## Question

How are training and test labels produced within 6 to 8 human hours? How large is the test set, and how is it kept free of the LLM's own pre-labels so the comparison is fair?

## Resolution

- **Corpus Cleaning:** Filter unbalanced HARD (`409,562` rows) to ratings 1–2 (`52,849`) plus a stratified `10,000` sample of rating 3; deterministically strip Booking.com rating-leaking title prefixes (`ضعيف جداً.`, `مخيب للأمل.`, etc.); deduplicate normalized Arabic strings; scrub staff PII (`[اسم موظف]`); group-split by `Hotel name` (`GroupShuffleSplit`) so hotel-specific vocabulary never leaks across train, validation, and test splits.
- **Zero-Leakage Gold Test Set (`450` reviews, ~3.25h):** Labeled **100% blind by Michael** with zero LLM pre-labels in the custom hotkey annotator (`tools/annotator.py`, keys `1-6`, `U`, `0`, `Space`).
- **Self-Consistency Audit (`50` overlap reviews, ~20m):** Re-labeled blind 48 hours later to report intra-annotator Cohen's $\kappa$ and human macro-F1 ceiling.
- **Train + Calibration Set (`1,550` reviews = `1,250` train + `300` calibration/val, ~3.5h):** Uncertainty-stratified active selection with editable keyboard pre-tags on single-topic items and blind labeling on multi-topic items. Total human effort: **~7.0 hours**.
