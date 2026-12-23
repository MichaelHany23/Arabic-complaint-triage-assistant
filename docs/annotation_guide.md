# Nuzul AI (نُزُل) — Day 2–4 Human Annotation Playbook

This playbook locks the exact decision boundaries for the **~7-hour human labeling sprint** so your `450`-item Blind Gold Test set achieves high intra-annotator reliability ($\kappa \ge 0.78$) and zero pre-label bias.

---

## 1. Labeling Order & Split Hygiene

Run the annotator (`streamlit run tools/annotator.py`) in this exact sequence:

| Stage | File (`data/processed/`) | Count | Est. Time | Mode & Purpose |
|---|---|---|---|---|
| **Stage 1 (Day 2)** | `pilot_50.jsonl` | `50` | ~20 min | **Warm-up calibration** on separate training hotels. Lock personal edge-case habits before touching Gold Test. |
| **Stage 2 (Day 3)** | `gold_test_blind.jsonl` | `450` | ~3.25 hrs | **100% Blind Gold Test.** Zero pre-labels are shown (`blind_mode = true`). Split into three 65-minute blocks to avoid fatigue. |
| **Stage 3 (Days 3–4)** | `calibration_val.jsonl` | `300` | ~1.0 hr | **Validation & Temperature Calibration split.** Editable lexicon pre-suggestions enabled. |
| **Stage 4 (Day 4)** | `train_active.jsonl` | `1,250` | ~2.5 hrs | **Active-selected Training split.** Uncertainty- and coverage-balanced with editable pre-suggestions. |
| **Stage 5 (+48 hrs)** | `self_consistency_50.jsonl` | `50` | ~20 min | **Blind Reliability Audit** (48 hours after Stage 2) to report your intra-annotator Cohen's $\kappa$ and human Macro-F1 ceiling. |

---

## 2. Department Decision Boundaries (Multi-Label)

Select **every** department that has a concrete, actionable complaint in the text. Leave **all departments unselected** (`No actionable issue`) if none apply.

| Key | Department | Tag `1` When Review Mentions... | Do NOT Tag When... |
|---|---|---|---|
| `1` | **Housekeeping** (`الإشراف الداخلي`) | Dirty room/bathroom/sheets/towels/carpet, bad room/cigarette/mold smell, insects/pests, missing soap/towels/pillows, uncleaned room turnover. | Plumbing pipe is physically broken without cleanliness issue (tag `maintenance`; tag **both** if a leak flooded/soiled the floor or caused sewage odor). |
| `2` | **Engineering & Maintenance** (`الصيانة والهندسة`) | Broken/noisy/leaking AC, no hot water, weak water pressure, clogged drain, broken furniture/bed/lamp/TV/safe/door lock/elevator, poor window/door sound insulation. | Generic neighborhood distance remark ("بعيد عن وسط البلد" $\rightarrow$ `commercial_digest`). |
| `3` | **Front Office & Guest Relations** (`المكاتب الأمامية`) | Rude/unhelpful reception staff, slow check-in/check-out, wrong room type/view vs. booking, misleading OTA photos, billing/card double-charge, unanswered reception phone calls, delayed luggage bellhop. | Restaurant waiter rudeness inside dining hall (tag `food_beverage`). |
| `4` | **Food & Beverage** (`الأغذية والمشروبات`) | Cold/stale/poor-variety breakfast or dinner buffet, dirty restaurant plates/tables, hair in food, slow room-service meal delivery, rude restaurant staff. | Mini-fridge hardware is broken and not cooling (`maintenance`). |
| `5` | **IT & Shared Facilities** (`المرافق وتقنية المعلومات`) | Weak/disconnected Wi-Fi, full/closed/mismanaged car parking, closed or poorly managed pool/gym/spa access. | Broken light bulbs or water leak inside basement garage (`maintenance` + `facilities_it`). |
| `6` | **GM & Revenue Digest** (`الإدارة والتسعير`) | Overpriced room rate / poor value for money ("غالي على الفاضي"), inconvenient geographic location / far from airport or Haram / traffic around hotel. | Never use as a catch-all for vague rants with no price/location mention. |

---

## 3. Fast Rules for Tricky Booking.com Edge Cases

1. **Mixed Praise + Complaint** (e.g., *"الاستقبال ممتاز ومتعاون لكن المكيف حار جداً"*):
   - Tag **only the defect** (`maintenance`). Do **not** tag `front_desk` for praise.
2. **Pure Praise or `"لا شيء"` in Negative Slot** (e.g., *"كل شيء رائع. لا شيء"*):
   - Click **`No actionable issue`** (all 6 labels = `0`, urgency = `digest`).
3. **Vague Unspecific Rant** (e.g., *"أسوأ فندق دخلته في حياتي لا أنصح به أبداً"*):
   - Click **`No actionable issue`**. No hotel team can be dispatched without knowing *what* broke.
4. **Smell + Plumbing / Leak Co-occurrence**:
   - Damp/sewage/AC-drip odor caused by a physical leak or clogged drain $\rightarrow$ tag **both** `maintenance` and `housekeeping` (the OR MILP solver automatically schedules Engineering before Housekeeping).
   - Cigarette smoke or stale uncleaned room smell alone $\rightarrow$ tag `housekeeping` (add `front_desk` only if they explicitly booked a non-smoking room and were given a smoking room).

---

## 4. Operational Urgency Tier

- **`critical`**: Active health/safety hazard, utility outage, or sleep-blocking defect requiring <30 min in-stay response (AC failure, water leak/flood, no hot water, locked out of room, pests/hygiene hazard, active billing hold at desk).
- **`standard`**: Routine operational defect (slow Wi-Fi, missing extra towel, breakfast variety, slow check-in, minor worn furniture).
- **`digest`**: Non-actionable reviews (`labels = []`) or pure `commercial_digest` (price/location only).
