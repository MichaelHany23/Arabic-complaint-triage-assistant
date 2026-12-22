# Set the complaint categories and teams
Label: wayfinder:grilling
Parent: ../map.md
Status: closed
Assignee: Antigravity
Blocked by: 01

## Question

What is the list of categories and owning teams, is routing single-label or multi-label, and what happens to praise, vague text and several complaints in one review?

Input from research: in 50 negative reviews, 68% were clearly actionable, 16% borderline and 16% not. Many raise several topics. See [findings](../research/01-data.md).

## Resolution

- **Formulation:** 6-class **multi-label binary relevance** ($y \in \{0,1\}^6$) + 3-tier **Urgency** (`critical`, `standard`, `digest`).
- **Categories & Owning Teams:**
  1. `housekeeping` (**الإشراف الداخلي**): Room/bathroom cleanliness, bed linens, bad odors/smell, pests, missing towels/amenities.
  2. `maintenance` (**الصيانة والهندسة**): AC/HVAC, plumbing, hot water, broken furniture/appliances, elevator, structural soundproofing/noise defects.
  3. `front_desk` (**المكاتب الأمامية وعلاقات النزلاء**): Staff attitude, check-in/out delays, room/photo/booking mismatch, billing errors, missed concierge/phone requests.
  4. `food_beverage` (**الأغذية والمشروبات**): Breakfast/restaurant quality, hygiene, cold food, room-service delays, poor variety.
  5. `facilities_it` (**المرافق وتقنية المعلومات**): Wi-Fi outage/speed, parking availability, pool/gym/spa access.
  6. `commercial_digest` (**الإدارة والتسعير**): Value-for-money or fixed geographic location remarks; routed to weekly GM/Revenue digest rather than floor dispatch.
- **Edge Cases:**
  - **Praise + complaint mixed:** Route only the actionable defect team(s); reply generator acknowledges positive praise while addressing the defect.
  - **Pure praise / `"لا شيء"` / vague rant:** All 6 labels = `0` (`no_actionable_issue`); no technician dispatched, triggers courteous Guest Relations clarification reply.
  - **Multiple complaints in one review:** Multi-label output creates separate tasks per triggered floor team, coordinated by the Operations Research MILP precedence constraint (`maintenance` completes before `housekeeping` on the same room).
