# Check what HARD actually contains
Label: wayfinder:research
Parent: ../map.md
Status: closed
Assignee: Claude
Blocked by: none

## Question

Which versions of HARD can be downloaded, what fields and rating classes does each have, how many negative reviews exist, how much of the text is usable complaint content, and what does the license allow (training, public demo, showing review text)?

## Resolution

Use the unbalanced GitHub file (409,562 rows), filter to ratings 1-2 (52,849), strip default titles that leak the rating, deduplicate. No license is granted, so publish no review text; use self-written examples. Details: [findings](../research/01-data.md).
