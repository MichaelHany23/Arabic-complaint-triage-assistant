# Shortlist Arabic models for an 8GB GPU
Label: wayfinder:research
Parent: ../map.md
Status: closed
Assignee: Claude
Blocked by: none

## Question

Which pretrained Arabic encoders can be fine-tuned for text classification on an 8GB RTX 5070, with what dialect coverage, license and expected training cost?

## Resolution

Candidates are MARBERTv2 (research use only) and CAMeLBERT-Mix (Apache-2.0); both are estimated to fit in 8GB, not measured. The final pick belongs to the comparison ticket. Details: [findings](../research/02-arabic-models.md).
