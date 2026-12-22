# Arabic encoders for an 8GB GPU (ticket 02)

Checked 2026-12-22. Sources are model cards, papers and official repos, read through a web fetch tool that may return stored copies and summaries. Check licence wording on the live page before the spec locks.

## Answer

All four candidates should fit in 8GB (estimate, not measured). Start with **MARBERTv2** if research-only use is acceptable. Otherwise start with **CAMeLBERT-Mix** (Apache-2.0).

| Model | Parameters | Dialect coverage | Licence | Peak VRAM (estimate) | Train, ~2k labels x 5 epochs (estimate) | Train, ~100k reviews x 3 epochs (estimate) |
|---|---|---|---|---|---|---|
| [MARBERTv2](https://huggingface.co/UBC-NLP/MARBERTv2) | ~163M (repo and paper, for MARBERT) | MSA and "diverse" dialects; pretraining countries not listed | "Research" use only per [repo](https://github.com/UBC-NLP/marbert); contact authors for commercial use | 3-4 GB | 1-3 min | 25-45 min |
| [AraBERTv0.2-Twitter-base](https://huggingface.co/aubmindlab/bert-base-arabertv02-twitter) | ~136M ([repo](https://github.com/aub-mind/araBERT)) | MSA plus ~60M multi-dialect tweets | Not stated on card or repo page read | 3-4 GB | 1-3 min | 20-40 min |
| [CAMeLBERT-Mix](https://huggingface.co/CAMeL-Lab/bert-base-arabic-camelbert-mix) | ~110M (my estimate; not stated) | MSA, classical, dialects incl. Egyptian, Levantine, Gulf, Iraqi ([paper](https://arxiv.org/pdf/2103.06678)) | Apache-2.0 (card) | 3-4 GB | 1-3 min | 20-40 min |
| [NeoAraBERT](https://huggingface.co/U4RASD/NeoAraBERT) (Mix) | ~0.3B (card) | MSA, classical, dialectal; countries not named | CC BY-SA 4.0 | 4-7 GB | 2-6 min | 50-100 min |

**Estimate assumptions:** 8GB laptop-class GPU, mixed precision, 128 tokens, batch 32 (16 for NeoAraBERT), classification head, full fine-tune. Excludes download, tokenising and evaluation. Nothing was run.

## Notes per model

- **MARBERTv2.** Best evidence on Arabic hotel text. It was in the top ensemble at [AHaSIS 2025](https://arxiv.org/html/2511.13335v1) (Saudi and Darija, F1 0.81) and was the winner's backbone at [DialectSentEval 2026](https://arxiv.org/pdf/2610.06298) (macro-F1 0.867; five listed dialects). Both are sentiment tasks on hotel reviews, not team routing. The v2 extra pretraining used MSA data.
- **AraBERTv0.2-Twitter.** Good second baseline. It was pretrained at 64 tokens, and the card warns performance may degrade beyond that, which matters for long reviews. Use the AraBERT preprocessor.
- **CAMeLBERT-Mix.** Clearest permissive licence. On the paper's three sentiment sets it trailed CAMeLBERT-MSA, AraBERTv0.2 and MARBERT ([paper](https://arxiv.org/pdf/2103.06678)).
- **NeoAraBERT.** Newest option ([ACL 2026 Findings](https://aclanthology.org/2026.findings-acl.1293/)). Authors report first place on 18 of 23 tasks against five Arabic models; I did not verify which models or any hotel result. Needs `trust_remote_code=True`. A [community fork](https://huggingface.co/y-korobko/NeoAraBERT-transformers5-fix) exists for transformers 5 compatibility, so expect setup friction.

## HARD reference points (binary sentiment accuracy, not routing)

MARBERT 96.17 vs AraBERT 95.89 ([MARBERT paper](https://arxiv.org/html/2101.01785v3)). Gaps this small say little about which model will route complaints best.

## Newer options not shortlisted

- [AraModernBERT](https://huggingface.co/NAMAA-Space/AraModernBert-Base-V1.0): Apache-2.0, 8,192 tokens, but optimised for MSA.
- [ModernAraBERT](https://aclanthology.org/2026.lrec-1.822.pdf): licence and size not stated in the paper text read.
- [AraSSM](https://arxiv.org/pdf/2608.08256): MSA and web text only, no dialect pretraining.
- [mmBERT-base](https://huggingface.co/jhu-clsp/mmBERT-base/blob/main/README.md): multilingual, MIT, 307M. Worth a try if Arabic-English mixing proves common.

## Open points

- **GPU memory:** the desktop RTX 5070 has 12GB; 8GB matches the laptop version (from my background knowledge, not checked). Confirm with `nvidia-smi`.
- **Licence:** decide whether the demo is research or portfolio use only. If it may be commercial, drop MARBERTv2 unless the authors agree.
- **HARD licence and dialect mix:** not covered here (ticket 01 territory).
- **Suggested comparison:** MARBERTv2 and CAMeLBERT-Mix on the hand labels, with macro-F1 per category.
