# Research 03: free LLM options for Arabic

Date checked: **2026-12-22**. Several pages came from stored copies (retrieval dates from 2026-10 to 2026-12-22); the Gemini terms and rate-limit pages carry no retrieval date. Re-check limits in each console on the day of building.
Tags: **[V]** read on an official provider or model page; **[S]** secondary source; **[U]** unverified or not found; **[I]** my inference or arithmetic.

## Recommendation [I]

- **LLM baseline:** Gemini API free tier. Primary `gemini-3.5-flash-lite` (more daily quota, per [S]), with a small 3.8 Flash run as a stronger reference. Egypt is officially supported.
- **Second API / private option:** Groq `openai/gpt-oss-120b` or `qwen/qwen3.8-27b` (no training on your data, but 100 requests/day).
- **Local:** try Qwen3.5-9B, Gemma 4 (E4B, 12B) and ALLaM-7B / Falcon-H1-Arabic-7B on your own labelled set. No public score settles which is best for Egyptian-dialect hotel complaints.
- Report cost as list price per 1,000 reviews from measured token counts, even though the run itself is free.

## 1. Free API tiers

| Provider | Free limits | Data use on free tier | Egypt |
|---|---|---|---|
| Google Gemini | Per model, shown only in AI Studio | Used to improve products; human review | Listed [V] |
| Groq | 10 RPM, 100 RPD, 8K TPM, 200K TPD (gpt-oss, qwen3.8-27b) [V] | No training without permission [V] | [U] |
| Cloudflare Workers AI | 10,000 Neurons/day [V] | No training [V] | [U] |
| Cohere trial key | 1,000 calls/month, 20 RPM [V] | Terms allow use to improve the service [V]; trial-specific rule [U] | [U] |
| OpenRouter `:free` | 50 req/day; 1,000 after buying 10 credits [V] | Depends on provider and your privacy setting [V] | [U] |
| Cerebras | Not a standing free tier: one-time $5, payment method needed, expires in 30 days [V] | [U] | [U] |
| Mistral free mode | **No API usage** (HTTP 402) [V] | n/a | n/a |

No official country list was found for any provider except Google, so test sign-up from Egypt.

### Gemini
- Free of charge: Helium, 4 Hydrogen, 3.8 Flash, 3.6 Flash, 3.5 Flash-Lite, 3.1 Flash-Lite, 3 Flash Preview, 2.5 Flash-Lite, Gemma 4. Not free: Carbon, Neon, 3.1 Pro. Batch is not free. [V] [pricing](https://aistudio.google.com/docs/pricing)
- Official generative text rate limits are not published; see your [AI Studio rate limit page](https://aistudio.google.com/rate-limit). [V] [rate limits](https://aistudio.google.com/docs/rate-limits)
- **[S]** One blogger's AI Studio reading on 2026-10-21 ([imisofts](https://imisofts.com/blog/gemini-api-free-tier-limits/)): 3.8/3.6/3/2.5 Flash 5 RPM, 250K TPM, 20 RPD; 3.5 and 3.1 Flash-Lite 15 RPM, 500 RPD; Gemma 4 30 RPM, 14,400 RPD. Verify in your own project.
- Terms effective 2026-03-23 [V] ([terms](https://ai.google.dev/gemini-api/terms)): unpaid content and responses are used to improve Google products; "human reviewers may read, annotate, and process your API input and output"; "Do not submit sensitive, confidential, or personal information to the Unpaid Services." 18+, professional or business use.
- **Demo warning:** only Paid Services may be used when making an app available to users in the EEA, Switzerland or the UK. A public demo on the free tier conflicts with this unless those users are excluded.
- Egypt is in [available regions](https://ai.google.dev/gemini-api/docs/available-regions.md.txt). [V]

### Groq
- [Rate limits](https://console.groq.com/docs/rate-limits) [V]. The page header mentions both Free and Developer plans and the fetched text did not say which the numbers belong to; reading them as Free is [I].
- [Services agreement](https://console.groq.com/docs/legal/services-agreement) (modified 2026-06-22): no training or fine-tuning on inputs/outputs without permission. [Your data](https://console.groq.com/docs/your-data): not retained by default, reliability/abuse logs up to 30 days, zero data retention can be switched on. [V]
- Llama 3.1 8B and 3.3 70B had a 2026-08-16 shutdown date ([changelog](https://console.groq.com/docs/changelog)), although the models page still lists them. `qwen3.8-27b` is a preview model and may be withdrawn at short notice. [V]

### Others
- Cloudflare: [pricing](https://developers.cloudflare.com/workers-ai/platform/pricing/), [data usage](https://developers.cloudflare.com/workers-ai/platform/data-usage/).
- Cohere: [limits](https://docs.cohere.com/docs/rate-limits), [terms](https://cohere.com/terms-of-use). Trial keys may not be used for production or commercial purposes ([pricing](https://cohere.com/pricing)).
- OpenRouter: [FAQ](https://openrouter.ai/docs/faq), [provider logging](https://openrouter.ai/docs/guides/privacy/provider-logging), [free list](https://openrouter.ai/collections/free-models) (changes often; OpenRouter itself does not log prompts unless you opt in).
- Cerebras: [pricing](https://www.cerebras.ai/pricing), [trial limits](https://inference-docs.cerebras.ai/support/rate-limits).

## 2. Paid list prices (USD per 1M tokens)

"Per 1K reviews" is [I], assuming **500 input + 300 output tokens per review** (classify and draft a reply). This is a placeholder: measure real counts, including thinking tokens, which raise output.

| Model (provider) | Input | Output | Per 1K reviews |
|---|---|---|---|
| Gemini 2.5 Flash-Lite | 0.10 | 0.40 | $0.17 |
| Gemini 3.1 Flash-Lite | 0.25 | 1.50 | $0.58 |
| Gemini 3.5 Flash-Lite | 0.30 | 2.50 | $0.90 |
| Gemini 3.8 / 3.6 Flash, until 2026-12-31 | 0.75 | 3.75 | $1.50 |
| Gemini 3.8 / 3.6 Flash, **from 2027-01-01** | 1.50 | 7.50 | $3.00 |
| Gemini 4 Hydrogen / Helium | 1.50 | 7.50 | $3.00 |
| gpt-oss-120b (Groq) | 0.33 | 0.71 | $0.38 |
| gpt-oss-20b (Groq) | 0.17 | 0.36 | $0.19 |
| Qwen3.8 27B (Groq) | 0.80 | 4.00 | $1.60 |
| gemma-4-26b (Cloudflare) | 0.10 | 0.30 | $0.14 |
| qwen3.8-27b (Cloudflare) | 0.45 | 3.20 | $1.19 |

Sources [V]: [Gemini](https://aistudio.google.com/docs/pricing), [Groq models](https://console.groq.com/docs/models), [Cloudflare](https://developers.cloudflare.com/workers-ai/platform/pricing/). Gemini batch is half price. Gemma 4 has no paid Gemini price. The project runs about 2 weeks across the 2027-01-01 price change, so date every cost figure.

**Free throughput at that token size [I]:** Groq 100 reviews/day per model (request cap). Cloudflare about 780/day on gemma-4-26b, about 90/day on qwen3.8-27b. Cohere 1,000/month. Gemini Flash-Lite 500/day if [S] holds.

## 3. Local models for 8GB VRAM

File sizes are weights only; context and runtime need extra room. "Fits" is [I]; nothing was run.

| Model | Licence | Quantised size | 8GB fit [I] | Arabic evidence |
|---|---|---|---|---|
| [Qwen3.5-9B](https://huggingface.co/bartowski/Qwen_Qwen3.5-9B-GGUF) | Apache-2.0 | Q4_K_M 6.17 GB | Yes, short context | 201 languages ([card](https://huggingface.co/Qwen/Qwen3.5-9B/raw/main/README.md)); 59.4 below |
| Qwen3.5-4B | [U] | [U] | Likely | 55.0 below (row uncertain) |
| [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-gguf/tree/main) | Apache-2.0 [U for E4B page] | QAT Q4_0 5.15 GB | Yes | 59.4 below |
| [Gemma 4 12B](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf) | Apache-2.0 | QAT Q4_0 6.98 GB | Tight; may need partial CPU offload | 66.6 below, best of these |
| [ALLaM-7B](https://huggingface.co/humain-ai/ALLaM-7B-Instruct-preview) | Apache-2.0 in metadata; check LICENSE file | [Q4_K_M 4.4 GB](https://huggingface.co/mradermacher/ALLaM-7B-Arabic-SFT-GGUF) (third-party SFT variant) | Yes | Vendor Arabic average 64.4; 4K context |
| [Falcon-H1-7B](https://huggingface.co/tiiuae/Falcon-H1-7B-Instruct-GGUF) | Falcon-LLM licence | Q4_K_M 4.6 GB | Yes | See next row |
| [Falcon-H1-Arabic 3B / 7B](https://huggingface.co/blog/tiiuae/falcon-h1-arabic) | [U] | [U] (no weights or GGUF link found) | [U] | Vendor OALL about 62% / 71.7%; training included Egyptian |

- The GGUF linked for Falcon-H1-7B is the **general** model, not Falcon-H1-Arabic.
- Fanar 2.0's main LLM is 27B, too big for 8GB ([paper page](https://huggingface.co/papers/2603.16397)).
- "Below" scores: [arXiv 2611.10802](https://arxiv.org/html/2611.10802), Table 9, a preprint. They are an unweighted mean over 43 Arabic classification/rating tasks with mixed metrics, **not accuracy**, and do not test reply writing. The extracted table layout was garbled, so check the PDF before quoting. Vendor scores use different benchmarks and are not comparable with these.
- Qwen3.5 has thinking on by default; disable with `enable_thinking: False` for speed and fair token counts.

## 4. Implications for the other tickets [I]

- HARD reviews are public, but may contain names. Strip them before sending to Gemini's free tier.
- Keep the test set small enough for the daily quotas, and cache every API response.
- Compare speed separately for local and hosted runs: free-tier throttling is not model latency.

## Still unverified

Actual Gemini free quotas for your account; Egypt sign-up for Groq, Cloudflare, Cohere, OpenRouter, Cerebras; Falcon-H1-Arabic weights and licence; real VRAM use and speed on the RTX 5070; Arabic reply quality of every model.
