# 01: What HARD actually contains

Checked 2026-12-22. Files downloaded from GitHub (commit `503eb3f`, Dec 2018) and counted locally. "Unverified" marks anything not checked that way.

## Versions

| Version | Where | Rows | Ratings | Fields |
|---|---|---|---|---|
| Balanced | [GitHub `data/balanced-reviews.zip`](https://github.com/elnagara/HARD-Arabic-Dataset/tree/master/data) | 105,698 | 1, 2, 4, 5 | 7 columns |
| Unbalanced | [GitHub `data/unbalanced-reviews.rar`](https://github.com/elnagara/HARD-Arabic-Dataset/tree/master/data) | 409,562 | 1 to 5 | 7 columns |
| [Elnagara/hard](https://huggingface.co/datasets/Elnagara/hard) on Hugging Face | Parquet ([conversion](https://huggingface.co/datasets/Elnagara/hard/discussions/3/files)), from the balanced file | 105,698 per card (not downloaded) | 1 to 5 labels | `text`, `label` only |
| [mteb/HotelReviewSentimentClassification](https://huggingface.co/datasets/mteb/HotelReviewSentimentClassification/blob/main/README.md?code=true) | Small derived subset | 1,020 train / 1,020 test per card; card figures disagree (unverified) | 4 labels | not checked |

- Files are **UTF-16, tab-separated `.txt`**. Columns: `no`, `Hotel name`, `rating`, `user type`, `room type`, `nights`, `review`.
- `Hotel name` is anonymised ("فندق N"). No date, city or title column.
- Every balanced review text also appears in the unbalanced file.
- The [README](https://github.com/elnagara/HARD-Arabic-Dataset) is stale: it says 93,700 balanced and 373,750 total, 1,858 hotels, `.tsv`/`.csv` files, and `sentiment`/`review_id`/`hotel_id`/`user_id` columns. None match the current files (1,173 hotels).
- The [paper's abstract](https://link.springer.com/10.1007/978-3-319-67056-0_3) says 490,587 reviews on a 1 to 10 scale. The files use 1 to 5. The full chapter was not read, so the mapping is unverified.

## Counts per rating

| Rating | Balanced | Unbalanced |
|---|---|---|
| 1 | 14,382 | 14,382 |
| 2 | 38,467 | 38,467 |
| 3 | 0 | 80,326 |
| 4 | 26,450 | 132,208 |
| 5 | 26,399 | 144,179 |
| **Total** | **105,698** | **409,562** |

**Negative (1+2): 52,849**, identical in both versions (52,184 unique texts; 42,001 rows have 10 words or more). 3-star (80,326) is only in the unbalanced file and may hold more complaints (not sampled).

## Text length (words, split on whitespace)

| Set | Mean | Median | p10 | p90 | p99 | Max | 5 words or fewer |
|---|---|---|---|---|---|---|---|
| All, unbalanced | 21.6 | 15 | 5 | 45 | 105 | 691 | 10.2% |
| All, balanced | 24.0 | 16 | 6 | 50 | 120 | 614 | 8.6% |
| Negative | 28.1 | 20 | 7 | 58 | 138 | 614 | 5.7% |

Negative reviews: mean 159 characters, median 112. No empty texts. 2.4% contain a Latin-script word (3+ letters).

## Text structure and quality

- A review is usually **title + liked + disliked joined into one string** (inferred from Booking.com's form and the text; no reliable delimiter). A negative review can therefore contain praise, or "لا شي" (nothing) in either slot.
- **Label leakage:** 34 to 38% of 1, 2, 4 and 5-star reviews (16% of 3-star) start with a default title that maps to exactly one rating, e.g. "مخيب للأمل." appears only on 2-star, "ضعيف جداً." only on 1-star, "استثنائي." only on 5-star. Strip these before any sentiment or severity training or evaluation.
- Duplicates: 9,481 repeated rows in the unbalanced file and 1,670 in the balanced one, mostly short stock phrases. Deduplicate before splitting.
- Dialect is mixed (Gulf and Egyptian forms seen) with frequent typos and missing spaces.
- At least one sampled review names a staff member. Screen for personal names before showing any text.

## Sample of 50 negative reviews

Random sample of ratings 1 and 2 from the balanced file (Python `random.seed(42)`). Labeled by Claude, one pass, no second annotator and no Arabic-speaker check. "Actionable" means it names a specific problem a hotel team could act on.

| Verdict | Count | Share |
|---|---|---|
| Clearly actionable | 34 | 68% |
| Borderline (bare or generic mention) | 8 | 16% |
| Nothing actionable | 8 | 16% |

So **68% strict, 84% with borderline**. With n=50 the 95% interval on the strict figure is roughly 54 to 79%.

Topics among all 42 actionable or borderline reviews (multi-label):

| Topic | Reviews |
|---|---|
| Staff / reception / management | 17 |
| Room condition and maintenance (furniture, AC, plumbing, appliances) | 16 |
| Cleanliness | 11 |
| Price / value | 10 |
| Food / restaurant | 9 |
| Bad smell | 8 |
| Other amenities (parking, laundry, pool/spa, elevator) | 7 |
| Booking, promise or photo mismatch | 5 |
| Slow or missed requests | 5 |
| Wi-Fi | 5 |
| Noise | 4 |
| Room or bed size | 4 |
| Location | 3 |

Implications for [04 categories](../issues/04-categories.md) and [05 labeling](../issues/05-labeling.md): multi-label is needed (many reviews raise 2 or more topics), a "no actionable content" class is needed, and price and location may have no operational team.

## License and use

- The GitHub repo has **no LICENSE file**, and the README asks only for [citation](https://github.com/elnagara/HARD-Arabic-Dataset#citation).
- Hugging Face lists the [license as `unknown`](https://huggingface.co/datasets/hard/blob/main/README.md).
- The Springer page shows chapter copyright and [no dataset license](https://link.springer.com/10.1007/978-3-319-67056-0_3).
- The reviews were collected from Booking.com. Its [current terms](https://booking.com/terms) bar scraping and copying by automated means without written permission. The terms in force in 2016 were not checked.

| Use | Finding (my reading, not legal advice) |
|---|---|
| Training | No explicit permission. Local, non-commercial research training with citation is common practice for this dataset type, but that is not a grant (unverified). |
| Public demo | No explicit permission. Lower risk if the demo takes user-typed input and ships with written-for-purpose examples. |
| Showing or redistributing review text | No explicit permission. Avoid: don't commit the data or quote reviews in the public repo, demo or write-up. |
| Releasing model weights | Not addressed anywhere (unverified). |

To get certainty, ask the authors for written permission.

## Recommendation

Use the **unbalanced GitHub file**, filter to ratings 1 and 2 (optionally add 3), strip default titles, deduplicate, and use synthetic or self-written examples in anything public.
