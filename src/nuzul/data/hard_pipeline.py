"""HARD UTF-16 ingestion, hotel-disjoint splitting, and intra-annotator reliability."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.model_selection import GroupShuffleSplit

from nuzul.data.cleaning import clean_review_text, normalize_arabic_for_dedup

EXPECTED_COLUMNS = [
    "no",
    "Hotel name",
    "rating",
    "user type",
    "room type",
    "nights",
    "review",
]


def load_hard_tsv(path: Path, encoding: str = "utf-16") -> pd.DataFrame:
    """Load HARD unbalanced/balanced UTF-16 tab-separated file."""
    df = pd.read_csv(path, sep="\t", encoding=encoding, on_bad_lines="skip")
    missing = [c for c in ("Hotel name", "rating", "review") if c not in df.columns]
    if missing:
        raise ValueError(f"HARD TSV missing required columns {missing}; found {list(df.columns)}")
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df = df.dropna(subset=["rating", "review", "Hotel name"]).copy()
    df["rating"] = df["rating"].astype(int)
    df["review"] = df["review"].astype(str)
    return df


def prepare_hard_splits(
    df: pd.DataFrame,
    output_dir: Path,
    gold_test_size: int = 450,
    calibration_val_size: int = 300,
    train_target_size: int = 1250,
    rating3_sample_cap: int = 10_000,
    consistency_overlap: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    """Clean, deduplicate, and group-split HARD by ``Hotel name`` with zero leakage."""
    rng = np.random.default_rng(seed)
    neg_df = df[df["rating"].isin([1, 2])].copy()
    r3_df = df[df["rating"] == 3].copy()
    if len(r3_df) > rating3_sample_cap:
        r3_df = r3_df.sample(n=rating3_sample_cap, random_state=seed)

    combined = pd.concat([neg_df, r3_df], ignore_index=True)

    cleaned_texts: list[str] = []
    stripped_titles: list[str | None] = []
    pii_flags: list[bool] = []
    word_counts: list[int] = []
    dedup_keys: list[str] = []

    for raw_text in combined["review"]:
        cleaned, meta = clean_review_text(raw_text, scrub_pii=True)
        cleaned_texts.append(cleaned)
        stripped_titles.append(meta["leaked_title_stripped"])  # type: ignore[arg-type]
        pii_flags.append(bool(meta["pii_masked"]))
        word_counts.append(int(meta["word_count"]))  # type: ignore[arg-type]
        dedup_keys.append(normalize_arabic_for_dedup(cleaned))

    combined["clean_text"] = cleaned_texts
    combined["stripped_title"] = stripped_titles
    combined["pii_masked"] = pii_flags
    combined["word_count"] = word_counts
    combined["dedup_key"] = dedup_keys

    # Drop empty post-strip texts and exact/orthographic duplicates
    combined = combined[combined["word_count"] >= 3].copy()
    combined = combined.drop_duplicates(subset=["dedup_key"]).reset_index(drop=True)

    # First hotel-disjoint split: carve out Gold Test hotel group pool (~20% of hotels)
    gss_test = GroupShuffleSplit(n_splits=1, test_size=0.22, random_state=seed)
    train_val_idx, test_pool_idx = next(gss_test.split(combined, groups=combined["Hotel name"]))
    train_val_pool = combined.iloc[train_val_idx].reset_index(drop=True)
    test_pool = combined.iloc[test_pool_idx].reset_index(drop=True)

    # Second hotel-disjoint split: carve out Calibration/Validation hotel group pool
    gss_val = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed + 1)
    train_idx, val_idx = next(
        gss_val.split(train_val_pool, groups=train_val_pool["Hotel name"])
    )
    train_pool = train_val_pool.iloc[train_idx].reset_index(drop=True)
    val_pool = train_val_pool.iloc[val_idx].reset_index(drop=True)

    # Verify strict hotel disjointness
    test_hotels = set(test_pool["Hotel name"])
    val_hotels = set(val_pool["Hotel name"])
    train_hotels = set(train_pool["Hotel name"])
    assert not (test_hotels & train_hotels), "Hotel leakage between test and train!"
    assert not (test_hotels & val_hotels), "Hotel leakage between test and val!"
    assert not (val_hotels & train_hotels), "Hotel leakage between val and train!"

    def _stratified_draw(pool: pd.DataFrame, target_n: int) -> pd.DataFrame:
        if len(pool) <= target_n:
            return pool.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        # Stratify by rating (1, 2, 3) proportionally
        parts = []
        for rating_val, grp in pool.groupby("rating"):
            share = max(1, round(target_n * len(grp) / len(pool)))
            take = min(len(grp), share)
            parts.append(grp.sample(n=take, random_state=seed + int(rating_val)))
        drawn = pd.concat(parts, ignore_index=True)
        if len(drawn) > target_n:
            drawn = drawn.sample(n=target_n, random_state=seed)
        elif len(drawn) < target_n:
            rem = pool.drop(index=pool.index.intersection(drawn.index), errors="ignore")
            rem = pool[~pool["dedup_key"].isin(set(drawn["dedup_key"]))]
            extra = rem.sample(n=min(len(rem), target_n - len(drawn)), random_state=seed)
            drawn = pd.concat([drawn, extra], ignore_index=True)
        return drawn.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    gold_test = _stratified_draw(test_pool, gold_test_size)
    cal_val = _stratified_draw(val_pool, calibration_val_size)
    train_set = _stratified_draw(train_pool, train_target_size)

    output_dir.mkdir(parents=True, exist_ok=True)

    def _export_jsonl(frame: pd.DataFrame, split_name: str, prefix: str) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for idx, row in frame.iterrows():
            records.append(
                {
                    "id": f"{prefix}-{idx + 1:04d}",
                    "split": split_name,
                    "hotel_name": str(row["Hotel name"]),
                    "rating": int(row["rating"]),
                    "text": str(row["clean_text"]),
                    "word_count": int(row["word_count"]),
                    "labels": [],
                    "urgency": "standard",
                    "annotated": False,
                }
            )
        out_path = output_dir / f"{split_name}.jsonl"
        out_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
            encoding="utf-8",
        )
        return records

    gold_records = _export_jsonl(gold_test, "gold_test_blind", "GOLD")
    _export_jsonl(cal_val, "calibration_val", "VAL")
    _export_jsonl(train_set, "train_active", "TRN")

    # 48h self-consistency blind subset
    overlap_n = min(consistency_overlap, len(gold_records))
    chosen_indices = rng.choice(len(gold_records), size=overlap_n, replace=False)
    audit_records = []
    for rank, idx in enumerate(chosen_indices, start=1):
        src = gold_records[int(idx)]
        audit_records.append(
            {
                "id": f"AUDIT-{rank:03d}",
                "origin_gold_id": src["id"],
                "split": "self_consistency_audit",
                "rating": src["rating"],
                "text": src["text"],
                "labels": [],
                "urgency": "standard",
                "annotated": False,
            }
        )
    (output_dir / "self_consistency_50.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in audit_records) + "\n",
        encoding="utf-8",
    )

    stats = {
        "total_filtered_unique": len(combined),
        "title_leak_stripped_share": float(combined["stripped_title"].notna().mean()),
        "pii_masked_count": int(combined["pii_masked"].sum()),
        "gold_test_count": len(gold_records),
        "calibration_val_count": len(cal_val),
        "train_active_count": len(train_set),
        "self_consistency_count": len(audit_records),
        "unique_hotels_test": len(test_hotels),
        "unique_hotels_val": len(val_hotels),
        "unique_hotels_train": len(train_hotels),
    }
    (output_dir / "split_manifest.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return stats


def compute_intra_annotator_agreement(
    gold_records: list[dict[str, Any]],
    audit_records: list[dict[str, Any]],
    category_slugs: list[str],
) -> dict[str, Any]:
    """Compute per-category Cohen's kappa and Macro-F1 human ceiling on the 50 overlap items."""
    gold_by_id = {r["id"]: set(r.get("labels", [])) for r in gold_records if r.get("annotated")}
    y_gold: list[list[int]] = []
    y_audit: list[list[int]] = []

    for rec in audit_records:
        if not rec.get("annotated"):
            continue
        origin = rec.get("origin_gold_id")
        if origin not in gold_by_id:
            continue
        g_set = gold_by_id[origin]
        a_set = set(rec.get("labels", []))
        y_gold.append([1 if slug in g_set else 0 for slug in category_slugs])
        y_audit.append([1 if slug in a_set else 0 for slug in category_slugs])

    if not y_gold:
        return {"evaluated_pairs": 0, "mean_cohen_kappa": 0.0, "human_macro_f1": 0.0}

    arr_g = np.asarray(y_gold)
    arr_a = np.asarray(y_audit)
    per_cat_kappa: dict[str, float] = {}
    for idx, slug in enumerate(category_slugs):
        if len(np.unique(arr_g[:, idx])) == 1 and len(np.unique(arr_a[:, idx])) == 1:
            kappa = 1.0 if np.array_equal(arr_g[:, idx], arr_a[:, idx]) else 0.0
        else:
            kappa = float(cohen_kappa_score(arr_g[:, idx], arr_a[:, idx]))
        per_cat_kappa[slug] = kappa

    macro_f1 = float(f1_score(arr_g, arr_a, average="macro", zero_division=1.0))
    return {
        "evaluated_pairs": len(y_gold),
        "mean_cohen_kappa": float(np.mean(list(per_cat_kappa.values()))),
        "human_macro_f1": macro_f1,
        "per_category_kappa": per_cat_kappa,
    }
