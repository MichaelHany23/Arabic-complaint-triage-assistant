"""Unit tests for Arabic text preprocessing, title-leak stripping, PII masking, and hotel splits."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from nuzul.config import load_taxonomy
from nuzul.data.cleaning import (
    clean_review_text,
    detect_praise_signal,
    normalize_arabic_for_dedup,
    scrub_staff_pii,
    strip_leaking_title,
)
from nuzul.data.hard_pipeline import compute_intra_annotator_agreement, prepare_hard_splits


def test_strip_booking_leaking_titles() -> None:
    raw = "مخيب للأمل. التكييف لا يعمل والغرفة ضيقة."
    cleaned, stripped = strip_leaking_title(raw)
    assert stripped == "مخيب للأمل"
    assert cleaned == "التكييف لا يعمل والغرفة ضيقة."

    raw_1star = "ضعيف جداً: لا توجد مياه ساخنة في الحمام"
    cleaned2, stripped2 = strip_leaking_title(raw_1star)
    assert stripped2 == "ضعيف جداً"
    assert "لا توجد مياه ساخنة" in cleaned2


def test_pii_scrubbing_preserves_hotel_terms_and_masks_names() -> None:
    raw = "الأخ محمود في الاستقبال تجاهل الطلب ورقمي 0551234567 للتواصل"
    masked = scrub_staff_pii(raw)
    assert "محمود" not in masked
    assert "[اسم موظف]" in masked
    assert "[رقم هاتف]" in masked
    assert "الاستقبال" in masked


def test_orthographic_dedup_key_and_praise_detection() -> None:
    k1 = normalize_arabic_for_dedup("إقامة رائعةٌ جداً في الفندق!")
    k2 = normalize_arabic_for_dedup("اقامه رايعه جدا في الفندق")
    assert k1 == k2
    assert detect_praise_signal("الموظفون قمة بالذوق والغرفة نظيفة جداً")
    assert not detect_praise_signal("التكييف معطل والحمام متسخ")


def test_hotel_disjoint_group_split_zero_leakage(tmp_path: Path) -> None:
    rows = []
    for h_idx in range(1, 31):
        for r_idx in range(4):
            rows.append(
                {
                    "no": len(rows) + 1,
                    "Hotel name": f"فندق {h_idx}",
                    "rating": 1 if r_idx % 2 == 0 else 2,
                    "user type": "أسرة",
                    "room type": "غرفة مزدوجة",
                    "nights": 2,
                    "review": f"ضعيف جداً. مشكلة رقم {h_idx}-{r_idx} في التكييف والنظافة والخدمة السيئة",
                }
            )
    df = pd.DataFrame(rows)
    stats = prepare_hard_splits(
        df=df,
        output_dir=tmp_path,
        gold_test_size=15,
        calibration_val_size=12,
        train_target_size=40,
        pilot_size=10,
        consistency_overlap=8,
        seed=42,
    )
    assert stats["gold_test_count"] == 15
    assert stats["pilot_50_count"] == 10
    assert stats["self_consistency_count"] == 8
    assert stats["title_leak_stripped_share"] == 1.0

    import json

    gold_first = json.loads((tmp_path / "gold_test_blind.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert gold_first["blind_mode"] is True
    assert gold_first["suggested_labels"] == []


def test_intra_annotator_agreement_kappa() -> None:
    tax = load_taxonomy()
    gold = [
        {"id": "GOLD-0001", "labels": ["maintenance", "housekeeping"], "annotated": True},
        {"id": "GOLD-0002", "labels": ["front_desk"], "annotated": True},
        {"id": "GOLD-0003", "labels": [], "annotated": True},
    ]
    audit = [
        {"id": "AUDIT-001", "origin_gold_id": "GOLD-0001", "labels": ["maintenance", "housekeeping"], "annotated": True},
        {"id": "AUDIT-002", "origin_gold_id": "GOLD-0002", "labels": ["front_desk"], "annotated": True},
        {"id": "AUDIT-003", "origin_gold_id": "GOLD-0003", "labels": [], "annotated": True},
    ]
    res = compute_intra_annotator_agreement(gold, audit, tax.slugs)
    assert res["evaluated_pairs"] == 3
    assert res["mean_cohen_kappa"] == 1.0
    assert res["human_macro_f1"] == 1.0
