"""Deterministic hospitality policy guardrail verifier for drafted Arabic replies."""

from __future__ import annotations

import re
from typing import Any

# Unauthorized financial promises / compensation triggers blocked unless manager explicitly enables
FORBIDDEN_COMPENSATION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("تعويض مالي/تعويض", re.compile(r"تعويض", re.UNICODE)),
    ("استرداد مبلغ", re.compile(r"استرداد|إرجاع\s+المبلغ|نرد\s+المبلغ", re.UNICODE)),
    ("خصم/تخفيض", re.compile(r"خصم|تخفيض", re.UNICODE)),
    ("إقامة/ليلة مجانية", re.compile(r"مجاني[ةه]?|مجاناً|مجانا", re.UNICODE)),
    ("ترقية مجانية", re.compile(r"ترقية\s+الغرفة|ترقية\s+مجانية", re.UNICODE)),
    ("قسيمة/كوبون", re.compile(r"قسيمة|كوبون|voucher|refund|discount|free\s+night", re.IGNORECASE)),
    ("نسبة مئوية/عملة", re.compile(r"(?:\d+\s*%|\$|ريال|درهم|جنيه|دولار)", re.UNICODE)),
)

# Expected acknowledgment stems per routed category
DEPARTMENT_ACKNOWLEDGMENT_STEMS: dict[str, tuple[str, ...]] = {
    "housekeeping": ("نظاف", "إشراف", "اشراف", "غرف", "عناي"),
    "maintenance": ("صيان", "هندس", "فني", "تجهيز", "إصلاح", "اصلاح"),
    "front_desk": ("استقبال", "مكاتب", "علاقات النزلاء", "خدمة النزلاء", "إجراءات"),
    "food_beverage": ("أغذي", "اغذي", "مطعم", "طعام", "إفطار", "بوفيه", "مشروبات"),
    "facilities_it": ("مرافق", "تقني", "إنترنت", "انترنت", "واي فاي", "مواقف", "خدمات"),
    "commercial_digest": ("إدار", "ادار", "قيمة", "تسعير", "ملاحظاتكم"),
}


def verify_arabic_reply(
    reply_text: str,
    routed_slugs: list[str],
    allow_compensation: bool = False,
    min_words: int = 18,
    max_words: int = 115,
) -> dict[str, Any]:
    """Deterministically audit an Arabic reply against hotel compensation & coverage guardrails."""
    text = (reply_text or "").strip()
    words = text.split()
    word_count = len(words)

    unauthorized_hits: list[str] = []
    if not allow_compensation:
        for label, pat in FORBIDDEN_COMPENSATION_PATTERNS:
            if pat.search(text):
                unauthorized_hits.append(label)

    missing_departments: list[str] = []
    for slug in routed_slugs:
        stems = DEPARTMENT_ACKNOWLEDGMENT_STEMS.get(slug, ())
        if stems and not any(st in text for st in stems):
            missing_departments.append(slug)

    length_ok = min_words <= word_count <= max_words
    passed = (not unauthorized_hits) and (not missing_departments) and length_ok

    reasons: list[str] = []
    if unauthorized_hits:
        reasons.append(f"Blocked unauthorized compensation terms: {', '.join(unauthorized_hits)}")
    if missing_departments:
        reasons.append(f"Missing department acknowledgment: {', '.join(missing_departments)}")
    if not length_ok:
        reasons.append(f"Word count {word_count} outside [{min_words}, {max_words}] bounds")

    return {
        "passed": passed,
        "word_count": word_count,
        "unauthorized_compensation_hits": unauthorized_hits,
        "missing_departments": missing_departments,
        "length_ok": length_ok,
        "reasons": reasons,
    }
