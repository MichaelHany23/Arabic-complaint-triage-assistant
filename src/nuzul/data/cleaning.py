"""Arabic hospitality text cleaning, Booking.com title-leak stripping, and PII scrubbing."""

from __future__ import annotations

import re

# Booking.com default Arabic rating titles identified in research/01-data.md (34-38% leak rate).
# Ordered longest-first so "ضعيف جداً" matches before "ضعيف".
LEAKING_TITLES: tuple[str, ...] = (
    "مخيب للأمل للغاية",
    "فوق الممتاز",
    "ضعيف جداً",
    "ضعيف جدا",
    "مخيب للأمل",
    "مخيب للامل",
    "سيئ جداً",
    "سيئ جدا",
    "سيء جداً",
    "سيء جدا",
    "جيد جداً",
    "جيد جدا",
    "استثنائي",
    "ممتاز",
    "رائع",
    "مرضي",
    "مقبول",
    "جيد",
    "ضعيف",
    "سيئ",
    "سيء",
)

_TITLE_PATTERN = re.compile(
    r"^\s*(?P<title>"
    + "|".join(re.escape(t) for t in LEAKING_TITLES)
    + r")\s*(?:[\.\!\:\-،؛]+\s*|\s{2,})",
    flags=re.UNICODE,
)

_TASHKEEL_RE = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670]")
_TATWEEL_RE = re.compile(r"\u0640+")
_WHITESPACE_RE = re.compile(r"\s+")

# Staff honorifics followed by an Arabic given name (e.g., "الأخ محمود", "الأستاذة سارة")
_STAFF_STOPWORDS = {
    "في",
    "من",
    "على",
    "عن",
    "كان",
    "كانت",
    "جداً",
    "جدا",
    "الاستقبال",
    "الفندق",
    "المطعم",
    "الغرفة",
    "الخدمة",
    "الأمن",
    "الباركنج",
}

_STAFF_HONORIFIC_RE = re.compile(
    r"\b(?P<prefix>الأخ|الاخ|الأخت|الاخت|الأستاذ|الاستاذ|الأستاذة|الاستاذة|"
    r"أستاذ|استاذ|مدير\s+الاستقبال|الموظف\s+المدعو|موظف\s+اسمه|موظفة\s+اسمها)\s+"
    r"(?P<name>[\u0621-\u064A]{3,14})\b",
    flags=re.UNICODE,
)

_PHONE_RE = re.compile(r"(?:\+?\d[\d\-\s]{7,14}\d)")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

_PRAISE_PATTERNS: tuple[str, ...] = (
    "ممتاز",
    "رائع",
    "قمة في الذوق",
    "قمة بالذوق",
    "متعاون",
    "نظيفة للغاية",
    "نظيفة جداً",
    "نظيف جداً",
    "تحفة",
    "جميل جداً",
    "شكراً",
    "شكرا",
    "مريحة وهادئة",
)


def strip_leaking_title(text: str) -> tuple[str, str | None]:
    """Strip Booking.com rating-leaking default prefix if present.

    Returns ``(cleaned_text, stripped_title_or_None)``. If stripping would leave
    an empty string (the entire review was just the title), keeps the stripped
    remainder only if non-empty, otherwise returns ``("", stripped_title)``.
    """
    if not text:
        return "", None
    match = _TITLE_PATTERN.match(text)
    if not match:
        return text.strip(), None
    remainder = text[match.end() :].strip()
    return remainder, match.group("title")


def normalize_arabic_for_dedup(text: str) -> str:
    """Aggressive orthographic normalization used ONLY for deduplication keys."""
    s = _TASHKEEL_RE.sub("", text)
    s = _TATWEEL_RE.sub("", s)
    s = re.sub(r"[أإآٱ]", "ا", s)
    s = s.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    s = _WHITESPACE_RE.sub(" ", s).strip().lower()
    return s


def scrub_staff_pii(text: str) -> str:
    """Mask personal staff names, phone numbers, and emails prior to external API calls."""

    def _replace_staff(match: re.Match[str]) -> str:
        candidate = match.group("name")
        if candidate in _STAFF_STOPWORDS or candidate.startswith("ال"):
            return match.group(0)
        return f"{match.group('prefix')} [اسم موظف]"

    scrubbed = _STAFF_HONORIFIC_RE.sub(_replace_staff, text)
    scrubbed = _EMAIL_RE.sub("[بريد إلكتروني]", scrubbed)
    scrubbed = _PHONE_RE.sub("[رقم هاتف]", scrubbed)
    return scrubbed


def clean_review_text(text: str, scrub_pii: bool = True) -> tuple[str, dict[str, object]]:
    """Full deterministic preprocessing step for a single Arabic review."""
    raw = _TATWEEL_RE.sub("", text or "").strip()
    without_title, leaked_title = strip_leaking_title(raw)
    cleaned = _WHITESPACE_RE.sub(" ", without_title).strip()
    before_pii = cleaned
    if scrub_pii:
        cleaned = scrub_staff_pii(cleaned)
    meta = {
        "leaked_title_stripped": leaked_title,
        "pii_masked": cleaned != before_pii,
        "word_count": len(cleaned.split()) if cleaned else 0,
    }
    return cleaned, meta


def detect_praise_signal(text: str) -> bool:
    """Return True when a review includes explicit positive hospitality praise."""
    if not text:
        return False
    return any(token in text for token in _PRAISE_PATTERNS)
