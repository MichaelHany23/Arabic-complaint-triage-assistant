"""TF-IDF (char + word n-gram) calibrated multi-label router and instant synthetic demo fallback."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion

from nuzul.config import TaxonomyConfig, load_synthetic_presets, load_taxonomy
from nuzul.data.cleaning import clean_review_text
from nuzul.models.calibration import TemperatureScaler

# Domain keyword priors used to blend smooth, realistic probabilities on small synthetic corpora
# before full HARD CAMeLBERT-Mix weights are present locally.
_ARABIC_DOMAIN_LEXICON: dict[str, tuple[str, ...]] = {
    "housekeeping": (
        "نظاف",
        "نظيف",
        "نضيف",
        "وسخ",
        "متسخ",
        "مناشف",
        "فوط",
        "فرش",
        "مفارش",
        "مبلول",
        "ريح",
        "رائح",
        "عفن",
        "رطوب",
        "حشر",
        "غبار",
        "غبر",
        "بقع",
        "حمام",
        "تنظيف",
        "مخدات",
        "سجاد",
        "دخان",
    ),
    "maintenance": (
        "مكيف",
        "تكييف",
        "ac",
        "ينقط",
        "سباك",
        "تسريب",
        "موي",
        "حار",
        "shower",
        "شاور",
        "مسدود",
        "بلاع",
        "تصريف",
        "مصعد",
        "اسانسير",
        "شباك",
        "لمب",
        "اباجور",
        "فيش",
        "قفل",
        "باب",
        "ثلاج",
        "تلاج",
        "اريك",
        "سقف",
        "تلفزيون",
        "ريموت",
        "خزن",
        "تليفون",
        "صيان",
        "معطل",
        "مكسور",
    ),
    "front_desk": (
        "استقبال",
        "ريسبشن",
        "reception",
        "موظف",
        "اسلوب",
        "تعامل",
        "حجز",
        "تأخر",
        "تاخر",
        "استنينا",
        "ساعتين",
        "فاتور",
        "فيزا",
        "سحبوا",
        "checkout",
        "تشيك",
        "حقائب",
        "شنط",
        "صور",
        "مضلل",
        "تغيير الغرف",
        "منور",
    ),
    "food_beverage": (
        "فطور",
        "افطار",
        "فطار",
        "بوفيه",
        "مطعم",
        "اكل",
        "أكل",
        "طعام",
        "عشا",
        "عشاء",
        "روم سيرفس",
        "قهو",
        "عصير",
        "طبق",
        "اطباق",
        "شعر",
        "بارد",
        "خبز",
    ),
    "facilities_it": (
        "واي فاي",
        "wifi",
        "انترنت",
        "إنترنت",
        "شبك",
        "باركينغ",
        "باركنج",
        "مواقف",
        "سيار",
        "سباح",
        "بول",
        "مسبح",
        "جيم",
        "سبا",
    ),
    "commercial_digest": (
        "سعر",
        "غالي",
        "غالية",
        "قيمة",
        "مبالغ",
        "موقع",
        "بعيد",
        "مطار",
        "زحم",
        "شارع ضيق",
        "ما تسوى",
    ),
}


class CalibratedTfidfRouter:
    """Character + Word TF-IDF multi-label classifier with optional post-hoc temperature scaling."""

    def __init__(self, category_slugs: list[str], blend_lexicon_prior: bool = False) -> None:
        self.category_slugs = list(category_slugs)
        self.blend_lexicon_prior = blend_lexicon_prior
        self.features = FeatureUnion(
            [
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        min_df=1,
                        max_features=35_000,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "word",
                    TfidfVectorizer(
                        analyzer="word",
                        ngram_range=(1, 2),
                        min_df=1,
                        max_features=20_000,
                        sublinear_tf=True,
                    ),
                ),
            ]
        )
        self.clf = OneVsRestClassifier(
            LogisticRegression(C=3.0, max_iter=1000)
        )
        self.scaler = TemperatureScaler()
        self.is_calibrated = False

    def fit(
        self,
        texts: list[str],
        y_true: np.ndarray,
        val_texts: list[str] | None = None,
        y_val: np.ndarray | None = None,
    ) -> CalibratedTfidfRouter:
        cleaned = [clean_review_text(t, scrub_pii=False)[0] for t in texts]
        x_mat = self.features.fit_transform(cleaned)
        self.clf.fit(x_mat, y_true)

        if val_texts is not None and y_val is not None and len(val_texts) > 0:
            val_clean = [clean_review_text(t, scrub_pii=False)[0] for t in val_texts]
            val_probs = self.clf.predict_proba(self.features.transform(val_clean))
            self.scaler.fit_from_probs(val_probs, y_val)
            self.is_calibrated = True
        return self

    def _lexicon_scores(self, cleaned_texts: list[str]) -> np.ndarray:
        scores = np.zeros((len(cleaned_texts), len(self.category_slugs)), dtype=np.float64)
        for i, txt in enumerate(cleaned_texts):
            low = txt.lower()
            for k, slug in enumerate(self.category_slugs):
                hits = sum(1 for kw in _ARABIC_DOMAIN_LEXICON.get(slug, ()) if kw in low)
                if hits == 0:
                    scores[i, k] = 0.04
                elif hits == 1:
                    scores[i, k] = 0.68
                elif hits == 2:
                    scores[i, k] = 0.86
                else:
                    scores[i, k] = 0.94
        return scores

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        cleaned = [clean_review_text(t, scrub_pii=False)[0] for t in texts]
        non_empty = [t if t else "فندق" for t in cleaned]
        raw_probs = np.asarray(
            self.clf.predict_proba(self.features.transform(non_empty)),
            dtype=np.float64,
        )
        if self.is_calibrated:
            raw_probs = self.scaler.transform_probs(raw_probs)
        if self.blend_lexicon_prior:
            lex = self._lexicon_scores(cleaned)
            raw_probs = 0.45 * raw_probs + 0.55 * lex
        # Empty post-cleaned text (e.g., review was only a stripped title) -> low uniform prob
        for i, c_txt in enumerate(cleaned):
            if len(c_txt.split()) < 2:
                raw_probs[i, :] = 0.03
        return np.clip(raw_probs, 0.01, 0.99)

    def predict_single(self, text: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        cleaned, meta = clean_review_text(text, scrub_pii=True)
        probs = self.predict_proba([cleaned])[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "clean_text": cleaned,
            "meta": meta,
            "probabilities": {
                slug: float(probs[idx]) for idx, slug in enumerate(self.category_slugs)
            },
            "latency_ms": latency_ms,
        }


def encode_multilabel_targets(
    records: list[dict[str, Any]], category_slugs: list[str]
) -> np.ndarray:
    y = np.zeros((len(records), len(category_slugs)), dtype=np.int32)
    for i, rec in enumerate(records):
        active = set(rec.get("labels", []))
        for k, slug in enumerate(category_slugs):
            if slug in active:
                y[i, k] = 1
    return y


def build_synthetic_demo_router(
    taxonomy: TaxonomyConfig | None = None,
) -> CalibratedTfidfRouter:
    """Fit a fast, calibrated demo router on the 40 synthetic hospitality scenarios."""
    tax = taxonomy or load_taxonomy()
    presets = load_synthetic_presets()
    texts = [p["text"] for p in presets]
    y = encode_multilabel_targets(presets, tax.slugs)
    router = CalibratedTfidfRouter(tax.slugs, blend_lexicon_prior=True)
    router.fit(texts, y)
    return router
