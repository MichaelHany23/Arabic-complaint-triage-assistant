"""Tests for Arabic reply policy guardrails, calibration, and synthetic router pipeline."""

from __future__ import annotations

import numpy as np

from nuzul.config import load_synthetic_presets, load_taxonomy
from nuzul.evaluation.metrics import compute_list_price_usd_per_1k, evaluate_multilabel_predictions
from nuzul.models.calibration import TemperatureScaler
from nuzul.models.tfidf_baseline import build_synthetic_demo_router, encode_multilabel_targets
from nuzul.replies.drafter import draft_guarded_arabic_reply
from nuzul.replies.verifier import verify_arabic_reply


def test_verifier_blocks_unauthorized_refunds_and_missing_departments() -> None:
    bad_reply = (
        "ضيفنا الكريم نعتذر عن عطل التكييف وسنقدم لكم تعويض وخصم 50% وليلة مجانية في زيارتكم القادمة."
    )
    audit = verify_arabic_reply(
        bad_reply,
        routed_slugs=["maintenance", "housekeeping"],
        allow_compensation=False,
    )
    assert audit["passed"] is False
    assert len(audit["unauthorized_compensation_hits"]) >= 2
    assert "housekeeping" in audit["missing_departments"]


def test_modular_drafter_passes_guardrails_across_all_40_synthetic_scenarios() -> None:
    presets = load_synthetic_presets()
    assert len(presets) == 40
    for item in presets:
        draft = draft_guarded_arabic_reply(
            guest_text=item["text"],
            routed_slugs=item["labels"],
            urgency=item["urgency"],
            allow_compensation=False,
            prefer_llm=False,
        )
        assert draft["verification"]["passed"] is True, (
            f"Preset {item['id']} failed guardrail audit: {draft['verification']}"
        )


def test_demo_router_and_temperature_scaler_end_to_end() -> None:
    tax = load_taxonomy()
    presets = load_synthetic_presets()
    router = build_synthetic_demo_router(tax)

    pred = router.predict_single(presets[0]["text"])
    assert pred["probabilities"]["maintenance"] > 0.50
    assert pred["probabilities"]["housekeeping"] > 0.50
    assert pred["probabilities"]["commercial_digest"] < 0.25

    y_true = encode_multilabel_targets(presets, tax.slugs)
    y_prob = router.predict_proba([p["text"] for p in presets])
    scaler = TemperatureScaler().fit_from_probs(y_prob, y_true)
    cal_prob = scaler.transform_probs(y_prob)
    assert cal_prob.shape == y_true.shape
    assert np.all((cal_prob > 0.0) & (cal_prob < 1.0))

    metrics = evaluate_multilabel_predictions(y_true, cal_prob, tax.slugs, n_bootstrap=100)
    assert metrics["macro_f1"] > 0.75

    econ = compute_list_price_usd_per_1k(
        total_input_tokens=500_000,
        total_output_tokens=300_000,
        n_reviews=1000,
        input_usd_per_1m=0.30,
        output_usd_per_1m=2.50,
    )
    assert econ["usd_per_1k_reviews"] == 0.90
