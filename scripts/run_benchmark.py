"""End-to-end Predict-Then-Optimize benchmark runner (predictive F1 + economics + OR regret)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nuzul.config import REPO_ROOT, load_synthetic_presets, load_taxonomy
from nuzul.evaluation.metrics import evaluate_multilabel_predictions
from nuzul.models.tfidf_baseline import CalibratedTfidfRouter, encode_multilabel_targets
from nuzul.or_engine.milp_dispatcher import simulate_shifts_and_regret
from nuzul.or_engine.selective_triage import compute_hybrid_cascade_pareto
from nuzul.replies.drafter import draft_guarded_arabic_reply


def run_synthetic_verification_benchmark() -> dict[str, Any]:
    """Run a self-contained end-to-end verification benchmark on the 40 synthetic scenarios."""
    tax = load_taxonomy()
    presets = load_synthetic_presets()
    texts = [p["text"] for p in presets]
    urgencies = [p["urgency"] for p in presets]
    y_true = encode_multilabel_targets(presets, tax.slugs)

    # Split 24 train / 16 test to exercise out-of-sample evaluation + OR simulation
    train_texts, test_texts = texts[:24], texts[24:]
    y_train, y_test = y_true[:24], y_true[24:]
    test_urg = urgencies[24:]

    tfidf_raw = CalibratedTfidfRouter(tax.slugs, blend_lexicon_prior=False).fit(train_texts, y_train)
    nuzul_demo = CalibratedTfidfRouter(tax.slugs, blend_lexicon_prior=True).fit(train_texts, y_train)

    p_tfidf = tfidf_raw.predict_proba(test_texts)
    p_nuzul = nuzul_demo.predict_proba(test_texts)
    # Simulated cloud LLM arbiter (high-accuracy noisy oracle) for Hybrid Cascade demonstration
    rng = np.random.default_rng(42)
    p_arbiter = np.clip(
        np.where(y_test == 1, rng.uniform(0.72, 0.96, y_test.shape), rng.uniform(0.02, 0.22, y_test.shape)),
        0.01,
        0.99,
    )

    metrics_tfidf = evaluate_multilabel_predictions(y_test, p_tfidf, tax.slugs, n_bootstrap=300)
    metrics_nuzul = evaluate_multilabel_predictions(y_test, p_nuzul, tax.slugs, n_bootstrap=300)
    metrics_arbiter = evaluate_multilabel_predictions(y_test, p_arbiter, tax.slugs, n_bootstrap=300)

    pareto_df = compute_hybrid_cascade_pareto(
        y_true=y_test,
        encoder_prob=p_nuzul,
        arbiter_prob=p_arbiter,
        taxonomy=tax,
        arbiter_usd_per_1k=0.90,
    )

    regret_df = simulate_shifts_and_regret(
        y_true=y_test,
        model_probs_by_name={
            "TF-IDF Floor Baseline": p_tfidf,
            "Nuzul Local Encoder": p_nuzul,
            "Cloud Frontier LLM": p_arbiter,
        },
        urgencies=test_urg,
        taxonomy=tax,
        n_shifts=20,
        tickets_per_shift=10,
        seed=42,
    )

    # Audit reply policy guardrails across all 16 held-out items
    reply_passes = 0
    for idx, p_rec in enumerate(presets[24:]):
        routed = [
            tax.slugs[k] for k in range(len(tax.slugs)) if p_nuzul[idx, k] >= 0.40
        ]
        draft = draft_guarded_arabic_reply(
            guest_text=p_rec["text"],
            routed_slugs=routed,
            urgency=p_rec["urgency"],
            allow_compensation=False,
            prefer_llm=False,
        )
        if draft["verification"]["passed"]:
            reply_passes += 1

    return {
        "predictive_metrics": {
            "tfidf_floor": metrics_tfidf,
            "nuzul_encoder": metrics_nuzul,
            "cloud_llm_reference": metrics_arbiter,
        },
        "hybrid_cascade_pareto": pareto_df.to_dict(orient="records"),
        "or_shift_regret": regret_df.to_dict(orient="records"),
        "reply_policy_pass_rate": round(reply_passes / len(test_texts), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Nuzul AI Predict-Then-Optimize benchmark.")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "data" / "synthetic_benchmark_preview.json",
    )
    args = parser.parse_args()
    summary = run_synthetic_verification_benchmark()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary["or_shift_regret"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
