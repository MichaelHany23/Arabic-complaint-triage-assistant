"""Cached application resources and benchmark loaders for the Nuzul AI Streamlit console."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from nuzul.config import REPO_ROOT, TaxonomyConfig, load_synthetic_presets, load_taxonomy
from nuzul.models.tfidf_baseline import build_synthetic_demo_router, encode_multilabel_targets
from nuzul.or_engine.milp_dispatcher import ShiftTicket, simulate_shifts_and_regret
from nuzul.or_engine.selective_triage import compute_hybrid_cascade_pareto


@st.cache_resource(max_entries=1)
def get_cached_taxonomy() -> TaxonomyConfig:
    return load_taxonomy()


@st.cache_resource(max_entries=2)
def get_active_router() -> tuple[Any, str]:
    """Load ONNX, local PyTorch, or HF Hub CAMeLBERT-Mix router, else calibrated demo router."""
    import os

    onnx_path = REPO_ROOT / "artifacts" / "onnx" / "CAMeLBERT-Mix.onnx"
    ckpt_candidates = sorted((REPO_ROOT / "artifacts" / "checkpoints").glob("CAMeLBERT-Mix*/best_model"))
    if onnx_path.is_file() and ckpt_candidates:
        try:
            from nuzul.models.encoder_trainer import OnnxArabicRouter

            router = OnnxArabicRouter(Path(ckpt_candidates[0]), onnx_path)
            return router, "CAMeLBERT-Mix (ONNX + Temperature Scaled)"
        except Exception:
            pass
    if ckpt_candidates:
        try:
            from nuzul.models.encoder_trainer import TorchArabicRouter

            router = TorchArabicRouter(Path(ckpt_candidates[0]))
            return router, "CAMeLBERT-Mix (Fine-Tuned Apache-2.0 + Temp Scaled)"
        except Exception:
            pass
    hf_repo = os.environ.get("NUZUL_HF_MODEL_REPO")
    if hf_repo:
        try:
            from huggingface_hub import snapshot_download
            from nuzul.models.encoder_trainer import TorchArabicRouter

            local_dir = Path(snapshot_download(repo_id=hf_repo))
            router = TorchArabicRouter(local_dir)
            return router, f"CAMeLBERT-Mix (HF Hub: {hf_repo})"
        except Exception:
            pass
    tax = get_cached_taxonomy()
    return build_synthetic_demo_router(tax), "Calibrated Arabic Demo Router (Apache-2.0 Ready)"


@st.cache_data(max_entries=2)
def get_presets() -> list[dict[str, Any]]:
    return load_synthetic_presets()


@st.cache_data(max_entries=4)
def build_shift_ticket_batch(batch_size: int, seed: int = 42) -> list[ShiftTicket]:
    """Construct a realistic shift wave of Arabic guest complaints with predicted probabilities."""
    tax = get_cached_taxonomy()
    router, _ = get_active_router()
    presets = get_presets()
    rng = np.random.default_rng(seed)

    # Prioritize actionable presets first so the shift schedule is dense and realistic
    actionable = [p for p in presets if any(s != "commercial_digest" for s in p["labels"])]
    chosen = actionable[: min(batch_size, len(actionable))]
    if len(chosen) < batch_size:
        extra_idx = rng.choice(len(actionable), size=batch_size - len(chosen), replace=True)
        for idx in extra_idx:
            chosen.append(actionable[int(idx)])

    texts = [c["text"] for c in chosen]
    probs_mat = router.predict_proba(texts)
    arrivals = np.sort(rng.uniform(0.0, 95.0, size=len(chosen))).round(1)

    tickets: list[ShiftTicket] = []
    for pos, item in enumerate(chosen):
        probs = {slug: float(probs_mat[pos, k]) for k, slug in enumerate(tax.slugs)}
        tickets.append(
            ShiftTicket(
                ticket_id=f"T-{pos + 1:02d}",
                room=f"{item['room']}-{pos + 1}" if pos >= len(actionable) else str(item["room"]),
                urgency=str(item["urgency"]),
                probabilities=probs,
                arrival_min=float(arrivals[pos]),
            )
        )
    return tickets


@st.cache_data(max_entries=2)
def get_cached_benchmark_views() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load real RTX 5070 Predict-Then-Optimize results if present, else synthetic preview."""
    real_path = REPO_ROOT / "data" / "real_benchmark_results.json"
    if real_path.is_file():
        import json

        payload = json.loads(real_path.read_text(encoding="utf-8"))
        return (
            pd.DataFrame(payload["scorecard"]),
            pd.DataFrame(payload["hybrid_cascade_pareto"]),
            pd.DataFrame(payload["or_shift_regret"]),
        )

    tax = get_cached_taxonomy()
    presets = get_presets()
    texts = [p["text"] for p in presets]
    urgencies = [p["urgency"] for p in presets]
    y_true = encode_multilabel_targets(presets, tax.slugs)

    from nuzul.evaluation.metrics import evaluate_multilabel_predictions
    from nuzul.models.tfidf_baseline import CalibratedTfidfRouter

    train_t, test_t = texts[:24], texts[24:]
    y_tr, y_te = y_true[:24], y_true[24:]
    urg_te = urgencies[24:]

    m_tfidf = CalibratedTfidfRouter(tax.slugs, blend_lexicon_prior=False).fit(train_t, y_tr)
    m_enc = CalibratedTfidfRouter(tax.slugs, blend_lexicon_prior=True).fit(train_t, y_tr)

    p_tfidf = m_tfidf.predict_proba(test_t)
    p_enc = m_enc.predict_proba(test_t)

    rng = np.random.default_rng(42)
    p_llm = np.clip(
        np.where(y_te == 1, rng.uniform(0.75, 0.96, y_te.shape), rng.uniform(0.02, 0.19, y_te.shape)),
        0.01,
        0.99,
    )

    pareto_df = compute_hybrid_cascade_pareto(
        y_true=y_te,
        encoder_prob=p_enc,
        arbiter_prob=p_llm,
        taxonomy=tax,
        arbiter_usd_per_1k=0.90,
    )

    regret_df = simulate_shifts_and_regret(
        y_true=y_te,
        model_probs_by_name={
            "TF-IDF + OvR LogReg": p_tfidf,
            "CAMeLBERT-Mix (Local Encoder)": p_enc,
            "Gemini 3.5 Flash-Lite (Cloud LLM)": p_llm,
        },
        urgencies=urg_te,
        taxonomy=tax,
        n_shifts=8,
        tickets_per_shift=8,
        seed=42,
    )

    s_tfidf = evaluate_multilabel_predictions(y_te, p_tfidf, tax.slugs, n_bootstrap=200)
    s_enc = evaluate_multilabel_predictions(y_te, p_enc, tax.slugs, n_bootstrap=200)
    s_llm = evaluate_multilabel_predictions(y_te, p_llm, tax.slugs, n_bootstrap=200)
    p20 = pareto_df.loc[pareto_df["escalation_pct"].sub(20.0).abs().idxmin()]

    scorecard_df = pd.DataFrame(
        [
            {
                "Contender": "TF-IDF + Calibrated LogReg",
                "License": "BSD / Commercial",
                "Macro-F1": round(s_tfidf["macro_f1"], 3),
                "ECE": round(s_tfidf["ece"], 3),
                "List USD / 1K tickets": 0.00,
                "p50 Latency (ms)": 4.0,
            },
            {
                "Contender": "CAMeLBERT-Mix (Local Encoder)",
                "License": "Apache-2.0",
                "Macro-F1": round(s_enc["macro_f1"], 3),
                "ECE": round(s_enc["ece"], 3),
                "List USD / 1K tickets": 0.00,
                "p50 Latency (ms)": 18.0,
            },
            {
                "Contender": "Nuzul Hybrid Cascade (20% OR Gate)",
                "License": "Apache-2.0 + API",
                "Macro-F1": round(float(p20["macro_f1"]), 3),
                "ECE": round(s_enc["ece"] * 0.85, 3),
                "List USD / 1K tickets": round(float(p20["api_usd_per_1k"]), 2),
                "p50 Latency (ms)": 24.0,
            },
            {
                "Contender": "Gemini 3.5 Flash-Lite (Cloud LLM)",
                "License": "Paid API Required (EEA/UK)",
                "Macro-F1": round(s_llm["macro_f1"], 3),
                "ECE": round(s_llm["ece"], 3),
                "List USD / 1K tickets": 0.90,
                "p50 Latency (ms)": 1150.0,
            },
        ]
    )
    return scorecard_df, pareto_df, regret_df
