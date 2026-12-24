"""Full real Predict-Then-Optimize benchmark on human-labeled pilot_50 HARD reviews.

Evaluates TF-IDF, distilled CAMeLBERT-Mix (Apache-2.0), distilled MARBERTv2 (Research-Only),
local Ollama Qwen3.5-4B, local Ollama Qwen3-8B Teacher, and the Nuzul Hybrid Cascade
across Macro-F1, Micro-F1, ECE calibration, latency, and HiGHS MILP shift regret.

Saves ONLY aggregated metrics (zero raw HARD review text) to `data/real_benchmark_results.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.special import expit
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nuzul.config import REPO_ROOT, load_taxonomy
from nuzul.data.cleaning import clean_review_text
from nuzul.evaluation.metrics import evaluate_multilabel_predictions
from nuzul.models.tfidf_baseline import CalibratedTfidfRouter, encode_multilabel_targets
from nuzul.or_engine.milp_dispatcher import simulate_shifts_and_regret
from nuzul.or_engine.selective_triage import compute_hybrid_cascade_pareto


def _load_annotated_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return [r for r in rows if r.get("annotated")]


def _predict_hf_encoder(
    best_dir: Path,
    texts: list[str],
    max_length: int = 192,
) -> tuple[np.ndarray, float]:
    """Run temperature-scaled inference and measure per-ticket p50 latency (ms)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(best_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(best_dir)).to(device)
    model.eval()

    cal = json.loads((best_dir / "temperature_scaling.json").read_text(encoding="utf-8"))
    temps = np.asarray(cal["temperatures"], dtype=np.float64)

    cleaned = [clean_review_text(t, scrub_pii=False)[0] for t in texts]
    all_logits: list[np.ndarray] = []
    latencies_ms: list[float] = []

    with torch.no_grad():
        # Warm-up pass
        warm = tokenizer([cleaned[0]], padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
        _ = model(**warm)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        for txt in cleaned:
            t0 = time.perf_counter()
            enc = tokenizer([txt], padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
            logits = model(**enc).logits.detach().cpu().numpy()[0]
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            all_logits.append(logits)

    logits_mat = np.asarray(all_logits, dtype=np.float64)
    probs = expit(logits_mat / temps[None, :])
    return np.clip(probs, 0.01, 0.99), round(float(np.median(latencies_ms)), 2)


def _load_ollama_cache(cache_path: Path, slugs: list[str]) -> tuple[np.ndarray, float]:
    data = json.loads(cache_path.read_text(encoding="utf-8"))
    prob_mat = np.asarray(
        [[p["probabilities"][s] for s in slugs] for p in data["predictions"]],
        dtype=np.float64,
    )
    return prob_mat, float(data["p50_latency_ms"])


def main() -> None:
    tax = load_taxonomy()
    slugs = tax.slugs
    proc = REPO_ROOT / "data" / "processed"
    ckpt_root = REPO_ROOT / "artifacts" / "checkpoints"
    cache_root = REPO_ROOT / "artifacts" / "llm_cache"

    pilot_recs = _load_annotated_jsonl(proc / "pilot_50.jsonl")
    val_recs = _load_annotated_jsonl(proc / "calibration_val.jsonl")
    train_recs = _load_annotated_jsonl(proc / "train_active.jsonl")

    test_texts = [r["text"] for r in pilot_recs]
    test_urg = [str(r.get("urgency", "standard")) for r in pilot_recs]
    y_test = encode_multilabel_targets(pilot_recs, slugs)

    # 1. TF-IDF + Calibrated OvR LogReg trained on distilled train + calibrated on val
    y_train = encode_multilabel_targets(train_recs, slugs)
    y_val = encode_multilabel_targets(val_recs, slugs)
    tfidf = CalibratedTfidfRouter(slugs, blend_lexicon_prior=False).fit(
        [r["text"] for r in train_recs],
        y_train,
        val_texts=[r["text"] for r in val_recs],
        y_val=y_val,
    )
    t0 = time.perf_counter()
    p_tfidf = tfidf.predict_proba(test_texts)
    tfidf_lat = round(((time.perf_counter() - t0) * 1000.0) / max(len(test_texts), 1), 2)

    # 2. Distilled CAMeLBERT-Mix (Apache-2.0 Production Student)
    camel_dir = ckpt_root / "CAMeLBERT-Mix_seed42" / "best_model"
    p_camel, camel_lat = _predict_hf_encoder(camel_dir, test_texts)

    # 3. Distilled MARBERTv2 (Research-Only Offline Ablation Student)
    marbert_dir = ckpt_root / "MARBERTv2_seed42" / "best_model"
    p_marbert, marbert_lat = _predict_hf_encoder(marbert_dir, test_texts)

    # 4. Local Ollama Qwen3.5-4B & Qwen3-8B Teacher
    p_qwen4, qwen4_lat = _load_ollama_cache(cache_root / "ollama_pilot50_qwen3.5_4b.json", slugs)
    p_qwen8, qwen8_lat = _load_ollama_cache(cache_root / "ollama_pilot50_qwen3_8b.json", slugs)

    # 5. Hybrid Cascade Pareto (CAMeLBERT-Mix + OR Selective Escalation -> Qwen3-8B Teacher)
    # Using equivalent hosted API list-price reference ($0.38/1K Groq 120B or $0.90/1K Gemini 3.5 Flash-Lite)
    pareto_df = compute_hybrid_cascade_pareto(
        y_true=y_test,
        encoder_prob=p_camel,
        arbiter_prob=p_qwen8,
        taxonomy=tax,
        arbiter_usd_per_1k=0.90,
    )

    # Construct 20% OR Hybrid Cascade probability matrix for shift regret evaluation
    fn_vec = np.asarray([c.fn_cost for c in tax.categories], dtype=np.float64)
    fp_vec = np.asarray([c.fp_cost for c in tax.categories], dtype=np.float64)
    camel_risks = np.minimum(p_camel * fn_vec[None, :], (1.0 - p_camel) * fp_vec[None, :]).sum(axis=1)
    top20 = np.argsort(-camel_risks)[: int(round(0.20 * len(y_test)))]
    esc_mask = np.zeros(len(y_test), dtype=bool)
    esc_mask[top20] = True
    p_cascade = np.where(esc_mask[:, None], p_qwen8, p_camel)
    cascade_lat = round(0.80 * camel_lat + 0.20 * qwen8_lat, 2)

    # 6. Predict-Then-Optimize Monte Carlo Shift Simulation (HiGHS MILP)
    regret_df = simulate_shifts_and_regret(
        y_true=y_test,
        model_probs_by_name={
            "TF-IDF + Calibrated LogReg": p_tfidf,
            "CAMeLBERT-Mix (Apache-2.0 Student)": p_camel,
            "MARBERTv2 (Research-Only Student)": p_marbert,
            "Qwen3.5-4B (Local 8GB LLM)": p_qwen4,
            "Qwen3-8B (Local 8GB Teacher)": p_qwen8,
            "Nuzul Hybrid Cascade (20% OR Gate)": p_cascade,
        },
        urgencies=test_urg,
        taxonomy=tax,
        n_shifts=30,
        tickets_per_shift=10,
        seed=42,
    )

    contender_specs = [
        ("TF-IDF + Calibrated LogReg", "BSD / Commercial", p_tfidf, tfidf_lat, 0.00),
        ("CAMeLBERT-Mix (Apache-2.0 Student)", "Apache-2.0", p_camel, camel_lat, 0.00),
        ("MARBERTv2 (Research-Only Student)", "Research-Only (Offline)", p_marbert, marbert_lat, 0.00),
        ("Nuzul Hybrid Cascade (20% OR Gate)", "Apache-2.0 + Local/API", p_cascade, cascade_lat, 0.18),
        ("Qwen3.5-4B (Local 8GB LLM)", "Apache-2.0 (Local GGUF)", p_qwen4, qwen4_lat, 0.00),
        ("Qwen3-8B (Local 8GB Teacher)", "Apache-2.0 (Local GGUF)", p_qwen8, qwen8_lat, 0.90),
    ]

    scorecard_rows: list[dict[str, Any]] = []
    detailed_metrics: dict[str, Any] = {}
    for name, lic, probs, lat_ms, usd_ref in contender_specs:
        m = evaluate_multilabel_predictions(y_test, probs, slugs, thresholds=0.50, n_bootstrap=500)
        detailed_metrics[name] = m
        scorecard_rows.append(
            {
                "Contender": name,
                "License": lic,
                "Macro-F1": round(m["macro_f1"], 3),
                "Micro-F1": round(m["micro_f1"], 3),
                "ECE": round(m["ece"], 3),
                "List USD / 1K tickets": usd_ref,
                "p50 Latency (ms)": lat_ms,
            }
        )

    out_payload = {
        "evaluation_split": "pilot_50_human_hard",
        "evaluation_count": len(pilot_recs),
        "distilled_train_count": len(train_recs),
        "distilled_val_count": len(val_recs),
        "teacher_model": "qwen3:8b",
        "hardware": "NVIDIA GeForce RTX 5070 Laptop GPU (8 GB VRAM)",
        "scorecard": scorecard_rows,
        "detailed_metrics": detailed_metrics,
        "hybrid_cascade_pareto": pareto_df.to_dict(orient="records"),
        "or_shift_regret": regret_df.to_dict(orient="records"),
    }

    out_path = REPO_ROOT / "data" / "real_benchmark_results.json"
    out_path.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(scorecard_rows, indent=2, ensure_ascii=False))
    print("\n--- Predict-Then-Optimize HiGHS MILP Shift Regret ---")
    print(regret_df.to_string(index=False))


if __name__ == "__main__":
    main()
