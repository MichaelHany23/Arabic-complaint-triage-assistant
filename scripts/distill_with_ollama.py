"""Local Ollama Teacher-Student Distillation & Evaluation pipeline (RTX 5070 8GB).

Uses Ollama's native structured JSON schema (`/api/chat` with `format`) and `think=False`
to auto-label `calibration_val.jsonl` and `train_active.jsonl` privately on-device with
zero cloud API cost, and evaluates the Teacher directly against human-labeled `pilot_50.jsonl`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nuzul.config import REPO_ROOT, load_taxonomy
from nuzul.evaluation.metrics import evaluate_multilabel_predictions
from nuzul.models.tfidf_baseline import encode_multilabel_targets

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"

JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "housekeeping": {"type": "number"},
        "maintenance": {"type": "number"},
        "front_desk": {"type": "number"},
        "food_beverage": {"type": "number"},
        "facilities_it": {"type": "number"},
        "commercial_digest": {"type": "number"},
        "urgency": {"type": "string", "enum": ["critical", "standard", "digest"]},
    },
    "required": [
        "housekeeping",
        "maintenance",
        "front_desk",
        "food_beverage",
        "facilities_it",
        "commercial_digest",
        "urgency",
    ],
}

SYSTEM_PROMPT = """You are a senior Arabic hotel operations triage classifier for MENA hospitality.
Read an Arabic hotel guest review (MSA, Egyptian, Gulf, Levantine, or mixed AR/EN) and output a JSON object with calibrated probabilities (0.0 to 1.0) for each of the 6 departments plus urgency:

1. housekeeping: room/bathroom cleanliness, dirty sheets/towels/carpet, bad odors/smell, cigarette smoke, pests, missing toiletries/pillows, uncleaned room.
2. maintenance: broken/noisy/leaking AC, plumbing/drain clog, no hot water, weak water pressure, broken furniture/lamp/TV/lock/elevator/fridge, poor sound insulation/window seal.
3. front_desk: rude/unhelpful reception staff, slow check-in/check-out, wrong room/view vs booking, misleading photos, billing/credit-card errors, unanswered phone/concierge requests, delayed luggage.
4. food_beverage: cold/stale/poor-variety breakfast or dinner buffet, dirty dishes/tables, hair in food, slow room-service food delivery, rude restaurant waiter.
5. facilities_it: slow/broken Wi-Fi/internet, car parking issues, closed or poorly maintained pool/gym/spa.
6. commercial_digest: overpriced / poor value for money ("غالي") OR bad geographic location / far from airport/downtown/Haram.

CRITICAL RULES:
- Multi-label: set >= 0.70 for EVERY department that has a concrete complaint in the text, and <= 0.05 for unrelated departments.
- Praise + complaint mixed: score ONLY the defect department(s) high; NEVER score praised departments high.
- Pure praise, "لا شيء", or vague unspecific rants ("فندق سيئ جداً"): score ALL 6 departments <= 0.05 and urgency = "digest".
- Urgency: "critical" for active in-stay emergencies (broken AC, leak/flood, no hot water, pests, locked out, severe hygiene/billing hold); "standard" for routine operational issues; "digest" for price/location only or non-actionable reviews.

Examples:
Review: "المكيف ينقط موية والفرش صار مبلول وريحته رطوبة"
JSON: {"housekeeping": 0.92, "maintenance": 0.96, "front_desk": 0.02, "food_beverage": 0.01, "facilities_it": 0.01, "commercial_digest": 0.01, "urgency": "critical"}

Review: "الاستقبال قمة بالذوق بس الواي فاي بالغرفة مقطوع تماماً"
JSON: {"housekeeping": 0.01, "maintenance": 0.02, "front_desk": 0.02, "food_beverage": 0.01, "facilities_it": 0.95, "commercial_digest": 0.01, "urgency": "standard"}

Review: "السعر مبالغ فيه والموقع بعيد عن وسط المدينة"
JSON: {"housekeeping": 0.01, "maintenance": 0.01, "front_desk": 0.01, "food_beverage": 0.01, "facilities_it": 0.01, "commercial_digest": 0.95, "urgency": "digest"}

Review: "تجربة سيئة للغاية ولا أنصح به أبداً"
JSON: {"housekeeping": 0.03, "maintenance": 0.03, "front_desk": 0.03, "food_beverage": 0.01, "facilities_it": 0.01, "commercial_digest": 0.02, "urgency": "digest"}
"""


def classify_review_ollama(
    client: httpx.Client,
    model: str,
    text: str,
    slugs: list[str],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Review:\n{text}\n\nReturn JSON:"},
        ],
        "format": JSON_SCHEMA,
        "stream": False,
        "think": False,
        "keep_alive": "15m",
        "options": {
            "temperature": 0.0,
            "num_ctx": 2048,
            "num_predict": 140,
        },
    }
    resp = client.post(OLLAMA_URL, json=payload)
    resp.raise_for_status()
    data = resp.json()
    raw_content = data["message"]["content"]
    parsed = json.loads(raw_content)

    probs = {
        s: round(float(min(0.99, max(0.01, float(parsed.get(s, 0.02))))), 4) for s in slugs
    }
    urgency = str(parsed.get("urgency", "standard"))
    if urgency not in {"critical", "standard", "digest"}:
        urgency = "standard"

    return {
        "probabilities": probs,
        "urgency": urgency,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "prompt_eval_count": int(data.get("prompt_eval_count", 0)),
        "eval_count": int(data.get("eval_count", 0)),
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _save_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )


def evaluate_teacher_on_pilot(model: str, pilot_path: Path, out_cache: Path) -> dict[str, Any]:
    tax = load_taxonomy()
    slugs = tax.slugs
    recs = [r for r in _load_jsonl(pilot_path) if r.get("annotated")]
    y_true = encode_multilabel_targets(recs, slugs)

    preds_list: list[dict[str, Any]] = []
    prob_rows: list[list[float]] = []
    latencies: list[float] = []

    with httpx.Client(timeout=120.0) as client:
        for i, rec in enumerate(recs, start=1):
            out = classify_review_ollama(client, model=model, text=rec["text"], slugs=slugs)
            preds_list.append({"id": rec["id"], **out})
            prob_rows.append([out["probabilities"][s] for s in slugs])
            latencies.append(out["latency_ms"])
            if i % 10 == 0 or i == len(recs):
                print(
                    f"[pilot_eval] {i}/{len(recs)} done | median latency={np.median(latencies):.0f}ms",
                    flush=True,
                )

    y_prob = np.asarray(prob_rows, dtype=np.float64)
    metrics = evaluate_multilabel_predictions(y_true, y_prob, slugs, thresholds=0.50, n_bootstrap=500)
    summary = {
        "teacher_model": model,
        "evaluated_items": len(recs),
        "p50_latency_ms": round(float(np.median(latencies)), 1),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 1),
        "metrics": metrics,
        "predictions": preds_list,
    }
    out_cache.parent.mkdir(parents=True, exist_ok=True)
    out_cache.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def distill_split(
    model: str,
    split_path: Path,
    max_items: int | None = None,
    threshold: float = 0.50,
    save_every: int = 25,
) -> dict[str, Any]:
    tax = load_taxonomy()
    slugs = tax.slugs
    recs = _load_jsonl(split_path)
    target_limit = min(len(recs), max_items) if max_items else len(recs)

    t_start = time.perf_counter()
    newly_labeled = 0
    latencies: list[float] = []

    with httpx.Client(timeout=120.0) as client:
        for idx in range(target_limit):
            rec = recs[idx]
            if rec.get("annotated") and rec.get("teacher_model") == model:
                continue
            out = classify_review_ollama(client, model=model, text=rec["text"], slugs=slugs)
            probs = out["probabilities"]
            labels = [s for s in slugs if probs[s] >= threshold]
            rec["labels"] = labels
            rec["teacher_probs"] = probs
            rec["teacher_model"] = model
            rec["urgency"] = "digest" if not labels else out["urgency"]
            rec["annotated"] = True
            newly_labeled += 1
            latencies.append(out["latency_ms"])

            if newly_labeled % save_every == 0:
                _save_jsonl(split_path, recs)
                elapsed = time.perf_counter() - t_start
                rate = newly_labeled / max(elapsed, 0.1)
                rem = target_limit - (idx + 1)
                eta = rem / max(rate, 0.01)
                print(
                    f"[{split_path.name}] {idx + 1}/{target_limit} "
                    f"({rate:.2f} rev/s, p50={np.median(latencies):.0f}ms, ETA={eta:.0f}s)",
                    flush=True,
                )

    _save_jsonl(split_path, recs)
    total_done = sum(1 for r in recs[:target_limit] if r.get("annotated"))
    return {
        "split": split_path.name,
        "target_limit": target_limit,
        "annotated_count": total_done,
        "newly_labeled": newly_labeled,
        "p50_latency_ms": round(float(np.median(latencies)), 1) if latencies else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill Arabic triage labels using local Ollama.")
    parser.add_argument("--model", default="qwen2.5:7b", help="Local Ollama model tag.")
    parser.add_argument("--eval-pilot", action="store_true", help="Evaluate teacher on human pilot_50.")
    parser.add_argument("--val-limit", type=int, default=300, help="Max calibration_val rows to label.")
    parser.add_argument("--train-limit", type=int, default=1250, help="Max train_active rows to label.")
    parser.add_argument("--skip-distill", action="store_true", help="Only run --eval-pilot.")
    args = parser.parse_args()

    proc = REPO_ROOT / "data" / "processed"
    if args.eval_pilot:
        cache_path = REPO_ROOT / "artifacts" / "llm_cache" / f"ollama_pilot50_{args.model.replace(':', '_')}.json"
        res = evaluate_teacher_on_pilot(args.model, proc / "pilot_50.jsonl", cache_path)
        print(
            json.dumps(
                {
                    "teacher_model": res["teacher_model"],
                    "p50_latency_ms": res["p50_latency_ms"],
                    "macro_f1": res["metrics"]["macro_f1"],
                    "micro_f1": res["metrics"]["micro_f1"],
                    "per_class_f1": res["metrics"]["per_class_f1"],
                },
                indent=2,
            ),
            flush=True,
        )

    if not args.skip_distill:
        val_stats = distill_split(args.model, proc / "calibration_val.jsonl", max_items=args.val_limit)
        print(json.dumps(val_stats, indent=2), flush=True)
        train_stats = distill_split(args.model, proc / "train_active.jsonl", max_items=args.train_limit)
        print(json.dumps(train_stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
