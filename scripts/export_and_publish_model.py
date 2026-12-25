"""Export fine-tuned CAMeLBERT-Mix to CPU ONNX and optionally publish to Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nuzul.config import REPO_ROOT, load_synthetic_presets
from nuzul.models.encoder_trainer import OnnxArabicRouter, export_encoder_to_onnx


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export Apache-2.0 CAMeLBERT-Mix to ONNX CPU and benchmark CPU latency."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=REPO_ROOT / "artifacts" / "checkpoints" / "CAMeLBERT-Mix_seed42" / "best_model",
    )
    parser.add_argument(
        "--onnx-out",
        type=Path,
        default=REPO_ROOT / "artifacts" / "onnx" / "CAMeLBERT-Mix.onnx",
    )
    parser.add_argument(
        "--push-repo",
        type=str,
        default=None,
        help="Optional Hugging Face Hub repo ID (e.g. MichaelHany23/nuzul-camelbert-mix).",
    )
    args = parser.parse_args()

    out_path = export_encoder_to_onnx(args.checkpoint, args.onnx_out, max_length=192)
    router = OnnxArabicRouter(args.checkpoint, out_path, max_length=192)

    presets = load_synthetic_presets()[:20]
    texts = [p["text"] for p in presets]
    # Warm-up
    _ = router.predict_proba([texts[0]])

    latencies_ms: list[float] = []
    for txt in texts:
        t0 = time.perf_counter()
        _ = router.predict_proba([txt])
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    latencies_ms.sort()
    summary = {
        "onnx_path": str(out_path),
        "onnx_size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
        "cpu_p50_latency_ms": round(latencies_ms[len(latencies_ms) // 2], 2),
        "cpu_p95_latency_ms": round(latencies_ms[int(0.95 * len(latencies_ms))], 2),
    }

    if args.push_repo:
        from huggingface_hub import HfApi

        token = os.environ.get("HF_TOKEN")
        api = HfApi(token=token)
        api.create_repo(repo_id=args.push_repo, repo_type="model", exist_ok=True)
        api.upload_folder(
            folder_path=str(args.checkpoint),
            repo_id=args.push_repo,
            repo_type="model",
            commit_message="Upload fine-tuned Apache-2.0 CAMeLBERT-Mix + temperature scaling",
        )
        summary["hf_hub_repo"] = f"https://huggingface.co/{args.push_repo}"

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
