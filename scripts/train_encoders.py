"""CLI entrypoint to fine-tune CAMeLBERT-Mix & MARBERTv2 on RTX 5070 (8GB) and export ONNX."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nuzul.config import REPO_ROOT, load_experiments_config, load_taxonomy
from nuzul.models.encoder_trainer import export_encoder_to_onnx, train_arabic_encoder
from nuzul.models.tfidf_baseline import encode_multilabel_targets


def _load_annotated_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return [r for r in rows if r.get("annotated", True)]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune CAMeLBERT-Mix or MARBERTv2 on annotated HARD splits."
    )
    parser.add_argument(
        "--encoder",
        choices=["production", "research_ablation"],
        default="production",
        help="production = CAMeLBERT-Mix (Apache-2.0); research_ablation = MARBERTv2.",
    )
    parser.add_argument(
        "--train-file",
        type=Path,
        default=REPO_ROOT / "data" / "processed" / "train_active.jsonl",
    )
    parser.add_argument(
        "--val-file",
        type=Path,
        default=REPO_ROOT / "data" / "processed" / "calibration_val.jsonl",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--export-onnx", action="store_true")
    args = parser.parse_args()

    tax = load_taxonomy()
    exp = load_experiments_config()["encoders"][args.encoder]

    train_recs = _load_annotated_jsonl(args.train_file)
    val_recs = _load_annotated_jsonl(args.val_file)

    y_train = encode_multilabel_targets(train_recs, tax.slugs)
    y_val = encode_multilabel_targets(val_recs, tax.slugs)

    out_dir = REPO_ROOT / "artifacts" / "checkpoints" / f"{exp['name']}_seed{args.seed}"
    summary = train_arabic_encoder(
        model_hub_id=str(exp["hf_hub_id"]),
        train_texts=[r["text"] for r in train_recs],
        y_train=y_train,
        val_texts=[r["text"] for r in val_recs],
        y_val=y_val,
        category_slugs=tax.slugs,
        output_dir=out_dir,
        max_length=int(exp["max_length"]),
        batch_size=int(exp["batch_size"]),
        learning_rate=float(exp["learning_rate"]),
        epochs=int(exp["epochs"]),
        fp16=bool(exp["fp16"]),
        seed=args.seed,
    )

    if args.export_onnx and bool(exp["commercial_allowed"]):
        onnx_path = REPO_ROOT / "artifacts" / "onnx" / f"{exp['name']}.onnx"
        export_encoder_to_onnx(
            Path(summary["best_dir"]), onnx_path, max_length=int(exp["max_length"])
        )
        summary["onnx_path"] = str(onnx_path)

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
