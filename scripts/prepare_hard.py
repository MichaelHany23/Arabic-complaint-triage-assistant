"""CLI to clean HARD unbalanced UTF-16 TSV and produce hotel-disjoint labeling splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nuzul.config import REPO_ROOT, load_experiments_config
from nuzul.data.hard_pipeline import load_hard_tsv, prepare_hard_splits


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean HARD Arabic hotel reviews and create zero-leakage hotel-disjoint splits."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=REPO_ROOT / "data" / "raw" / "unbalanced-reviews.txt",
        help="Path to HARD UTF-16 tab-separated file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data" / "processed",
        help="Directory for gitignored cleaned JSONL splits.",
    )
    args = parser.parse_args()

    exp_cfg = load_experiments_config()["project"]
    df = load_hard_tsv(args.input)
    stats = prepare_hard_splits(
        df=df,
        output_dir=args.output_dir,
        gold_test_size=int(exp_cfg["gold_test_size"]),
        calibration_val_size=int(exp_cfg["calibration_val_size"]),
        train_target_size=int(exp_cfg["train_target_size"]),
        consistency_overlap=int(exp_cfg["self_consistency_overlap"]),
        seed=int(exp_cfg["seeds"][0]),
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
