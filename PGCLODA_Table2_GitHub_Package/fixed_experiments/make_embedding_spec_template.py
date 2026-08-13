from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common import DEFAULT_RESULT_DIR


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create an embedding spec template for strict fold-specific evaluation."
    )
    parser.add_argument(
        "--split-root",
        type=Path,
        default=DEFAULT_RESULT_DIR / "strict_cv",
        help="Output directory made by prepare_strict_cv_splits.py.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_RESULT_DIR / "embedding_spec_template.csv",
    )
    parser.add_argument(
        "--label",
        default="PGCLODA",
        help="Experiment label, e.g. PGCLODA, w/o GCN, dim=128, threshold=0.4.",
    )
    parser.add_argument(
        "--embedding-root",
        type=Path,
        default=DEFAULT_RESULT_DIR / "strict_embeddings",
        help="Root where fold-specific embeddings will be saved.",
    )
    parser.add_argument(
        "--embedding-name",
        default="embedding.txt",
        help="Embedding filename inside each repeat/fold directory.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Optional torch device appended to every TrainEmbeddingCommand, e.g. cuda:1.",
    )
    parser.add_argument(
        "--train-extra-args",
        default="",
        help=(
            "Extra arguments appended to every train_embedding_corrected.py command, "
            'for example: "--hidden-dim 32" or "--threshold 0.5".'
        ),
    )
    args = parser.parse_args()

    rows = []
    for repeat_dir in sorted(args.split_root.glob("repeat_*")):
        repeat = int(repeat_dir.name.split("_")[1])
        for fold_dir in sorted(repeat_dir.glob("fold_*")):
            fold = int(fold_dir.name.split("_")[1])
            embedding_path = (
                args.embedding_root
                / args.label.replace(" ", "_")
                / f"repeat_{repeat}"
                / f"fold_{fold}"
                / args.embedding_name
            )
            extra_args = f" {args.train_extra_args.strip()}" if args.train_extra_args.strip() else ""
            rows.append(
                {
                    "Label": args.label,
                    "Repeat": repeat,
                    "Fold": fold,
                    "EmbeddingPath": str(embedding_path),
                    "TrainEmbeddingCommand": (
                        "python fixed_experiments/train_embedding_corrected.py "
                        f"--heldout-peptide-disease-pairs {fold_dir / 'heldout_positive_edges.csv'} "
                        f"--output {embedding_path}"
                        + (f" --device {args.device}" if args.device else "")
                        + extra_args
                    ),
                }
            )

    if not rows:
        raise RuntimeError(f"No repeat/fold directories found under {args.split_root}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"Saved embedding spec template to: {args.output}")


if __name__ == "__main__":
    main()
