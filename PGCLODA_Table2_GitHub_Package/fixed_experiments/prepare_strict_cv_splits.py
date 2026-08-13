from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import (
    DEFAULT_RESULT_DIR,
    add_common_arguments,
    load_dataset5,
    make_labeled_pairs,
    save_json,
)


def stratified_indices(labels: np.ndarray, folds: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(labels == 1)
    neg = np.flatnonzero(labels == 0)
    rng.shuffle(pos)
    rng.shuffle(neg)
    pos_parts = np.array_split(pos, folds)
    neg_parts = np.array_split(neg, folds)
    return [np.concatenate([pos_parts[i], neg_parts[i]]) for i in range(folds)]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare fixed corrected samples and strict repeated CV splits."
    )
    add_common_arguments(parser)
    parser.add_argument(
        "--negative-ratio",
        type=int,
        default=1,
        help="Candidate negatives per positive. Table 2/Figure 5/Table 3/Figure 7/8 use 1.",
    )
    parser.add_argument(
        "--prefix",
        default="strict_cv",
        help="Output prefix under result-dir.",
    )
    args = parser.parse_args()

    ds = load_dataset5()
    pairs, labels = make_labeled_pairs(
        ds.peptide_disease,
        negative_ratio=args.negative_ratio,
        seed=args.seed,
    )

    split_root = Path(args.result_dir) / args.prefix
    split_root.mkdir(parents=True, exist_ok=True)

    pair_rows = []
    for pair_id, ((pep_idx, dis_idx), label) in enumerate(zip(pairs, labels)):
        pair_rows.append(
            {
                "PairID": pair_id,
                "peptide_index_0based": int(pep_idx),
                "disease_index_0based": int(dis_idx),
                "peptide_id_1based": int(pep_idx + 1),
                "disease_id_1based": int(dis_idx + 1),
                "label": int(label),
                "peptide_sequence": ds.peptide_names[int(pep_idx)],
            }
        )
    pairs_df = pd.DataFrame(pair_rows)
    pairs_df.to_csv(split_root / "all_pairs.csv", index=False, encoding="utf-8-sig")

    for repeat in range(1, args.repeats + 1):
        test_parts = stratified_indices(labels, args.folds, args.seed + repeat - 1)
        for fold, test_idx in enumerate(test_parts, start=1):
            test_idx = np.asarray(test_idx, dtype=int)
            train_mask = np.ones(len(labels), dtype=bool)
            train_mask[test_idx] = False
            train_idx = np.flatnonzero(train_mask)

            fold_dir = split_root / f"repeat_{repeat}" / f"fold_{fold}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            train_df = pairs_df.iloc[train_idx].copy()
            test_df = pairs_df.iloc[test_idx].copy()
            train_df.to_csv(fold_dir / "train_pairs.csv", index=False, encoding="utf-8-sig")
            test_df.to_csv(fold_dir / "test_pairs.csv", index=False, encoding="utf-8-sig")

            heldout_positive = test_df[test_df["label"] == 1][
                ["peptide_index_0based", "disease_index_0based"]
            ]
            heldout_positive.to_csv(
                fold_dir / "heldout_positive_edges.csv",
                index=False,
                encoding="utf-8-sig",
            )

    save_json(
        split_root / "metadata.json",
        {
            "dataset": "data/dataset5",
            "negative_ratio": args.negative_ratio,
            "seed": args.seed,
            "repeats": args.repeats,
            "folds": args.folds,
            "n_pairs": int(len(labels)),
            "n_positive": int(labels.sum()),
            "n_candidate_negative": int((labels == 0).sum()),
            "note": (
                "For strict embedding training, remove each fold's "
                "heldout_positive_edges.csv from the graph before training that fold's embedding."
            ),
        },
    )

    print(f"Saved strict CV splits to: {split_root}")
    print(f"Pairs: {len(labels)}; positives: {int(labels.sum())}; negatives: {int((labels == 0).sum())}")


if __name__ == "__main__":
    main()
