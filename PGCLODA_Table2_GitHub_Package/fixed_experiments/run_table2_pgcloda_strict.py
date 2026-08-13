from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXED_DIR = PROJECT_ROOT / "fixed_experiments"


def run_command(command: list[str], dry_run: bool = False) -> None:
    print("\n" + "=" * 80)
    print(" ".join(str(part) for part in command))
    if dry_run:
        return
    process = subprocess.run(command, cwd=PROJECT_ROOT)
    if process.returncode != 0:
        raise SystemExit(process.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the strict Table 2 PGCLODA workflow end to end."
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, cuda:1, etc.")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--negative-ratio", type=int, default=1)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--threshold", type=float, default=0.4)
    parser.add_argument("--embedding-epochs", type=int, default=200)
    parser.add_argument("--mlp-epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prefix", default="table2_pgcloda_strict")
    parser.add_argument("--stream-output", action="store_true")
    parser.add_argument("--overwrite-embeddings", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    result_dir = FIXED_DIR / "results"
    split_root = result_dir / "strict_cv"
    spec_path = result_dir / "embedding_spec_table2_pgcloda.csv"

    run_command(
        [
            sys.executable,
            str(FIXED_DIR / "prepare_strict_cv_splits.py"),
            "--repeats",
            str(args.repeats),
            "--folds",
            str(args.folds),
            "--negative-ratio",
            str(args.negative_ratio),
            "--seed",
            str(args.seed),
            "--prefix",
            "strict_cv",
        ],
        dry_run=args.dry_run,
    )

    extra_args = f"--hidden-dim {args.hidden_dim} --threshold {args.threshold} --epochs {args.embedding_epochs}"
    run_command(
        [
            sys.executable,
            str(FIXED_DIR / "make_embedding_spec_template.py"),
            "--split-root",
            str(split_root),
            "--output",
            str(spec_path),
            "--label",
            "PGCLODA",
            "--device",
            args.device,
            "--train-extra-args",
            extra_args,
        ],
        dry_run=args.dry_run,
    )

    train_command = [
        sys.executable,
        str(FIXED_DIR / "run_embedding_commands.py"),
        "--spec",
        str(spec_path),
    ]
    if args.stream_output:
        train_command.append("--stream-output")
    if args.overwrite_embeddings:
        train_command.append("--overwrite")
    run_command(train_command, dry_run=args.dry_run)

    run_command(
        [
            sys.executable,
            str(FIXED_DIR / "run_from_fold_embeddings_MLP.py"),
            "--split-root",
            str(split_root),
            "--embedding-spec",
            str(spec_path),
            "--device",
            args.device,
            "--epochs",
            str(args.mlp_epochs),
            "--batch-size",
            str(args.batch_size),
            "--seed",
            str(args.seed),
            "--prefix",
            args.prefix,
        ],
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
