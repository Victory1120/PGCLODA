from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULT_DIR = PROJECT_ROOT / "fixed_experiments" / "results"


def extract_arg(command: str, name: str) -> str | None:
    pattern = rf"(?:^|\s){re.escape(name)}\s+([^\s]+)"
    match = re.search(pattern, command)
    return match.group(1) if match else None


def audit_specs(result_dir: Path) -> None:
    spec_paths = sorted(result_dir.glob("spec_*.csv"))
    if not spec_paths:
        print(f"No spec_*.csv files found under {result_dir}")
        return

    rows = []
    for path in spec_paths:
        spec = pd.read_csv(path)
        commands = spec.get("TrainEmbeddingCommand")
        thresholds = sorted(
            {extract_arg(str(command), "--threshold") for command in commands}
            - {None}
        )
        hidden_dims = sorted(
            {extract_arg(str(command), "--hidden-dim") for command in commands}
            - {None}
        )
        devices = sorted(
            {extract_arg(str(command), "--device") for command in commands}
            - {None}
        )
        rows.append(
            {
                "Spec": path.name,
                "Rows": len(spec),
                "Labels": ",".join(sorted(spec["Label"].astype(str).unique())),
                "ThresholdsInCommand": ",".join(thresholds),
                "HiddenDimsInCommand": ",".join(hidden_dims),
                "DevicesInCommand": ",".join(devices),
            }
        )
    print("\nEmbedding specs")
    print(pd.DataFrame(rows).to_string(index=False))


def audit_metadata(result_dir: Path) -> None:
    metadata_paths = sorted((result_dir / "strict_embeddings").glob("**/*.metadata.json"))
    if not metadata_paths:
        print("\nNo embedding metadata files found. Retrain with the latest train_embedding_corrected.py.")
        return

    rows = []
    for path in metadata_paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        label = path.relative_to(result_dir / "strict_embeddings").parts[0]
        rows.append(
            {
                "Label": label,
                "Threshold": data.get("threshold"),
                "HiddenDim": data.get("hidden_dim"),
                "SavedEmbeddingDim": data.get("saved_embedding_dim"),
                "PromptNodes": data.get("prompt_nodes"),
                "Device": data.get("device"),
            }
        )
    frame = pd.DataFrame(rows)
    summary = (
        frame.groupby(
            ["Label", "Threshold", "HiddenDim", "SavedEmbeddingDim", "PromptNodes", "Device"],
            dropna=False,
        )
        .size()
        .reset_index(name="N_embeddings")
        .sort_values(["Label", "Threshold"])
    )
    print("\nEmbedding metadata")
    print(summary.to_string(index=False))


def audit_ratio_folds(result_dir: Path) -> None:
    fold_paths = sorted(result_dir.glob("table4_ratio_1_*_folds.csv"))
    if not fold_paths:
        print("\nNo table4_ratio_1_*_folds.csv files found.")
        return

    rows = []
    for path in fold_paths:
        folds = pd.read_csv(path)
        rows.append(
            {
                "File": path.name,
                "Labels": ",".join(sorted(folds["Label"].astype(str).unique())),
                "UsePosWeightValues": (
                    ",".join(sorted(folds["Use_pos_weight"].astype(str).unique()))
                    if "Use_pos_weight" in folds.columns
                    else "column_missing"
                ),
                "MeanTestPositive": folds["Test_positive"].mean()
                if "Test_positive" in folds.columns
                else None,
                "MeanTestNegative": folds["Test_negative"].mean()
                if "Test_negative" in folds.columns
                else None,
            }
        )
    print("\nTable 4 fold outputs")
    print(pd.DataFrame(rows).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit strict experiment specs, embedding metadata, and Table 4 outputs."
    )
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    args = parser.parse_args()

    audit_specs(args.result_dir)
    audit_metadata(args.result_dir)
    audit_ratio_folds(args.result_dir)


if __name__ == "__main__":
    main()
