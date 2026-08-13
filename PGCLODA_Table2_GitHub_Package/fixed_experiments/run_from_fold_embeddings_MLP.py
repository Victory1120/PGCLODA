from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd

from common import (
    DEFAULT_RESULT_DIR,
    load_embedding,
    metric_dict,
    peptide_disease_features,
    plot_roc_pr_from_predictions,
    save_metric_outputs,
)


def load_pairs(path: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    frame = pd.read_csv(path)
    pairs = frame[["peptide_index_0based", "disease_index_0based"]].to_numpy(dtype=int)
    labels = frame["label"].to_numpy(dtype=np.float32)
    pair_ids = frame["PairID"].to_numpy(dtype=int)
    return frame, pairs, labels, pair_ids


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def resolve_device(device_text: str):
    import torch

    if device_text == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_text)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested {device_text}, but CUDA is not available.")
    return device


class TorchMLP:
    """Small GPU-friendly MLP predictor for peptide-disease pair features."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        dropout: float,
    ):
        import torch.nn as nn

        class _Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(input_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, hidden_dim // 2),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim // 2, 1),
                )

            def forward(self, x):
                return self.net(x).squeeze(1)

        self.model = _Model()


def train_one_fold(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    *,
    device,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    hidden_dim: int,
    dropout: float,
    seed: int,
    progress_every: int,
    use_pos_weight: bool,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    set_seed(seed)
    predictor = TorchMLP(x_train.shape[1], hidden_dim, dropout)
    model = predictor.model.to(device)

    x_train_tensor = torch.tensor(x_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
    train_loader = DataLoader(
        TensorDataset(x_train_tensor, y_train_tensor),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    pos = float(y_train.sum())
    neg = float(len(y_train) - y_train.sum())
    pos_weight = (
        torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32, device=device)
        if use_pos_weight
        else None
    )
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_seen = 0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(batch_y)
            total_seen += len(batch_y)

        avg_loss = total_loss / max(total_seen, 1)
        if epoch == 1 or epoch == epochs or epoch % progress_every == 0:
            y_score = predict_torch(model, x_test, device=device, batch_size=batch_size)
            metrics = metric_dict(y_test.astype(int), y_score)
            history.append({"epoch": epoch, "loss": avg_loss, **metrics})
            print(
                f"    epoch={epoch:04d} loss={avg_loss:.6f} "
                f"AUROC={metrics['AUROC']:.4f} AUPRC={metrics['AUPRC']:.4f} "
                f"F1={metrics['F1']:.4f}"
            )

    y_score = predict_torch(model, x_test, device=device, batch_size=batch_size)
    return y_score, history


def predict_torch(model, x: np.ndarray, *, device, batch_size: int) -> np.ndarray:
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    model.eval()
    tensor = torch.tensor(x, dtype=torch.float32)
    loader = DataLoader(TensorDataset(tensor), batch_size=batch_size, shuffle=False)
    scores = []
    with torch.no_grad():
        for (batch_x,) in loader:
            batch_x = batch_x.to(device, non_blocking=True)
            logits = model(batch_x)
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            scores.append(probs)
    return np.concatenate(scores)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "GPU PyTorch MLP predictor for strict fold-specific PGCLODA embeddings. "
            "This replaces the sklearn MLP for the main PGCLODA predictor."
        )
    )
    parser.add_argument(
        "--split-root",
        type=Path,
        default=DEFAULT_RESULT_DIR / "strict_cv",
        help="Directory generated by prepare_strict_cv_splits.py.",
    )
    parser.add_argument(
        "--embedding-spec",
        type=Path,
        required=True,
        help="CSV with Label,Repeat,Fold,EmbeddingPath columns.",
    )
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    parser.add_argument("--prefix", default="table2_pgcloda_torch_mlp")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, cuda:1, etc.")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-pos-weight",
        action="store_true",
        help=(
            "Disable BCE positive-class weighting. Use this for ratio experiments "
            "when class imbalance should not be compensated away."
        ),
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=50,
        help="Print loss and validation metrics every N epochs.",
    )
    args = parser.parse_args()

    device = resolve_device(args.device)
    print(f"Using device for Torch MLP predictor: {device}")
    print(
        "Note: GCN/Transformer/contrastive embedding training is done by "
        "train_embedding_corrected.py. This script trains the downstream MLP "
        "predictor on each fold-specific embedding."
    )
    print(f"Use positive-class loss weight: {not args.no_pos_weight}")

    spec = pd.read_csv(args.embedding_spec)
    required = {"Label", "Repeat", "Fold", "EmbeddingPath"}
    missing = required - set(spec.columns)
    if missing:
        raise ValueError(f"Embedding spec missing columns: {sorted(missing)}")

    fold_rows = []
    prediction_rows = []
    history_rows = []
    total = len(spec)

    for job_idx, (_, row) in enumerate(spec.iterrows(), start=1):
        label = str(row["Label"])
        repeat = int(row["Repeat"])
        fold = int(row["Fold"])
        embedding_path = Path(str(row["EmbeddingPath"]))
        if not embedding_path.exists():
            raise FileNotFoundError(
                f"Missing fold embedding for {label}, repeat {repeat}, fold {fold}: {embedding_path}"
            )

        fold_dir = args.split_root / f"repeat_{repeat}" / f"fold_{fold}"
        _, train_pairs, train_labels, _ = load_pairs(fold_dir / "train_pairs.csv")
        _, test_pairs, test_labels, test_pair_ids = load_pairs(fold_dir / "test_pairs.csv")

        print("\n" + "=" * 80)
        print(f"[{job_idx}/{total}] {label} repeat={repeat} fold={fold}")
        print(f"Embedding: {embedding_path}")
        print(
            f"Train pairs={len(train_labels)} pos={int(train_labels.sum())} "
            f"neg={int((train_labels == 0).sum())}; "
            f"Test pairs={len(test_labels)} pos={int(test_labels.sum())} "
            f"neg={int((test_labels == 0).sum())}"
        )

        embedding = load_embedding(embedding_path)
        x_train = peptide_disease_features(embedding, train_pairs)
        x_test = peptide_disease_features(embedding, test_pairs)

        fold_seed = args.seed + repeat * 100 + fold
        y_score, history = train_one_fold(
            x_train,
            train_labels,
            x_test,
            test_labels,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            seed=fold_seed,
            progress_every=args.progress_every,
            use_pos_weight=not args.no_pos_weight,
        )

        metrics = metric_dict(test_labels.astype(int), y_score)
        print(
            "Final fold metrics: "
            + " ".join(
                f"{name}={metrics[name]:.4f}"
                for name in ["AUROC", "AUPRC", "F1", "Accuracy", "Recall", "Precision"]
            )
        )

        fold_rows.append(
            {
                "Label": label,
                "Repeat": repeat,
                "Fold": fold,
                **metrics,
                "N_train": int(len(train_labels)),
                "N_test": int(len(test_labels)),
                "Test_positive": int(test_labels.sum()),
                "Test_negative": int((test_labels == 0).sum()),
                "EmbeddingPath": str(embedding_path),
                "Predictor": "TorchMLP",
                "Device": str(device),
                "Use_pos_weight": bool(not args.no_pos_weight),
            }
        )
        for item in history:
            history_rows.append(
                {
                    "Label": label,
                    "Repeat": repeat,
                    "Fold": fold,
                    **item,
                }
            )
        for pair_id, true_value, score in zip(test_pair_ids, test_labels, y_score):
            prediction_rows.append(
                {
                    "Label": label,
                    "Repeat": repeat,
                    "Fold": fold,
                    "PairID": int(pair_id),
                    "y_true": int(true_value),
                    "y_score": float(score),
                }
            )

    folds_df = pd.DataFrame(fold_rows)
    predictions_df = pd.DataFrame(prediction_rows)
    summary = save_metric_outputs(args.result_dir, args.prefix, folds_df, predictions_df)
    args.result_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history_rows).to_csv(
        args.result_dir / f"{args.prefix}_training_history.csv",
        index=False,
        encoding="utf-8-sig",
    )
    plot_roc_pr_from_predictions(
        predictions_df,
        args.result_dir / f"{args.prefix}_roc_pr.png",
        f"{args.prefix} Torch MLP",
    )

    print("\nSummary")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
