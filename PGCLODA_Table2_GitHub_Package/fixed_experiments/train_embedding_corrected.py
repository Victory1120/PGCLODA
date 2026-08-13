from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATASET5_DIR, DEFAULT_RESULT_DIR, N_DISEASES, N_MICROBES, N_PEPTIDES


def load_matrix(path: Path, delimiter: str = ",") -> np.ndarray:
    return np.loadtxt(path, delimiter=delimiter, encoding="utf-8-sig")


def load_numeric_csv(path: Path) -> np.ndarray:
    frame = pd.read_csv(path, header=None, encoding="utf-8-sig").dropna(axis=1, how="all")
    return frame.to_numpy(dtype=float)


def zero_pairs(matrix: np.ndarray, pairs_0based: np.ndarray) -> np.ndarray:
    result = matrix.copy()
    for row, col in pairs_0based.astype(int):
        if 0 <= row < result.shape[0] and 0 <= col < result.shape[1]:
            result[row, col] = 0
    return result


def build_graph(
    peptide_disease: np.ndarray,
    peptide_microbe: np.ndarray,
    microbe_disease: np.ndarray,
    peptide_sim: np.ndarray,
    microbe_sim: np.ndarray,
    disease_sim: np.ndarray,
    use_microbes: bool = True,
) -> np.ndarray:
    if use_microbes:
        top = np.hstack([peptide_sim, peptide_disease, peptide_microbe])
        middle = np.hstack([peptide_disease.T, disease_sim, microbe_disease.T])
        bottom = np.hstack([peptide_microbe.T, microbe_disease, microbe_sim])
        return np.vstack([top, middle, bottom])
    top = np.hstack([peptide_sim, peptide_disease])
    bottom = np.hstack([peptide_disease.T, disease_sim])
    return np.vstack([top, bottom])


def normalize_adjacency(adj: np.ndarray) -> np.ndarray:
    degree = adj.sum(axis=1)
    inv_sqrt = np.zeros_like(degree, dtype=float)
    mask = degree > 0
    inv_sqrt[mask] = np.power(degree[mask], -0.5)
    return inv_sqrt[:, None] * adj * inv_sqrt[None, :]


def select_prompt_nodes(similarity: np.ndarray, threshold: float) -> list[int]:
    """Select peptide prompt nodes by max off-diagonal similarity.

    The old code used row mean; with dataset5 that selects zero nodes for thresholds
    0.3-0.9. Max off-diagonal similarity matches the intended threshold semantics:
    preserve peptides that are strongly similar to at least one other peptide.
    """
    sim = similarity.copy()
    np.fill_diagonal(sim, -np.inf)
    scores = sim.max(axis=1)
    return np.flatnonzero(scores >= threshold).astype(int).tolist()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Corrected graph embedding training: 1-based IDs fixed, optional heldout edge removal."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULT_DIR / "embedding_corrected.txt")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--threshold", type=float, default=0.4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--drop-prob", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        default="auto",
        help="Torch device: auto, cpu, cuda, cuda:0, cuda:1, etc.",
    )
    parser.add_argument("--without-contrastive", action="store_true")
    parser.add_argument("--without-gcn", action="store_true")
    parser.add_argument("--without-transformer", action="store_true")
    parser.add_argument("--without-microbes", action="store_true")
    parser.add_argument(
        "--heldout-peptide-disease-pairs",
        type=Path,
        help="Optional CSV with peptide_index_0based,disease_index_0based columns to remove from the graph.",
    )
    args = parser.parse_args()

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    peptide_microbe = load_matrix(DATASET5_DIR / "peptide_microbe_matrix_adj.txt").astype(float)
    peptide_disease = load_matrix(DATASET5_DIR / "peptide_disease_matrix_adj.txt").astype(float)
    microbe_disease = load_matrix(DATASET5_DIR / "microbe_disease_matrix_adj.txt").astype(float)
    disease_sim = load_numeric_csv(DATASET5_DIR / "disease_similarity_matrix.csv")
    microbe_sim = load_numeric_csv(DATASET5_DIR / "microbe_similarity_matrix.csv")
    peptide_sim = pd.read_excel(DATASET5_DIR / "pep_similarity_matrix.xlsx", header=None).to_numpy(dtype=float)

    if args.heldout_peptide_disease_pairs:
        heldout = pd.read_csv(args.heldout_peptide_disease_pairs)
        peptide_disease = zero_pairs(
            peptide_disease,
            heldout[["peptide_index_0based", "disease_index_0based"]].to_numpy(),
        )

    if args.without_microbes:
        adj = build_graph(
            peptide_disease,
            peptide_microbe,
            microbe_disease,
            peptide_sim,
            microbe_sim,
            disease_sim,
            use_microbes=False,
        )
    else:
        adj = build_graph(
            peptide_disease,
            peptide_microbe,
            microbe_disease,
            peptide_sim,
            microbe_sim,
            disease_sim,
            use_microbes=True,
        )
    norm_adj = normalize_adjacency(adj)
    prompt_nodes = select_prompt_nodes(peptide_sim, args.threshold)
    print(f"Graph shape: {norm_adj.shape}; prompt nodes: {len(prompt_nodes)}")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"Requested {args.device}, but CUDA is not available.")
    print(f"Using device: {device}")
    x = torch.tensor(norm_adj, dtype=torch.float32, device=device)
    a = torch.tensor(norm_adj, dtype=torch.float32, device=device)

    class TransformerBlock(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.layer = nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=8,
                batch_first=True,
                dropout=0.1,
            )

        def forward(self, z):
            return self.layer(z.unsqueeze(0)).squeeze(0)

    class GCNLayer(nn.Module):
        def __init__(self, in_dim: int, out_dim: int):
            super().__init__()
            self.linear = nn.Linear(in_dim, out_dim)

        def forward(self, adj, z):
            return F.relu(self.linear(adj @ z))

    class Encoder(nn.Module):
        def __init__(self, in_dim: int, hidden_dim: int):
            super().__init__()
            self.proj = nn.Linear(in_dim, hidden_dim)
            self.transformer = TransformerBlock(hidden_dim)
            self.gcn1 = GCNLayer(hidden_dim, hidden_dim)
            self.gcn2 = GCNLayer(hidden_dim, hidden_dim)

        def forward(self, adj, features):
            z = self.proj(features)
            pieces = []
            if not args.without_transformer:
                pieces.append(self.transformer(z))
            if not args.without_gcn:
                g = self.gcn1(adj, z)
                g = self.gcn2(adj, g)
                pieces.append(g)
            if not pieces:
                pieces.append(z)
            return torch.cat(pieces, dim=1)

    def edge_dropout(adj_tensor):
        mask = (torch.rand_like(adj_tensor) > args.drop_prob).float()
        if prompt_nodes:
            idx = torch.tensor(prompt_nodes, dtype=torch.long, device=adj_tensor.device)
            mask[idx, :] = 1
            mask[:, idx] = 1
        return adj_tensor * mask

    def nt_xent(z1, z2, temperature=0.5):
        n = z1.size(0)
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)
        reps = torch.cat([z1, z2], dim=0)
        logits = reps @ reps.T / temperature
        logits.fill_diagonal_(-1e9)
        labels = torch.cat(
            [torch.arange(n, 2 * n, device=z1.device), torch.arange(0, n, device=z1.device)]
        )
        return F.cross_entropy(logits, labels)

    model = Encoder(norm_adj.shape[1], args.hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    last_embedding = None
    for epoch in range(args.epochs):
        optimizer.zero_grad()
        if args.without_contrastive:
            emb = model(a, x)
            loss = (emb.pow(2).mean()) * 0.0
        else:
            emb1 = model(edge_dropout(a), x)
            emb2 = model(edge_dropout(a), x)
            loss = nt_xent(emb1, emb2)
            emb = emb1
        loss.backward()
        optimizer.step()
        last_embedding = emb.detach().cpu().numpy()
        if (epoch + 1) % 10 == 0:
            print(f"epoch={epoch + 1} loss={float(loss.detach().cpu()):.6f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(args.output, last_embedding)
    metadata_path = args.output.with_suffix(args.output.suffix + ".metadata.json")
    metadata_path.write_text(
        json.dumps(
            {
                "output": str(args.output),
                "hidden_dim": args.hidden_dim,
                "saved_embedding_dim": int(last_embedding.shape[1]),
                "threshold": args.threshold,
                "prompt_nodes": len(prompt_nodes),
                "epochs": args.epochs,
                "device": str(device),
                "without_contrastive": bool(args.without_contrastive),
                "without_gcn": bool(args.without_gcn),
                "without_transformer": bool(args.without_transformer),
                "without_microbes": bool(args.without_microbes),
                "heldout_peptide_disease_pairs": (
                    str(args.heldout_peptide_disease_pairs)
                    if args.heldout_peptide_disease_pairs
                    else None
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved embedding: {args.output}")
    print(f"Saved metadata: {metadata_path}")


if __name__ == "__main__":
    main()
