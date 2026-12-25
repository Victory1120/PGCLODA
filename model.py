import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import inspect
import numpy as np

N_PEPTIDES, N_DISEASES, DISEASE_OFFSET = 1084, 173, 1084


def normalize_adjacency(adj: np.ndarray) -> np.ndarray:
    degree = adj.sum(axis=1)
    inv_sqrt = np.zeros_like(degree, dtype=float)
    mask = degree > 0
    inv_sqrt[mask] = np.power(degree[mask], -0.5)
    return inv_sqrt[:, None] * adj * inv_sqrt[None, :]


def select_prompt_nodes(similarity: np.ndarray, threshold: float) -> list:
    """Select peptide prompt nodes by max off-diagonal similarity.

    The diagonal is excluded before finding each maximum.
    """
    sim = similarity.copy()
    np.fill_diagonal(sim, -np.inf)
    scores = sim.max(axis=1)
    return np.flatnonzero(scores >= threshold).astype(int).tolist()


class TransformerBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.batch_first = (
            "batch_first" in inspect.signature(nn.TransformerEncoderLayer).parameters
        )
        self.layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=8,
            **({"batch_first": True} if self.batch_first else {}),
            dropout=0.1,
        )

    def forward(self, z, mask=None):
        if not self.batch_first:
            return self.layer(z.unsqueeze(1), src_mask=mask).squeeze(1)
        return self.layer(z.unsqueeze(0), src_mask=mask).squeeze(0)


class GCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, adj, z):
        return F.relu(self.linear(adj @ z))


class Encoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int):
        super().__init__()
        self.use_transformer = self.use_gcn = True
        self.proj = nn.Linear(in_dim, hidden_dim)
        self.transformer = TransformerBlock(hidden_dim)
        self.gcn1 = GCNLayer(hidden_dim, hidden_dim)
        self.gcn2 = GCNLayer(hidden_dim, hidden_dim)

    def forward(self, adj, features, mask=None):
        z = self.proj(features)
        pieces = []
        if self.use_transformer:
            pieces.append(self.transformer(z, mask))
        if self.use_gcn:
            g = self.gcn1(adj, z)
            g = self.gcn2(adj, g)
            pieces.append(g)
        if not pieces:
            pieces.append(z)
        return torch.cat(pieces, dim=1)


class TorchMLP:
    """Small GPU-friendly MLP predictor for peptide-disease pair features."""

    def __init__(
        self, input_dim: int, hidden_dim: int, dropout: float,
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


def peptide_disease_features(embedding: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    peptide_features = embedding[:N_PEPTIDES]
    disease_features = embedding[DISEASE_OFFSET : DISEASE_OFFSET + N_DISEASES]
    return np.hstack([peptide_features[pairs[:, 0]], disease_features[pairs[:, 1]]])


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
