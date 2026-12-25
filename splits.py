"""Reconstruct fixed, group-disjoint outer and inner partitions from supplied numerical inputs."""
import numpy as np
from pathlib import Path
import csv, hashlib, json

HERE = Path(__file__).resolve().parent
SEEDS = (42, 43, 44, 45, 46)
THRESHOLD = 0.60


def similarity(a, axis):
    if axis == "P":
        return np.maximum(a["ps"], a["ps"].T)
    x = a["md"].T
    dot = x @ x.T
    b = x.sum(1)
    return dot / np.maximum(1, b[:, None] + b - dot)


def groups(sim):
    labels = np.full(len(sim), -1, dtype=int)
    group = 0
    for root in range(len(sim)):
        if labels[root] >= 0:
            continue
        labels[root] = group
        pending = [root]
        while pending:
            i = pending.pop()
            new = np.flatnonzero((labels < 0) & (sim[i] >= THRESHOLD))
            labels[new] = group
            pending.extend(new)
        group += 1
    return labels


def allocate(size, parts, rng):
    # Normalized counts for group size, sampled positives and sampled unknowns.
    v = size / size.sum(0)
    load = np.zeros((parts, 3))
    which = np.empty(len(v), dtype=int)
    order = np.argsort(-v.max(1) * rng.uniform(0.80, 1.20, len(v)), kind="stable")
    for group in order:
        change = ((load + v[group]) ** 2 - load ** 2).sum(1)
        choice = rng.choice(np.flatnonzero(change <= change.min() + 1e-12))
        which[group] = choice
        load[choice] += v[group]
    return which


def generate(a):
    out = {}
    for i, axis in enumerate(("P", "D")):
        label = groups(similarity(a, axis))
        out[axis + "_group"] = label
        z = label[a["pairs"][:, i]]
        y = a["pairs"][:, 2]
        counts = np.stack([np.bincount(label), np.bincount(z[y == 1]), np.bincount(z[y == 0])], 1)
        roles = np.zeros((5, 5, len(label)), dtype=np.uint8)
        for r, seed in enumerate(SEEDS):
            rng = np.random.RandomState(seed + i * 10000)
            outer = allocate(counts, 5, rng)
            for f in range(5):
                pool = np.flatnonzero(outer != f)
                inner = allocate(counts[pool], 10, rng)
                # Set aside ~10% of outer-training entities. Pick closest balance only.
                shares = np.stack([counts[pool[inner == j]].sum(0) for j in range(10)]) / counts[
                    pool
                ].sum(0)
                best = np.argmin(((shares - 0.1) ** 2).sum(1))
                g = np.zeros(len(counts), dtype=np.uint8)
                g[pool[inner == best]] = 1
                g[outer == f] = 2
                roles[r, f] = g[label]
        out[axis + "_roles"] = roles
    return out


def load_data():
    data = {}
    for name in ("benchmark", "holdouts"):
        with np.load(HERE / "data" / (name + ".npz"), allow_pickle=False) as z:
            data.update(dict(z))
    return data


def pair_indices(a, axis, r, f):
    if axis in ("P", "D"):
        roles = a[axis + "_roles"][r - 1, f - 1]
        codes = roles[a["pairs"][:, int(axis == "D")]]
        return tuple(np.flatnonzero(codes == i) for i in range(3))
    train = a[f"train_{r}_{f}"]
    labels = a["pairs"][train, 2]
    rng = np.random.RandomState(42 + 100 * r + f)
    valid = np.zeros(len(labels), dtype=bool)
    for label in (0, 1):
        ids = np.flatnonzero(labels == label)
        valid[rng.permutation(ids)[: round(0.10 * len(ids))]] = True
    return train[~valid], train[valid], a[f"test_{r}_{f}"]
