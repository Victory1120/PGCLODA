"""Random pair splits. Export the last training iteration's first view."""
import numpy as np
import torch
from torch.nn import functional as F
import model
from helpers import require, Stopper, write_csv
from splits import pair_indices


def kernel(x):
    q = (x * x).sum(1)
    g = len(x) / float(q.sum())
    dist = np.maximum(q[:, None] + q[None, :] - 2 * x @ x.T, 0)
    return np.round(np.exp(-g * dist), 6)


def fit(a, r, f, dev, short, dest):
    ti, vi, teid = pair_indices(a, "R", r, f)
    tr, va, te = [a["pairs"][i] for i in (ti, vi, teid)]
    y = np.zeros_like(a["pd"])
    y[tr[:, 0], tr[:, 1]] = tr[:, 2]
    pm, md = a["pm"], a["md"]
    ms, ds = kernel(md), kernel(md.T)
    raw = np.block([[a["ps"], y, pm], [y.T, ds, md.T], [pm.T, md, ms]])
    norm = model.normalize_adjacency(raw)
    for b in (va, te):
        i, j = b[:, 0], 1084 + b[:, 1]
        for g in (raw, norm):
            require(not g[i, j].any() and not g[j, i].any(), "held-out edge")
    nodes = model.select_prompt_nodes(a["ps"], 0.4)
    torch.manual_seed(42)
    np.random.seed(42)
    x = torch.tensor(norm, dtype=torch.float32, device=dev)
    adj = torch.tensor(norm, dtype=torch.float32, device=dev)
    net = model.Encoder(len(norm), 128).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=0.001, weight_decay=1e-4)
    log = []

    def drop(epoch, view):
        mask = (torch.rand_like(adj) > 0.4).float()
        mask[nodes, :] = 1
        mask[:, nodes] = 1
        out = adj * mask
        log.append(
            dict(epoch=epoch, view=view, removed=int(((out == 0) & (adj != 0)).sum().item()))
        )
        return out

    for epoch in range(1, 2 if short else 201):
        opt.zero_grad()
        first = net(drop(epoch, 1), x)
        second = net(drop(epoch, 2), x)
        z = torch.cat([F.normalize(first, dim=1), F.normalize(second, dim=1)])
        logits = z @ z.T / 0.5
        logits.fill_diagonal_(-1e9)
        n = len(adj)
        loss = F.cross_entropy(logits, (torch.arange(2 * n, device=dev) + n) % (2 * n))
        require(torch.isfinite(loss).item(), "nonfinite loss")
        loss.backward()
        opt.step()
        if epoch == 1 or epoch % 25 == 0:
            print("encoder", epoch, loss.item(), flush=True)
    write_csv(dest / "trace.csv", log)
    e = first.detach().cpu().numpy()
    vs, ts, hist, best = mlp(e, tr, va, te, 42 + 100 * r + f, dev, short, False)
    write_csv(dest / "history.csv", hist)
    np.savez_compressed(
        dest / "predictions.npz",
        test_ids=teid,
        pairs=te,
        scores=ts,
        val_ids=vi,
        val_scores=vs,
        train_ids=ti,
    )
    return best


def mlp(e, tr, va, te, seed, dev, short, unweighted):
    import torch

    model.set_seed(seed)
    net = model.TorchMLP(2 * e.shape[1], 128, 0.2).model.to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1.0e-4, weight_decay=1.0e-4)

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=dev)

    def feats(b):
        return tensor(model.peptide_disease_features(e, b[:, :2]))

    x, y = feats(tr), tensor(tr[:, 2])
    vx, vy = feats(va), tensor(va[:, 2])
    pos = tr[:, 2].sum()
    ce = torch.nn.BCEWithLogitsLoss(
        pos_weight=None if unweighted else tensor([(len(tr) - pos) / pos])
    )
    st = Stopper()
    hist = []
    rng = torch.Generator().manual_seed(seed)
    for ep in range(1, 3 if short else 301):
        net.train()
        total = torch.zeros((), device=dev)
        for idx in torch.randperm(len(x), generator=rng).to(dev).split(512):
            opt.zero_grad(set_to_none=True)
            loss = ce(net(x[idx]), y[idx])
            loss.backward()
            opt.step()
            total += loss.detach() * len(idx)
        net.eval()
        with torch.no_grad():
            vl = ce(net(vx), vy).item()
        tl = total.item() / len(y)
        require(np.isfinite(tl), "train loss")
        hist.append(dict(epoch=ep, train_loss=tl, val_loss=vl))
        halt = st.update(ep, vl, net)
        if ep == 1 or ep % 25 == 0 or halt:
            print(hist[-1], flush=True)
        if halt:
            break
    net.load_state_dict(st.weights)
    with torch.no_grad():
        vs = net(vx).sigmoid().cpu().numpy()
        ts = (
            torch.cat([net(feats(te[i : i + 4096])).sigmoid() for i in range(0, len(te), 4096)])
            .cpu()
            .numpy()
        )
    return vs, ts, hist, st.epoch
