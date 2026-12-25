"""Group-disjoint disease holdout with five simulated cold-start groups."""
import json, os, time, platform
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from model import Encoder, TorchMLP, select_prompt_nodes
from helpers import require, sha, metrics, all_metrics, write_csv, Stopper


def name(r, f, k):
    return f"r{r}_f{f}_{k}"


def fold(a, r, f):
    role = a["D_roles"][r - 1, f - 1]
    known = np.flatnonzero(role == 0)
    valid = np.flatnonzero(role == 1)
    p = a["pairs"]
    tr, va = [np.flatnonzero(role[p[:, 1]] == i) for i in (0, 1)]
    train = p[tr]
    val = p[va]
    require(len(known) in (124, 125, 126) and len(valid) in (13, 14), "V2 entities")
    require(0 < train[:, 2].sum() < len(train) and 0 < val[:, 2].sum() < len(val), "label counts")
    target = np.zeros((1084, 173), dtype=np.float64)
    target[train[:, 0], train[:, 1]] = train[:, 2]
    require(
        np.array_equal(target[:, known], a["pd"][:, known]) and not target[:, role != 0].any(),
        "target leak",
    )
    return role, known, valid, tr, va, target


def groups5(a, known, r, f):
    # Balance intact V2 groups over five training-only simulation batches.
    rng = np.random.RandomState(26000 + 100 * r + f)
    g = a["D_group"][known]
    grp, count = np.unique(g, return_counts=True)
    bins = [[] for _ in range(5)]
    for i in np.argsort(-count + rng.uniform(0, 0.45, len(count))):
        sizes = np.array(list(map(len, bins)))
        dest = int(rng.choice(np.flatnonzero(sizes == sizes.min())))
        bins[dest].extend(known[g == grp[i]])
    require(np.array_equal(np.sort(np.concatenate(bins)), known), "inner coverage")
    return [np.sort(x) for x in bins]


def kernel(x, y, gamma):
    d = (x * x).sum(1)[:, None] + (y * y).sum(1)[None, :] - 2 * x @ y.T
    return np.round(np.exp(-gamma * np.maximum(d, 0)), 6)


def graph(a, target, known, support, query, normalized):
    # X has a fixed column per OUTER fitting node. Hidden training columns are zero.
    # Rows are [peptides, support diseases, microbes, queries].
    require(
        not np.intersect1d(support, query).size and np.isin(support, known).all(),
        "support overlap",
    )
    pm = a["pm"]
    md = a["md"][:, support]
    mq = a["md"][:, query]
    if normalized:
        sq = float((md * md).sum())
        gm = 81 / sq
        gd = len(support) / sq
    else:
        raise ValueError("normalized kernels required")
    ds = kernel(md.T, md.T, gd)
    ms = kernel(md, md, gm)
    pd = target[:, support]
    raw = np.block([[a["ps"], pd, pm], [pd.T, ds, md.T], [pm.T, md, ms]])
    n = len(raw)
    m = len(query)
    scale = 1 / np.sqrt(np.maximum(raw.sum(1), 1.0e-30))
    adj = np.zeros((n + m, n + m), "f")
    adj[:n, :n] = scale[:, None] * raw * scale[None, :]
    links = np.hstack([np.zeros((m, 1084)), kernel(mq.T, md.T, gd), mq.T])
    qs = 1 / np.sqrt(links.sum(1) + 1)
    adj[n:, :n] = links * qs[:, None] * scale[None, :]
    np.fill_diagonal(adj[n:, n:], qs ** 2)
    cols = np.r_[
        np.arange(1084), 1084 + np.searchsorted(known, support), 1084 + len(known) + np.arange(81)
    ]
    x = np.zeros((n + m, 1084 + len(known) + 81), "f")
    x[:, cols] = adj[:, :n]
    mask = np.zeros_like(adj, dtype=bool)
    mask[:, n:] = True
    np.fill_diagonal(mask, False)
    require(
        not adj[:n, n:].any() and not x[n:, :1084].any() and np.count_nonzero(adj[n:, n:]) == m,
        "query target/message leak",
    )
    hidden = np.flatnonzero(~np.isin(known, support))
    require(not x[:, 1084 + hidden].any() and np.isfinite(x).all(), "hidden feature leak")
    return adj, x, mask, n, gm, gd


def build_enc(a, k, v, pd, r, f, arm, device, smoke):
    torch.manual_seed(42)
    sim = True
    normalized = True

    def view(s, q):
        adj, x, mask, n, gm, gd = graph(a, pd, k, s, q, normalized)
        return (
            torch.as_tensor(adj, device=device),
            torch.as_tensor(x, device=device),
            torch.as_tensor(mask, device=device),
            n,
            gm,
            gd,
        )

    main = view(k, v)
    parts = groups5(a, k, r, f) if sim else []
    sims = [view(np.setdiff1d(k, q), q) for q in parts]
    prompts = torch.as_tensor(select_prompt_nodes(a["ps"], 0.4), device=device, dtype=torch.long)
    enc = Encoder(main[1].shape[1], 128).to(device)
    optim = torch.optim.Adam(enc.parameters(), lr=0.001, weight_decay=1e-4)

    def drop(g):
        keep = torch.rand_like(g) > 0.4
        keep[prompts, :] = True
        keep[:, prompts] = True
        return g * keep

    steps = 1 if smoke else 200
    for t in range(steps):
        adj, x, _, n, *_ = sims[t % 5] if sim else main
        optim.zero_grad(set_to_none=True)
        g = adj[:n, :n].contiguous()
        z = torch.cat([F.normalize(enc(drop(g), x[:n]), dim=1) for _ in range(2)])
        logits = (z @ z.T) / 0.5
        logits.fill_diagonal_(-1e9)
        loss = F.cross_entropy(logits, (torch.arange(2 * n, device=device) + n) % (2 * n))
        loss.backward()
        optim.step()
        if (t + 1) % 25 == 0 or t == 0:
            require(np.isfinite(loss.item()), "encoder loss")
            print("encoder", t + 1, loss.item(), flush=True)
    enc.eval()

    @torch.no_grad()
    def extend(view):
        adj, x, mask, n, *_ = view
        base = enc(adj[:n, :n].contiguous(), x[:n])
        full = enc(adj, x, mask)
        require(
            torch.allclose(base, full[:n], rtol=1e-4, atol=1e-4),
            "support changed on attaching queries",
        )
        return base, full[n:]

    base, queries = extend(main)
    e = torch.zeros((1257, 256), device=device)
    e[:1084] = base[:1084]
    e[torch.as_tensor(1084 + k, device=device)] = base[1084 : 1084 + len(k)]
    e[torch.as_tensor(1084 + v, device=device)] = queries
    extra = []
    for q, mat in zip(parts, sims):
        h, zq = extend(mat)
        extra.append((q, h[:1084], zq))
    info = dict(
        encoder_epochs=steps,
        main_gamma_m=main[-2],
        main_gamma_d=main[-1],
        simulation_groups=[q.tolist() for q in parts],
        inner_gammas=[m[-2:] for m in sims],
    )
    return e, extra, enc, info


class Decoder(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.head = TorchMLP(512, 128, 0.2).model

    def forward(self, x):
        return self.head(x)


def run(a, r, f, arm, device, smoke=False, output=None):
    start = time.monotonic()
    role, k, v, ti, vi, pd = fold(a, r, f)
    tr = a["pairs"][ti]
    va = a["pairs"][vi]
    print(name(r, f, arm), "train/val", len(tr), len(va), device, flush=True)
    emb, extra, enc, info = build_enc(a, k, v, pd, r, f, arm, device, smoke)

    def ix(u):
        return torch.as_tensor(u, device=device, dtype=torch.long)

    def feat(t):
        return torch.cat([emb[ix(t[:, 0])], emb[ix(1084 + t[:, 1])]], dim=1)

    require(
        not torch.count_nonzero(emb[ix(1084 + np.flatnonzero(role == 2))]).item(), "test node used"
    )
    x = feat(tr)
    vx = feat(va)
    if extra:
        cx = torch.full_like(x, float("nan"))
        for q, h, z in extra:
            rows = np.flatnonzero(np.isin(tr[:, 1], q))
            cx[ix(rows)] = torch.cat(
                [h[ix(tr[rows, 0])], z[ix(np.searchsorted(q, tr[rows, 1]))]], dim=1
            )
        require(torch.isfinite(cx).all().item(), "missing simulated feature")
    seed = 42 + 100 * r + f
    torch.manual_seed(seed)
    net = Decoder(arm).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4, weight_decay=1e-4)
    y = torch.as_tensor(tr[:, 2], dtype=torch.float32, device=device)
    vy = torch.as_tensor(va[:, 2], dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=((len(y) - y.sum()) / y.sum()).reshape(1))
    rng = torch.Generator(device=device).manual_seed(seed)
    st = Stopper()
    hist = []
    for ep in range(1, 3 if smoke else 301):
        net.train()
        total = torch.zeros((), device=device)
        for ids in torch.randperm(len(x), generator=rng, device=device).split(512):
            opt.zero_grad(set_to_none=True)
            if extra:
                result = net(torch.cat((x[ids], cx[ids])))
                loss = loss_fn(result, y[ids].repeat(2))
            else:
                loss = loss_fn(net(x[ids]), y[ids])
            loss.backward()
            opt.step()
            total += loss.detach() * len(ids)
        net.eval()
        with torch.no_grad():
            vl = float(loss_fn(net(vx), vy).item())
        tl = total.item() / len(x)
        require(np.isfinite(tl), "nonfinite training loss")
        hist.append(dict(epoch=ep, train_loss=tl, val_loss=vl))
        stop = st.update(ep, vl, net)
        if stop or ep == 1 or ep % 25 == 0:
            print(hist[-1], flush=True)
        if stop:
            break
    net.load_state_dict(st.weights)
    net.eval()
    p = np.tile(np.arange(1084), len(v))
    d = np.repeat(v, 1084)
    cand = np.column_stack((p, d, a["pd"][p, d])).astype(np.int64)
    j = np.searchsorted(v, va[:, 1]) * 1084 + va[:, 0]
    require(np.array_equal(cand[j], va), "validation lookup")
    with torch.no_grad():
        scores = (
            torch.cat([net(feat(cand[i : i + 2048])).sigmoid() for i in range(0, len(cand), 2048)])
            .cpu()
            .numpy()
        )
    s = scores[j]
    m = {**metrics(va[:, 2], s), **all_metrics(cand, scores, "D")}
    m["positive_rate"] = float((s >= 0.5).mean())
    z = scores.reshape(-1, 1084)
    m["top1_share"] = float((z == z.max(1, keepdims=True)).mean(0).max())
    m["score_sd_across_diseases"] = float(z.astype(float).std(0).mean())
    print("validation", m, flush=True)
    if smoke:
        print("Short check only")
    folder = output
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder / "history.csv", hist)
    np.savez_compressed(
        folder / "validation.npz", pair_ids=vi, pairs=cand, scores=scores, sampled_scores=s
    )
    params = {"decoder": net.state_dict(), "encoder": None if enc is None else enc.state_dict()}
    torch.save(params, folder / "weights.pt")
    meta = dict(
        repeat=r,
        fold=f,
        arm=arm,
        phase="validation",
        best_epoch=st.epoch,
        last_epoch=len(hist),
        val_loss=st.best,
        metrics=m,
        seed=seed,
        elapsed_s=time.monotonic() - start,
        **info,
        manifest="PGCLODA-release",
        hashes={n: sha(folder / n) for n in ("history.csv", "validation.npz", "weights.pt")},
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        cuda=torch.version.cuda,
        hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        gpu=os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    )

    (folder / "validation.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False), encoding="utf8"
    )
    return enc.cpu().eval(), net.cpu().eval()
