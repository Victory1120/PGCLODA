"""Run one or more PGCLODA folds and score the held-out candidates."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from helpers import require, metrics, all_metrics
from splits import load_data
import random_pair, peptide, disease


@torch.no_grad()
def cold_scores(a, r, f, axis, enc, net, dest):
    # Replay validation on CPU before scoring the disjoint outer test.
    P = axis == "P"
    mod = peptide if P else disease
    role, k, val, _, vi, y = mod.fold(a, r, f)
    for outer in [False, True]:
        q = np.flatnonzero(role == 2) if outer else val
        if P:
            adj, x, mask, n, *_ = mod.pgraph(a, y, k, k, q)
            pi, di = np.repeat(q, 173), np.tile(np.arange(173), len(q))
        else:
            adj, x, mask, n, *_ = mod.graph(a, y, k, k, q, True)
            pi, di = np.tile(np.arange(1084), len(q)), np.repeat(q, 1084)
        g, x, mask = map(torch.as_tensor, (adj, x, mask))
        base = enc(g[:n, :n].contiguous(), x[:n])
        z = enc(g, x, mask)
        require(torch.allclose(base, z[:n], rtol=1e-4, atol=1e-4), "query changed support")
        if P:
            feats = torch.cat([z[n + np.searchsorted(q, pi)], base[len(k) + di]], 1)
        else:
            feats = torch.cat([base[pi], z[n + np.searchsorted(q, di)]], 1)
        scores = torch.cat([net(t).sigmoid() for t in feats.split(2048)]).numpy()
        cand = np.column_stack((pi, di, a["pd"][pi, di])).astype(np.int64)
        col = 0 if P else 1
        ii = np.flatnonzero(role[a["pairs"][:, col]] == 2) if outer else vi
        b = a["pairs"][ii]
        idx = np.searchsorted(q, b[:, col]) * (173 if P else 1084) + b[:, 1 - col]
        require(np.array_equal(cand[idx], b), "candidate lookup")
        if not outer:
            with np.load(dest / "validation.npz", allow_pickle=False) as u:
                require(
                    np.array_equal(u["pairs"], cand) and np.array_equal(u["pair_ids"], vi),
                    "validation IDs",
                )
                require(np.max(np.abs(u["scores"] - scores)) < 0.001, "validation replay failed")
        else:
            np.savez_compressed(
                dest / "predictions.npz",
                pairs=cand,
                scores=scores,
                sampled_scores=scores[idx],
                pair_ids=ii,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--setting", choices=["random", "peptide", "disease", "all"], required=True
    )
    parser.add_argument("--repeat", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--fold", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--all-folds", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Short pipeline test only")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=Path("runs"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device.index or 0)
    a = load_data()
    axes = {"random": "R", "peptide": "P", "disease": "D"}
    folds = (
        [(r, f) for r in range(1, 6) for f in range(1, 6)]
        if args.all_folds
        else [(args.repeat, args.fold)]
    )
    from evaluate import measure

    for setting, axis in axes.items():
        if args.setting not in ("all", setting):
            continue
        for r, f in folds:
            dest = args.output / ("smoke" if args.smoke else "full") / setting / f"r{r}_f{f}"
            if (dest / "metrics.json").exists():
                print("Already completed", dest)
                continue
            dest.mkdir(exist_ok=True, parents=True)
            print(setting, r, f, device, flush=True)
            if axis == "R":
                best = random_pair.fit(a, r, f, device, args.smoke, dest)
            else:
                module = peptide if axis == "P" else disease
                enc, net = module.run(a, r, f, axis + "5", device, args.smoke, dest)
                best = json.loads((dest / "validation.json").read_text())["best_epoch"]
                cold_scores(a, r, f, axis, enc, net, dest)
            row = measure(a, setting, r, f, dest)
            row.update(best_epoch=best, smoke=args.smoke)
            (dest / "metrics.json").write_text(json.dumps(row, indent=2, allow_nan=False))
            print(row, flush=True)


if __name__ == "__main__":
    main()
