"""Validate archived predictions and aggregate five fold means per repeat."""
from pathlib import Path
import argparse, json
import numpy as np
from helpers import metrics, all_metrics, require, write_csv
from splits import load_data, pair_indices, generate

AXES = {"random": "R", "peptide": "P", "disease": "D"}


def measure(a, setting, r, f, dest):
    axis = AXES[setting]
    ti, vi, ii = pair_indices(a, axis, r, f)
    require(
        np.array_equal(np.sort(np.r_[ti, vi, ii]), np.arange(len(a["pairs"]))), "split overlap"
    )
    test = a["pairs"][ii]
    row = dict(setting=setting, repeat=r, fold=f, train=len(ti), validation=len(vi), test=len(ii))
    with np.load(dest / "predictions.npz", allow_pickle=False) as u:
        b, s = u["pairs"], u["scores"]
        require(
            len(s) == len(b) and np.all(np.isfinite(s)) and s.min() >= 0 and s.max() <= 1, "scores"
        )
        if axis == "R":
            for key, ids in zip(["train_ids", "val_ids", "test_ids"], [ti, vi, ii]):
                require(np.array_equal(u[key], ids), key)
            require(np.array_equal(b, test), "random test pairs")
            sampled = s
        else:
            col = int(axis == "D")
            queries = np.flatnonzero(a[axis + "_roles"][r - 1, f - 1] == 2)
            width = (173, 1084)[col]
            require(np.array_equal(b[:, col], np.repeat(queries, width)), "queries")
            require(
                np.array_equal(b[:, 1 - col], np.tile(np.arange(width), len(queries))),
                "candidate IDs",
            )
            require(np.array_equal(b[:, 2], a["pd"][b[:, 0], b[:, 1]]), "candidate labels")
            require(np.array_equal(u["pair_ids"], ii), "sample IDs")
            idx = np.searchsorted(queries, test[:, col]) * width + test[:, 1 - col]
            sampled = s[idx]
            require(
                np.array_equal(b[idx], test) and np.array_equal(sampled, u["sampled_scores"]),
                "sampled",
            )
            row["macro_AP"] = all_metrics(b, s, axis)["macro_AP"]
    row.update(metrics(test[:, 2], sampled))
    return row


def aggregate(rows):
    out = []
    for setting in AXES:
        subset = [x for x in rows if x["setting"] == setting]
        if not subset:
            continue
        require(len(subset) == 25, "Need 25 folds for each selected setting")
        keys = ["AUROC", "AUPRC", "F1", "Accuracy", "Recall", "Precision"]
        if setting != "random":
            keys.append("macro_AP")
        for key in keys:
            repeats = np.array(
                [np.mean([z[key] for z in subset if z["repeat"] == r]) for r in range(1, 6)]
            )
            out.append(
                dict(
                    setting=setting,
                    metric=key,
                    mean=float(repeats.mean()),
                    sd5=float(repeats.std(ddof=1)),
                    **{"repeat_" + str(i + 1): float(v) for i, v in enumerate(repeats)},
                )
            )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent / "results")
    ap.add_argument("--setting", choices=list(AXES) + ["all"], default="all")
    ap.add_argument("--save", type=Path, help="Write recomputed fold and summary CSV files")
    args = ap.parse_args()
    a = load_data()
    require(np.array_equal(a["pd"], a["pm"] @ a["md"] > 0), "inferred labels")
    require(len(np.unique(a["pairs"][:, :2], axis=0)) == 29286, "sample pairs")
    for k, y in generate(a).items():
        require(np.array_equal(y, a[k]), k)
    rows = []
    for setting, axis in AXES.items():
        if args.setting not in (setting, "all"):
            continue
        for r in range(1, 6):
            ids = []
            for f in range(1, 6):
                ids.extend(pair_indices(a, axis, r, f)[2])
                dest = args.root / setting / f"r{r}_f{f}"
                row = measure(a, setting, r, f, dest)
                ref = json.loads((dest / "metrics.json").read_text())
                for k, v in row.items():
                    require(ref[k] == v if isinstance(v, str) else abs(ref[k] - v) < 1e-9, k)
                row.setdefault("macro_AP", "")
                rows.append(row)
            require(np.array_equal(np.sort(ids), np.arange(len(a["pairs"]))), "repeat coverage")
    summary = aggregate(rows)
    for row in summary:
        print("{setting:8} {metric:10} {mean:.6f} +/- {sd5:.6f}".format(**row))
    if args.save:
        args.save.mkdir(exist_ok=True, parents=True)
        write_csv(args.save / "folds.csv", rows)
        write_csv(args.save / "summary.csv", summary)
    print("PASS", len(rows), "folds")


if __name__ == "__main__":
    main()
