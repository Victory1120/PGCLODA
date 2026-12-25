import numpy as np, csv, hashlib


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def metrics(y, s):
    # Ties grouped at each threshold. Trapezoidal PR area (not average precision).
    y, s = np.asarray(y, int), np.asarray(s, float)
    require(
        y.shape == s.shape and np.isfinite(s).all() and 0 < y.sum() < len(y),
        "bad scores or labels",
    )
    idx = np.argsort(-s, kind="stable")
    ends = np.flatnonzero(np.r_[np.diff(s[idx]) != 0, True])
    tp = np.cumsum(y[idx])[ends]
    fp = ends + 1 - tp
    tpr = np.r_[0, tp / tp[-1]]
    fpr = np.r_[0, fp / fp[-1]]
    pr = np.r_[1, tp / (ends + 1)]

    def area(x, v):
        return float(np.sum(np.diff(x) * (v[:-1] + v[1:]) * 0.5))

    hit = s >= 0.5
    n = int(y[hit].sum())
    return dict(
        AUROC=area(fpr, tpr),
        AUPRC=area(tpr, pr),
        F1=float(2 * n / (hit.sum() + y.sum())),
        Accuracy=float(np.mean(hit == y)),
        Recall=float(n / y.sum()),
        Precision=float(n / max(1, hit.sum())),
    )


def rank_metrics(y, s):
    m = metrics(y, s)
    idx = np.argsort(-s, kind="stable")
    ends = np.flatnonzero(np.r_[np.diff(s[idx]) != 0, True])
    tp = np.cumsum(y[idx])[ends]
    ap = np.sum(np.diff(np.r_[0, tp]) * (tp / (ends + 1))) / tp[-1]
    return m["AUROC"], m["AUPRC"], float(ap)


def all_metrics(b, s, axis):
    width = 173 if axis == "P" else 1084
    labels = b[:, 2].reshape(-1, width)
    macro = np.mean([rank_metrics(y, x) for y, x in zip(labels, s.reshape(labels.shape))], axis=0)
    names = ["AUROC", "AUPRC", "AP"]
    return {
        **dict(zip(["all_" + k for k in names], rank_metrics(b[:, 2], s))),
        **dict(zip(["macro_" + k for k in names], macro)),
        "all_prevalence": float(labels.mean()),
    }


class Stopper:
    def __init__(self, patience=25, delta=1e-4):
        self.patience = patience
        self.delta = delta
        self.best = float("inf")
        self.epoch = 0
        self.weights = None

    def update(self, epoch, loss, net):
        require(np.isfinite(loss), "non-finite validation loss")
        if loss < self.best - self.delta:
            self.best, self.epoch = loss, epoch
            self.weights = {k: v.detach().clone() for k, v in net.state_dict().items()}
        return epoch - self.epoch >= self.patience
