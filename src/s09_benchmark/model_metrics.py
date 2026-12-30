import numpy as np

VALUES_AT_ONCE = 20_000_000


class SortedScores:
    def __init__(self, scores):
        scores = np.asarray(scores, dtype=np.float64)
        self.order = np.argsort(scores, kind="mergesort")
        s = scores[self.order]
        self.starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]]) if len(s) else np.zeros(0, int)
        self.scores = s
        self.n = len(s)


def sum_over_ties(sorted_, values):
    values = np.asarray(values)[..., sorted_.order]
    return np.add.reduceat(values, sorted_.starts, axis=-1)


def auroc(sorted_, y, w=None):
    y = np.asarray(y, dtype=np.float64)
    w = np.ones(sorted_.n) if w is None else np.asarray(w, dtype=np.float64)
    if not sorted_.n:
        return np.full(w.shape[:-1], np.nan) if w.ndim > 1 else np.nan
    pos, neg = sum_over_ties(sorted_, w * y), sum_over_ties(sorted_, w * (1 - y))
    below = np.cumsum(neg, axis=-1) - neg
    P, N = pos.sum(-1), neg.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((P > 0) & (N > 0), (pos * (below + neg / 2)).sum(-1) / (P * N), np.nan)


def aurocs(sorted_, ys, W):
    if not sorted_.n:
        return [np.full(len(W), np.nan) for _ in ys]
    Wo = np.asarray(W, dtype=np.float64)[:, sorted_.order]
    every = np.add.reduceat(Wo, sorted_.starts, axis=1)
    found = []
    for y in ys:
        pos = np.add.reduceat(Wo * np.asarray(y, dtype=np.float64)[sorted_.order], sorted_.starts, axis=1)
        neg = every - pos
        below = np.cumsum(neg, axis=1) - neg
        P, N = pos.sum(1), neg.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            found.append(np.where((P > 0) & (N > 0), (pos * (below + neg / 2)).sum(1) / (P * N), np.nan))
    return found


def average_precision(sorted_, y, w=None):
    y = np.asarray(y, dtype=np.float64)
    w = np.ones(sorted_.n) if w is None else np.asarray(w, dtype=np.float64)
    if not sorted_.n:
        return np.full(w.shape[:-1], np.nan) if w.ndim > 1 else np.nan
    pos, every = sum_over_ties(sorted_, w * y)[..., ::-1], sum_over_ties(sorted_, w)[..., ::-1]
    found, seen = np.cumsum(pos, -1), np.cumsum(every, -1)
    P = pos.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(P > 0, (pos * np.where(seen > 0, found / seen, 0)).sum(-1) / P, np.nan)


def calibration(p, y, w=None, groups=10):
    p, y = np.asarray(p, dtype=np.float64), np.asarray(y, dtype=np.float64)
    w = np.ones(len(p)) if w is None else np.asarray(w, dtype=np.float64)
    if not len(p) or w.sum() <= 0 or (w * y).sum() <= 0:
        return np.nan, np.nan
    order = np.argsort(p, kind="mergesort")
    p, y, w = p[order], y[order], w[order]
    edges = np.searchsorted(np.cumsum(w) / w.sum(), np.linspace(0, 1, groups + 1)[1:-1], side="right")
    gap = (
        sum(
            abs((w[a:b] * p[a:b]).sum() - (w[a:b] * y[a:b]).sum())
            for a, b in zip(np.r_[0, edges], np.r_[edges, len(p)])
            if b > a
        )
        / w.sum()
    )
    return float((w * p).sum() / (w * y).sum()), float(gap)


def bootstrap_weights(groups, number, seed):
    codes, groups = np.unique(np.asarray(groups), return_inverse=True)
    rng, size = np.random.default_rng(seed), len(codes)
    done, at_once = 0, max(1, VALUES_AT_ONCE // max(1, len(groups)))
    while done < number:
        n = min(at_once, number - done)
        counts = (
            rng.multinomial(size, np.full(size, 1 / size), size=n).astype(np.float32)
            if size
            else np.zeros((n, 0), np.float32)
        )
        yield counts[:, groups]
        done += n


def shared_aurocs(sets, number, seed):
    keys = list(sets)
    sizes = np.cumsum([0] + [len(sets[k][1]) for k in keys])
    orders = {k: SortedScores(sets[k][0]) for k in keys}
    groups = np.concatenate([np.asarray(sets[k][2]) for k in keys]) if keys else np.zeros(0)
    reps = {k: [] for k in keys}
    for W in bootstrap_weights(groups, number, seed):
        for i, k in enumerate(keys):
            reps[k].append(aurocs(orders[k], [sets[k][1]], W[:, sizes[i] : sizes[i + 1]])[0])
    return {
        k: (float(auroc(orders[k], sets[k][1])), np.concatenate(reps[k]) if reps[k] else np.zeros(0)) for k in keys
    }


def middle_interval(values, level=0.95):
    values = np.asarray(values, dtype=np.float64)
    values = values[~np.isnan(values)]
    if not len(values):
        return (np.nan, np.nan)
    return tuple(float(v) for v in np.quantile(values, [(1 - level) / 2, 1 - (1 - level) / 2]))
