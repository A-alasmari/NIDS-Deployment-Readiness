"""Classification, calibration and selective-prediction metrics."""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def softmax(logits, T=1.0):
    z = np.asarray(logits, dtype=np.float64) / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def ece(probs, y, n_bins=15):
    """Expected Calibration Error (top-label, equal-width bins)."""
    conf = probs.max(1)
    correct = (probs.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return total


def brier(probs, y):
    """Multiclass Brier score: mean squared distance to the one-hot label."""
    onehot = np.eye(probs.shape[1])[y]
    return np.mean(np.sum((probs - onehot) ** 2, axis=1))


def nll(probs, y):
    return -np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, None)))


def msp_log_score(logits, T=1.0):
    """Tie-free ranking score, monotone in the max softmax probability:
    -log(1/MSP - 1) = -log(sum_{j != max} exp(z_j - z_max)). Unlike the MSP itself it
    does not saturate at 1.0 in floating point."""
    z = np.asarray(logits, dtype=np.float64) / T
    z = np.sort(z, axis=1)
    return -np.log(np.sum(np.exp(z[:, :-1] - z[:, -1:]), axis=1))


def risk_coverage(conf, errors):
    """Selective risk at every coverage level, accepting most-confident first.
    Errors are averaged within groups of tied scores (expected risk under random
    tie-breaking), so the curve never depends on row order."""
    order = np.argsort(-conf, kind="stable")
    c, err = conf[order], errors[order].astype(float)
    starts = np.flatnonzero(np.r_[True, c[1:] != c[:-1]])
    sums = np.add.reduceat(err, starts)
    sizes = np.diff(np.r_[starts, len(c)])
    err = np.repeat(sums / sizes, sizes)
    n = np.arange(1, len(err) + 1)
    return n / len(err), np.cumsum(err) / n


def aurc(conf, errors):
    return risk_coverage(conf, errors)[1].mean()


def selective_risk(conf, errors, coverage):
    cov, risk = risk_coverage(conf, errors)
    return risk[min(int(np.ceil(coverage * len(cov))) - 1, len(cov) - 1)]


def reliability_bins(probs, y, n_bins=15):
    conf = probs.max(1)
    correct = probs.argmax(1) == y
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            rows.append(((lo + hi) / 2, conf[m].mean(), correct[m].mean(), m.sum()))
    return np.array(rows)


def closed_set_report(probs, y, n_bins=15, rank_score=None):
    """rank_score: tie-free confidence for selective metrics (see msp_log_score);
    defaults to the MSP itself."""
    pred = probs.argmax(1)
    errors = pred != y
    conf = probs.max(1) if rank_score is None else rank_score
    return {k: float(v) for k, v in {
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "ece": ece(probs, y, n_bins),
        "brier": brier(probs, y),
        "nll": nll(probs, y),
        "aurc": aurc(conf, errors),
        "risk@90cov": selective_risk(conf, errors, 0.90),
        "risk@95cov": selective_risk(conf, errors, 0.95),
    }.items()}
