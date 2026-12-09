import numpy as np


def _prepare(scores, y):
    scores = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(y).ravel().astype(bool)
    if scores.shape != y.shape:
        raise ValueError(f"incompatible sizes: {scores.shape} and {y.shape}")
    return scores, y


def average_precision(scores, y):
    """Area under the precision-recall curve, scikit-learn's convention.

    AP = sum_k (R_k - R_{k-1}) * P_k, the thresholds being the DISTINCT score
    values. Grouping ties is what prevents a constant model from getting a
    different score depending on the pair enumeration order.
    """
    scores, y = _prepare(scores, y)
    n_pos = int(y.sum())
    if n_pos == 0 or len(y) == 0:
        return float("nan")

    order = np.argsort(-scores, kind="stable")
    s, yy = scores[order], y[order]

    ends = np.flatnonzero(np.diff(s)) if len(s) > 1 else np.array([], dtype=int)
    ends = np.concatenate([ends, [len(s) - 1]])

    tp = np.cumsum(yy)[ends]
    total = ends + 1
    precision = tp / total
    recall = tp / n_pos
    d_recall = np.diff(np.concatenate([[0.0], recall]))
    return float(np.sum(d_recall * precision))


def auc(scores, y):
    """Area under the ROC, via the Mann-Whitney rank statistic.

    Ties receive the average rank, otherwise a constant model would get an AUC
    that depends on the enumeration order instead of 0.5.

    A reminder on its interpretation: AUC is inflated by class imbalance, which
    is extreme here (0.066 positives on email-Enron). It is the AP that must be
    read; AUC only serves to compare against 0.5.
    """
    scores, y = _prepare(scores, y)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(scores, kind="stable")
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)

    s = scores[order]
    start = 0
    for end in np.flatnonzero(np.diff(s)).tolist() + [len(s) - 1]:
        if end > start:
            idx = order[start : end + 1]
            ranks[idx] = ranks[idx].mean()
        start = end + 1

    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def chance(y):
    """The AP a random score obtains: the proportion of positives.

    To be printed next to every AP. Without it an AP of 0.29 is unreadable: it
    is excellent in the inductive stratum (chance 0.023) and worthless in the
    transductive one (chance 0.293).
    """
    y = np.asarray(y).ravel().astype(bool)
    if len(y) == 0:
        return float("nan")
    n_pos = int(y.sum())
    return float(n_pos / len(y)) if n_pos else float("nan")


K_HITS = 10

_H = np.zeros(1, dtype=np.float64)


def _harmonic(k_max):
    global _H
    if k_max >= len(_H):
        size = max(int(k_max) + 1, 2 * len(_H))
        _H = np.concatenate(
            ([0.0], np.cumsum(1.0 / np.arange(1, size, dtype=np.float64)))
        )
    return _H


def _slots(r_lo, g):
    r_lo = np.asarray(r_lo, dtype=np.int64).ravel()
    g = np.asarray(g, dtype=np.int64).ravel()
    if r_lo.shape != g.shape:
        raise ValueError(f"incompatible sizes: {r_lo.shape} and {g.shape}")
    return r_lo, g


def mrr(r_lo, g):
    """Mean reciprocal rank over the positive slots of pairs.source_ranks.

    THE TIE CONVENTION DIFFERS FROM auc's, AND THE PRINCIPLE IS THE SAME.
    Both exist so that a constant score cannot get a result that depends on the
    enumeration order, which matters more here than anywhere: step 2 shows
    edgebank_tw is exactly constant on the two strata without shared history,
    and adamic_adar is constant across the whole inductive stratum. But AUC is LINEAR in the rank,
    so averaging the rank *is* the expectation; 1/rank is not, so the
    expectation has to be taken directly:

        E[1/rank] = (H[r_lo + g - 1] - H[r_lo - 1]) / g

    under uniform random tie-breaking, in closed form. Two alternatives were
    rejected with their symptom. The average rank gives a constant score
    2/(c+1) instead of H_c/c, wrong by a factor 2 at c = 142. The optimistic
    rank gives a constant score rank 1, hence MRR 1.0, which given how many
    models are flat within a stratum would be a catastrophe.

    Averaged over positive slots and not over sources: that is what makes mrr
    and hits_at_k the same quantity read two ways, and it is the convention
    published MRR numbers follow.
    """
    r_lo, g = _slots(r_lo, g)
    if len(r_lo) == 0:
        return float("nan")
    H = _harmonic(int((r_lo + g - 1).max()))
    return float(np.mean((H[r_lo + g - 1] - H[r_lo - 1]) / g))


def hits_at_k(r_lo, g, k=K_HITS):
    """Fraction of positive slots whose partner ranks in the top k.

    Expectation under the same uniform tie-breaking as mrr: of the g ranks the
    tie group occupies, those at or below k count.

        E[1[rank <= k]] = clip(k - r_lo + 1, 0, g) / g

    `k <= 0` RAISES rather than returning nan. An empty stratum is a
    meaningless question and gets nan; a non-positive cut is a bug in the
    caller, and as_f32's docstring is this repo's statement of the difference.
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    r_lo, g = _slots(r_lo, g)
    if len(r_lo) == 0:
        return float("nan")
    return float(np.mean(np.clip(k - r_lo + 1, 0, g) / g))


def mrr_chance(c):
    """The MRR a constant score obtains: mean of H_c / c over the slots.

    The counterpart of `chance` for the ranking metrics, and needed for the
    same reason: an MRR of 0.08 is excellent against 5880 candidates and
    worthless against 142. The text report prints it as `mrr_ch`; the latex
    sink leaves that one cell empty on purpose, because a single cell there
    would stand for one dataset's candidate count -- see render.py. It is also
    what the step 2 checks compare against.
    """
    c = np.asarray(c, dtype=np.int64).ravel()
    if len(c) == 0:
        return float("nan")
    H = _harmonic(int(c.max()))
    return float(np.mean(H[c] / c))


def hits_chance(c, k=K_HITS):
    """The Hits@k a constant score obtains: mean of min(k, c) / c."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    c = np.asarray(c, dtype=np.int64).ravel()
    if len(c) == 0:
        return float("nan")
    return float(np.mean(np.minimum(k, c) / c))


def mae(y_true, y_pred):
    """Mean absolute error. nan when there is nothing to compare."""
    a = np.asarray(y_true, dtype=np.float64).ravel()
    b = np.asarray(y_pred, dtype=np.float64).ravel()
    if len(a) == 0:
        return float("nan")
    return float(np.mean(np.abs(a - b)))


def spearman(a, b):
    """Rank correlation. nan with fewer than 3 points or a constant side."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if len(a) < 3:
        return float("nan")
    ra, rb = _average_ranks(a), _average_ranks(b)
    sa, sb = ra.std(), rb.std()
    if sa == 0 or sb == 0:
        return float("nan")
    return float(np.mean((ra - ra.mean()) * (rb - rb.mean())) / (sa * sb))


def _average_ranks(x):
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(1, len(x) + 1, dtype=np.float64)
    s = x[order]
    start = 0
    for end in np.flatnonzero(np.diff(s)).tolist() + [len(s) - 1]:
        if end > start:
            idx = order[start : end + 1]
            ranks[idx] = ranks[idx].mean()
        start = end + 1
    return ranks
