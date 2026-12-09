import numpy as np

from ..formats.timestamps import guess_timescale

WINDOWS = [
    (60, "1 min"),
    (300, "5 min"),
    (900, "15 min"),
    (3600, "1 h"),
    (6 * 3600, "6 h"),
    (86400, "1 d"),
    (7 * 86400, "1 w"),
    (30 * 86400, "1 mo"),
    (365 * 86400, "1 y"),
]


def pick_window(span_seconds, target):
    """Natural window whose snapshot count best approaches the target.

    Deviation measured in log: going from 50 to 100 snapshots is the same
    "deviation" as from 100 to 200, which an absolute difference would not
    capture.
    """
    best = min(
        WINDOWS,
        key=lambda w: abs(np.log((span_seconds / w[0]) / target))
        if span_seconds / w[0] > 0
        else np.inf,
    )
    return best


def snapshot_grid(t_min, t_max, target=100):
    """Window width, its label and the window count, for a span in SECONDS.

    Split out of `snapshot_stats` because a snapshot-sequence operator
    needs the same grid: a snapshot sequence is what makes a cluster metastable
    rather than merely dense, and comparing the two clustering arms only means
    something if they slice time identically.
    """
    span = t_max - t_min
    width, label = pick_window(span, target)
    return width, label, max(1, int(np.ceil(span / width)))


def snapshot_index(t, t_min, width, n_bins):
    """Window index of each timestamp, in SECONDS, clipped to the last window.

    The clip is what puts `t_max` itself in the final window instead of in a
    window past the end: `ceil` gives n_bins windows, so the exact right edge
    would land at index n_bins.
    """
    return np.minimum(((t - t_min) / width).astype(np.int64), n_bins - 1)


def snapshot_bounds(index, n_bins):
    """First position of each window, for an index array ALREADY SORTED.

    Returns [n_bins + 1] so that window i spans positions
    [bounds[i], bounds[i + 1]).

    Sortedness is the caller's job, and the two callers get it differently.
    `snapshot_stats` sorts explicitly because its node stream interleaves both
    endpoints of each edge. A Corpus needs no sort at all: `t` is already
    non-decreasing by invariant, and `snapshot_index` is monotone in t, so the
    index it returns is non-decreasing for free.
    """
    return np.searchsorted(index, np.arange(n_bins + 1))


def snapshot_stats(src, dst, ts, node_ids=None, node_ts=None, *, target=100):
    """Slice into equal windows and aggregate size + turnover."""
    if node_ids is None:
        node_ids = np.concatenate([src, dst])
        node_ts = np.concatenate([ts, ts])

    scale = guess_timescale(ts.min(), ts.max())
    t_min, t_max = ts.min() / scale, ts.max() / scale
    width, label, n_bins = snapshot_grid(t_min, t_max, target)

    def binned(values, stamps):
        """Sort by window and return the list of unique sets per bin."""
        idx = snapshot_index(stamps / scale, t_min, width, n_bins)
        order = np.argsort(idx, kind="stable")
        idx, values = idx[order], values[order]
        bounds = snapshot_bounds(idx, n_bins)
        return [np.unique(values[bounds[i] : bounds[i + 1]]) for i in range(n_bins)]

    lo = np.minimum(src, dst)
    hi = np.maximum(src, dst)
    key = lo * (max(src.max(), dst.max()) + 1) + hi

    nodes_per = binned(node_ids, node_ts)
    edges_per = binned(key, ts)

    n_nodes = np.array([len(s) for s in nodes_per])
    n_edges = np.array([len(s) for s in edges_per])
    alive = n_edges > 0
    non_empty = int(alive.sum())

    def churn(seq):
        """Mean Jaccard between consecutive windows *both of them active*.

        Excluding empty windows is not cosmetic: an active -> empty transition
        (the night, for contact-high-school) would give a Jaccard of 1 and make
        the day/night alternation of the sampling grid pass for graph turnover.
        Measured: nu would go from 0.27 to 0.41 on that dataset.
        """
        vals = []
        for i in range(len(seq) - 1):
            if not (alive[i] and alive[i + 1]):
                continue
            prev, cur = seq[i], seq[i + 1]
            inter = len(np.intersect1d(prev, cur, assume_unique=True))
            union = len(prev) + len(cur) - inter
            vals.append(1.0 - inter / union)
        return float(np.mean(vals)) if vals else float("nan")

    return {
        "window": label,
        "snapshots": n_bins,
        "empty": n_bins - non_empty,
        "nodes_mean": n_nodes[alive].mean() if non_empty else float("nan"),
        "edges_mean": n_edges[alive].mean() if non_empty else float("nan"),
        "nodes_max": int(n_nodes.max()),
        "edges_max": int(n_edges.max()),
        "nu": churn(nodes_per),
        "eps": churn(edges_per),
    }
