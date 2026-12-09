import numpy as np


def q_standard(W, labels):
    """Newman-Girvan modularity, in O(m) and with no n x n allocation.

    The naive form — `same = labels[:,None] == labels[None,:]` then
    `np.outer(deg, deg)[same]` — allocates two n x n matrices (681 MB each at
    n=9227) at EVERY value of k tested. The aggregated form goes through the
    membership matrix and only handles (k, k) ones.
    """
    seen = labels >= 0
    if not seen.any():
        return float("nan")
    deg = np.asarray(W.sum(axis=1)).ravel()
    m2 = deg[seen].sum()
    if m2 == 0:
        return float("nan")

    k = int(labels[seen].max()) + 1
    B = np.zeros((W.shape[0], k))
    B[np.flatnonzero(seen), labels[seen]] = 1.0
    agg = B.T @ (W @ B)
    dc = B.T @ deg
    return float((np.trace(agg) - dc @ dc / m2) / m2)


def q_barber(W, labels, n_users):
    """Barber's bipartite modularity.

    Q_B = (1/m) sum_ij (B_ij - k_i d_j / m) delta(g_i, g_j), where B is the
    user x item block, k the left-side degrees, d the right-side ones, and m
    the number of edges. The null model only draws pairs that can exist.
    """
    seen = labels >= 0
    if not seen.any():
        return float("nan")

    left = np.flatnonzero(seen & (np.arange(len(labels)) < n_users))
    right = np.flatnonzero(seen & (np.arange(len(labels)) >= n_users))
    if len(left) == 0 or len(right) == 0:
        return float("nan")

    block = W[left][:, right]
    m = float(block.sum())
    if m == 0:
        return float("nan")

    k = int(labels[seen].max()) + 1
    R = np.zeros((len(left), k))
    R[np.arange(len(left)), labels[left]] = 1.0
    S = np.zeros((len(right), k))
    S[np.arange(len(right)), labels[right]] = 1.0

    k_left = np.asarray(block.sum(axis=1)).ravel()
    d_right = np.asarray(block.sum(axis=0)).ravel()
    observed = float(np.trace(R.T @ (block @ S)))
    expected = float((R.T @ k_left) @ (S.T @ d_right)) / m
    return (observed - expected) / m


def modularity(W, labels, bipartite, n_users):
    """Dispatch on the graph type."""
    return q_barber(W, labels, n_users) if bipartite else q_standard(W, labels)


def choose_k(dendro, W, bipartite, n_users, steps=16):
    """Maximize train modularity over a grid SHIFTED BY n_forced.

    The shift is not cosmetic. The first n_forced bipartitions separate
    connected components: at k <= n_forced + 1 the partition describes no
    community structure, whatever the quality of the graph. Without the shift, a
    dataset with a high n_forced would see its grid entirely wasted on
    topological cuts, and the panel would compare unrelated steps from one
    dataset to the next.

    Returns (k, Q, table) where table lists every (k, Q) tried.
    """
    start = dendro.k_min_useful
    end = min(dendro.k_max, start + steps - 1)
    if start > dendro.k_max:
        k = dendro.k_max
        return (
            k,
            modularity(W, dendro.cut(k), bipartite, n_users),
            [(k, float("nan"))],
        )

    table = []
    for k in range(start, end + 1):
        q = modularity(W, dendro.cut(k), bipartite, n_users)
        table.append((k, q))

    valid = [(k, q) for k, q in table if np.isfinite(q)]
    if not valid:
        return start, float("nan"), table
    k, q = max(valid, key=lambda kq: kq[1])
    return k, q, table
