from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


@dataclass
class Blocks:
    """Block-level statistics at one cut. Read-only for predictors."""

    k: int
    block: np.ndarray
    sizes: np.ndarray
    theta: np.ndarray
    lam: np.ndarray
    pi: np.ndarray
    affinity: np.ndarray
    newcomer_degraded: bool
    n_newcomers: int

    @property
    def n_blocks(self):
        """Real blocks plus the newcomer one."""
        return self.k + 1

    def describe(self):
        mark = " (newcomer row degraded)" if self.newcomer_degraded else ""
        return (
            f"k={self.k} (+newcomer) sizes {self.sizes.min()}..{self.sizes.max()} "
            f"newcomers={self.n_newcomers} "
            f"theta in [{self.theta.min():.2e}, {self.theta.max():.2e}]{mark}"
        )


def _pair_capacity(sizes, bipartite, n_users_per_block):
    """Number of pairs each block pair can hold, as a [k+1, k+1] float64.

    The denominator of a density, and it is NOT sizes outer sizes. Within one
    block only the distinct unordered pairs exist, and on a bipartite graph
    only the user x item ones do -- applying the unipartite count there would
    divide by pairs that cannot exist, which is the same class of silent fault
    as using the standard null model on a bipartite graph (see modularity.py).
    """
    if bipartite:
        items = sizes - n_users_per_block
        cap = np.outer(n_users_per_block, items) + np.outer(items, n_users_per_block)
        np.fill_diagonal(cap, n_users_per_block * items)
    else:
        cap = np.outer(sizes, sizes).astype(np.float64)
        np.fill_diagonal(cap, sizes * (sizes - 1) / 2.0)
    return np.maximum(cap.astype(np.float64), 1.0)


def _aggregate(block, n_blocks, src, dst, weight):
    """Symmetric [n_blocks, n_blocks] sum of `weight` over block pairs.

    Through bincount on a flattened pair index rather than a membership matrix:
    the aggregation is over edges, so it costs O(m) and never allocates an
    n x n_blocks intermediate.
    """
    bu, bv = block[src], block[dst]
    flat = np.minimum(bu, bv) * n_blocks + np.maximum(bu, bv)
    total = np.bincount(flat, weights=weight, minlength=n_blocks * n_blocks)
    M = total.reshape(n_blocks, n_blocks)
    return M + M.T - np.diag(np.diag(M))


def blocks_at(corpus, i_cut, labels, *, tau, i_prev=0):
    """Build the Blocks of one cut from a Dendrogram cut's labels.

    `labels` is [n] int32 with -1 on the nodes that have no edge before
    `i_cut`; those become the newcomer block. `i_prev` is the predecessor cut
    the newcomer density row is estimated on -- 0 means none available, and the
    row then degrades to the global pair density.

    Reads events [0, i_cut) only. Nothing past the cut is touched, which is the
    same contract Context enforces on predictors.
    """
    n = corpus.n
    src, dst, t = corpus.src[:i_cut], corpus.dst[:i_cut], corpus.t[:i_cut]
    t_cut = float(t[-1]) if len(t) else 0.0

    real = labels[labels >= 0]
    k = int(real.max()) + 1 if len(real) else 0
    n_blocks = k + 1

    block = np.where(labels >= 0, labels, k).astype(np.int32)
    sizes = np.bincount(block, minlength=n_blocks).astype(np.int64)
    n_newcomers = int((labels < 0).sum())

    n_users_per_block = np.bincount(
        block[: corpus.n_users], minlength=n_blocks
    ).astype(np.float64)
    cap = _pair_capacity(sizes.astype(np.float64), corpus.bipartite, n_users_per_block)

    ones = np.ones(len(src), dtype=np.float64)
    counts = _aggregate(block, n_blocks, src, dst, ones)
    theta = counts / cap

    decay = np.exp(-(t_cut - t) / max(float(tau), 1e-9))
    lam = _aggregate(block, n_blocks, src, dst, decay) / cap

    inc = sp.coo_matrix(
        (np.ones(2 * len(src), dtype=np.float32),
         (np.concatenate([src, dst]), np.concatenate([block[dst], block[src]]))),
        shape=(n, n_blocks),
    ).tocsr()
    pi = np.asarray(inc.todense(), dtype=np.float32)
    row = pi.sum(axis=1, keepdims=True)
    np.divide(pi, row, out=pi, where=row > 0)

    theta, degraded = _newcomer_row(
        corpus, i_cut, i_prev, block, n_blocks, theta, cap, tau=tau, t_cut=t_cut
    )
    lam, _ = _newcomer_row(
        corpus, i_cut, i_prev, block, n_blocks, lam, cap,
        tau=tau, t_cut=t_cut, decayed=True,
    )

    return Blocks(
        k=k,
        block=block,
        sizes=sizes,
        theta=theta,
        lam=lam,
        pi=pi,
        affinity=_newcomer_affinity(corpus, i_cut, i_prev),
        newcomer_degraded=degraded,
        n_newcomers=n_newcomers,
    )


def _newcomer_affinity(corpus, i_cut, i_prev):
    """[n] float32: share of a node's neighbours that were new at i_prev.

    THE ONLY PER-NODE QUANTITY IN THIS FILE THAT SURVIVES THE INDUCTIVE
    STRATUM, and it exists because the obvious ones do not. On an inductive
    pair the newcomer endpoint v has no neighbours, so pi[v] is the zero row;
    and the newcomer block holds nodes with no edges, so nobody has a neighbour
    in it and pi[u, k] is zero too. Every cross profile is therefore
    identically zero exactly where a block prior is supposed to speak --
    measured on email-Enron, pi_u_bv, pi_v_bu and pi_dot each took ONE distinct
    value over the 423 inductive pairs.

    This one asks a different question: how much does u tend to attach to
    people who were new? It is per node, non-zero, it varies, and both halves
    are strictly before the cut -- neighbours on [0, i_cut), newcomer status on
    [0, i_prev).

    Zero when there is no predecessor window, like the newcomer density row,
    and zero for a node with no neighbours, which is the honest value: there is
    nothing to describe.
    """
    out = np.zeros(corpus.n, dtype=np.float64)
    if i_prev < 2 or i_prev >= i_cut:
        return out.astype(np.float32)

    deg_prev = np.zeros(corpus.n, dtype=np.int64)
    np.add.at(deg_prev, corpus.src[:i_prev], 1)
    np.add.at(deg_prev, corpus.dst[:i_prev], 1)
    was_new = deg_prev == 0

    src, dst = corpus.src[:i_cut], corpus.dst[:i_cut]
    deg = np.zeros(corpus.n, dtype=np.float64)
    np.add.at(deg, src, 1.0)
    np.add.at(deg, dst, 1.0)

    hits = np.zeros(corpus.n, dtype=np.float64)
    np.add.at(hits, src, was_new[dst].astype(np.float64))
    np.add.at(hits, dst, was_new[src].astype(np.float64))

    np.divide(hits, deg, out=out, where=deg > 0)
    return out.astype(np.float32)


def _newcomer_row(
    corpus, i_cut, i_prev, block, n_blocks, M, cap, *, tau, t_cut, decayed=False
):
    """M[k, :], estimated on [i_prev, i_cut), and whether it degraded.

    KEPT AS ITS OWN ROW RATHER THAN FOLDED INTO THE ESTIMATOR. The other rows
    are rates measured at the cut; this one is measured on an earlier window
    and applied to a different population. Writing both into one array without
    saying so would read as one quantity when it is two, and the
    `newcomer_degraded` flag is the only thing that distinguishes them.

    `decayed` applies the same exp(-age / tau) weight the lam aggregation uses,
    so the newcomer row of lam is on lam's scale rather than on theta's.
    """
    k = n_blocks - 1
    fallback = M[:k, :k].sum() / max(cap[:k, :k].sum(), 1.0)

    if i_prev < 2 or i_prev >= i_cut:
        M[k, :] = fallback
        M[:, k] = M[k, :]
        return M, True

    deg_prev = np.zeros(corpus.n, dtype=np.int64)
    np.add.at(deg_prev, corpus.src[:i_prev], 1)
    np.add.at(deg_prev, corpus.dst[:i_prev], 1)
    fresh = deg_prev == 0

    s = corpus.src[i_prev:i_cut]
    d = corpus.dst[i_prev:i_cut]
    t = corpus.t[i_prev:i_cut]
    weight = (
        np.exp(-(t_cut - t) / max(float(tau), 1e-9))
        if decayed
        else np.ones(len(t), dtype=np.float64)
    )

    from_fresh, to_fresh = fresh[s], fresh[d]
    landed = np.concatenate([block[d[from_fresh]], block[s[to_fresh]]])
    mass = np.concatenate([weight[from_fresh], weight[to_fresh]])
    if len(landed) == 0:
        M[k, :] = fallback
        M[:, k] = M[k, :]
        return M, True

    hits = np.bincount(landed, weights=mass, minlength=n_blocks).astype(np.float64)
    M[k, :] = hits / cap[k, :]
    M[:, k] = M[k, :]
    return M, False
