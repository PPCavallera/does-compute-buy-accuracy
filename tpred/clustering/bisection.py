import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from .dendrogram import (
    COMPONENT,
    DHILLON,
    FIEDLER,
    SOLVER_FAILURE,
    Bipartition,
    Dendrogram,
)
from .fiedler import (
    Indivisible,
    SolverFailure,
    dhillon_vector,
    fiedler_vector,
)

MIN_SIZE = 8


def _cut_vector(nodes, v):
    """Balanced cut on a vector, by sorting.

    The sort is stable and breaks ties by node index, which makes the
    bipartition reproducible to the byte from one run to the next.
    """
    order = np.lexsort((nodes, v))
    m = len(nodes) // 2
    return nodes[order[:m]], nodes[order[m:]]


def _normalized_cut(W, left, right):
    """Normalized cut cost, to trace the quality of a bipartition."""
    inter = float(W[left][:, right].sum())
    vol_left = float(W[left].sum())
    vol_right = float(W[right].sum())
    if vol_left == 0 or vol_right == 0:
        return float("nan")
    return inter * (1.0 / vol_left + 1.0 / vol_right)


def _subgraph(W, nodes):
    """Induced subgraph. `nodes` carries GLOBAL indices, like W.

    There is deliberately no lookup table here. An earlier version had one,
    which indexed W — a global matrix — with positions within the active
    subgraph. The two coincided as long as every node was active, and diverged
    silently otherwise: mooc then reported 6780 connected components for 6795
    active nodes, which is impossible on a bipartite graph with 97 items.
    """
    return W[nodes][:, nodes]


def hierarchy(corpus, i_cut, min_size=MIN_SIZE):
    """Build the dendrogram on events [0, i_cut) only.

    Returns a Dendrogram whose bipartitions carry GLOBAL indices.

    The cut vector comes from the Fiedler vector of the group's Laplacian,
    which is the one operator the paper reports, and from Dhillon's
    co-clustering on a bipartite group. The reason stamped on each bipartition
    says which of the two produced it, so a tree can be read back.
    """
    n = corpus.n
    src = corpus.src[:i_cut]
    dst = corpus.dst[:i_cut]

    W = sp.coo_matrix(
        (np.ones(len(src), dtype=np.float64), (src, dst)), shape=(n, n)
    ).tocsr()
    W = W + W.T

    deg = np.asarray(W.sum(axis=1)).ravel()
    active = np.flatnonzero(deg > 0).astype(np.int32)
    if len(active) < 2:
        return Dendrogram(n=n, bipartitions=[], active=active, n_forced=0)

    bipartitions = []
    bipartite = corpus.bipartite
    n_users = corpus.n_users

    pool = [active]
    while True:
        pool.sort(key=len, reverse=True)
        target = next((g for g in pool if len(g) >= 2 * min_size), None)
        if target is None:
            break
        pool.remove(target)

        sub = _subgraph(W, target)

        n_comp, comp = connected_components(sub, directed=False)
        if n_comp > 1:
            sizes = np.bincount(comp)
            largest = int(np.argmax(sizes))
            g = target[comp == largest]
            d = target[comp != largest]
            bipartitions.append(
                Bipartition(target, g, d, COMPONENT, float("nan"))
            )
            pool += [g, d]
            continue

        reason = DHILLON if bipartite else FIEDLER
        try:
            if bipartite:
                left_nodes = target[target < n_users]
                right_nodes = target[target >= n_users]
                if len(left_nodes) < 2 or len(right_nodes) < 2:
                    raise Indivisible(
                        f"{len(left_nodes)} users and "
                        f"{len(right_nodes)} items: only one usable side"
                    )
                B = W[left_nodes][:, right_nodes]
                v = dhillon_vector(B)
                g, d = _cut_vector(
                    np.concatenate([left_nodes, right_nodes]), v
                )
            else:
                v = fiedler_vector(sub)
                g, d = _cut_vector(target, v)
        except Indivisible:
            continue
        except SolverFailure:
            half = len(target) // 2
            g, d = target[:half], target[half:]
            reason = SOLVER_FAILURE

        if len(g) == 0 or len(d) == 0:
            continue

        bipartitions.append(
            Bipartition(target, g, d, reason, _normalized_cut(W, g, d))
        )
        pool += [g, d]

    n_forced = 0
    for s in bipartitions:
        if s.reason != COMPONENT:
            break
        n_forced += 1

    return Dendrogram(
        n=n, bipartitions=bipartitions, active=active, n_forced=n_forced
    )
