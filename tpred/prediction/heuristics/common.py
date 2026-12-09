import numpy as np


def weighted_paths(state, w_left=None, w_mid=None):
    """Path count between enumerable pairs, with weighting.

    `w_mid` weights the intermediate node(s); `w_left` weights the second
    intermediate of the bipartite case, which is a left-side node.

    Unipartite : sum over common neighbours z of w_mid[z].
    Bipartite  : sum over paths u -> j -> w -> v, weighted by w_mid[j] and
                 w_left[w].

    With all weights at 1 we recover the plain path count.
    """
    B = state.binary()
    n = state.n

    if not state.bipartite:
        if w_mid is None:
            return B @ B
        return (B * w_mid[None, :n]) @ B

    nu = state.n_users
    wi = np.ones(state.n_items, dtype=np.float32) if w_mid is None else w_mid[nu:]
    wu = np.ones(nu, dtype=np.float32) if w_left is None else w_left[:nu]
    Bu = B * wi[None, :]
    Bw = B * wu[:, None]
    return Bu @ (B.T @ Bw)


def path_length(state):
    """2 when unipartite, 3 when bipartite. For display and comments."""
    return 3 if state.bipartite else 2
