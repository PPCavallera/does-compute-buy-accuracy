import numpy as np

from ..base import FREE, Predictor, register

ALPHA = 0.15
ITERS = 12


def matrix(state, alpha=ALPHA, iters=ITERS):
    """PPR approximated by power iterations, all sources at once.

    P is the row-stochastic random walk. We iterate
    R <- (1-alpha) R P + alpha I, starting from R = alpha I. After `iters`
    rounds, R approaches the PPR truncated to paths of length <= iters.
    """
    A = state.A.astype(np.float32)
    if state.bipartite:
        n, nu = state.n, state.n_users
        square = np.zeros((n, n), dtype=np.float32)
        square[:nu, nu:] = A
        square[nu:, :nu] = A.T
        A = square

    deg = A.sum(axis=1, keepdims=True)
    deg[deg == 0] = 1.0
    P = A / deg

    n = A.shape[0]
    R = np.eye(n, dtype=np.float32) * alpha
    for _ in range(iters):
        R = (1.0 - alpha) * (R @ P)
        R[np.diag_indices(n)] += alpha

    if state.bipartite:
        return R[: state.n_users, state.n_users :]
    return R


@register
class PPR(Predictor):
    name = "ppr"
    family = FREE

    def __init__(self, alpha=ALPHA, iters=ITERS):
        self.alpha, self.iters = alpha, iters

    def prepare(self, ctx):
        self.state = ctx.state
        M = matrix(ctx.state, self.alpha, self.iters)
        self.M = M if ctx.state.bipartite else M + M.T
        return self

    def score(self, u, v):
        return self.state.read(self.M, u, v)
