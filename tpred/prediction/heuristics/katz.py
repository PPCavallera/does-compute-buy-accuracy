import numpy as np

from ..base import FREE, Predictor, register


def _zero_isolated(M, state):
    """Force the rows and columns of degree-zero nodes to exact zero.

    NOT COSMETIC. An isolated node's row is identically zero in every A^l, so
    Katz owes it exactly 0. But neither `eigh` nor `svd` returns that: the
    reconstruction leaves round-off at ~1e-16 of the matrix scale, and in the
    inductive stratum -- where EVERY node of the pair may be unseen, hence
    every true score zero -- that noise becomes the only thing separating the
    pairs. It then gets ranked.

    Measured before this function existed, on email-Enron's inductive stratum:
    AUC 0.4994 and AP 0.0680 against a chance of 0.0520, i.e. a lift of 1.31
    reported out of arithmetic noise. On mooc: AUC 0.5136, lift 1.30. Every
    other structural score in this directory sits at exactly 0.5000 there,
    which is the documented consequence of degree zero, and step 2 asserts it
    for EdgeBank.

    This is the unseen-endpoint failure mode in a new place. The same shape
    was measured on a matrix-factorisation model the paper does not report: an
    unseen user kept its N(0, 0.01) initialisation and the model reported
    0.7513 AUC inductive on mooc, out of pure round-off. A quantity that should
    carry no information carries noise instead, and the metric cannot tell the
    difference.
    """
    isolated = state.deg <= 0
    if not isolated.any():
        return M
    if state.bipartite:
        nu = state.n_users
        M[isolated[:nu], :] = 0.0
        M[:, isolated[nu:]] = 0.0
    else:
        M[isolated, :] = 0.0
        M[:, isolated] = 0.0
    return M

BETA_RATIO = 0.5


def matrix(state, beta_ratio=BETA_RATIO):
    """Katz similarity, exact. Returns (M, beta, rho).

    M carries the pairs' storage layout, i.e. [n, n] when unipartite and
    [n_users, n_items] when bipartite, so `state.read` applies unchanged.

    beta and rho are returned rather than recomputed by the caller: they are
    the by-product that makes the choice of beta checkable, and step 2 compares
    rho against an independent power iteration.
    """
    B = state.binary()

    if state.bipartite:
        U, sig, Vt = np.linalg.svd(B.astype(np.float64), full_matrices=False)
        rho = float(sig[0]) if len(sig) else 0.0
        if rho <= 0.0:
            return np.zeros_like(B), 0.0, 0.0
        beta = beta_ratio / rho
        w = beta * sig / (1.0 - (beta * sig) ** 2)
        M = ((U * w[None, :]) @ Vt).astype(np.float32)
        return _zero_isolated(M, state), beta, rho

    lam, Q = np.linalg.eigh(B.astype(np.float64))
    rho = float(np.abs(lam).max()) if len(lam) else 0.0
    if rho <= 0.0:
        return np.zeros_like(B), 0.0, 0.0
    beta = beta_ratio / rho
    w = beta * lam / (1.0 - beta * lam)
    M = (Q * w[None, :]) @ Q.T
    np.fill_diagonal(M, 0.0)
    return _zero_isolated(M.astype(np.float32), state), beta, rho


@register
class Katz(Predictor):
    name = "katz"
    family = FREE

    def __init__(self, beta_ratio=BETA_RATIO):
        self.beta_ratio = beta_ratio

    def prepare(self, ctx):
        self.state = ctx.state
        self.M, self.beta, self.rho = matrix(ctx.state, self.beta_ratio)
        return self

    def score(self, u, v):
        return self.state.read(self.M, u, v)
