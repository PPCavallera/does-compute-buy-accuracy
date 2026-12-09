from dataclasses import dataclass

import numpy as np


@dataclass
class GraphState:
    """View of the graph restricted to events earlier than i_cut."""

    n: int
    n_users: int
    bipartite: bool
    i_cut: int
    t_cut: float
    A: np.ndarray
    t_last: np.ndarray
    deg: np.ndarray

    @property
    def n_items(self):
        return self.n - self.n_users

    def _idx(self, u, v):
        """Storage indices for an enumerated pair."""
        if self.bipartite:
            return u, v - self.n_users
        return u, v

    def count(self, u, v):
        """Number of past interactions of the pair."""
        i, j = self._idx(u, v)
        return self.A[i, j]

    def age(self, u, v):
        """Time elapsed since the last interaction. +inf when never seen."""
        i, j = self._idx(u, v)
        return self.t_cut - self.t_last[i, j]

    def binary(self):
        """Binary adjacency in float32, for the matrix products."""
        return (self.A > 0).astype(np.float32)

    def read(self, matrix, u, v, dtype=np.float32):
        """Extract from a dense matrix the values of the enumerated pairs.

        THE float32 CAST IS THE DEFAULT AND NOT A CONVENTION TO IGNORE. Every
        structural matrix in the package is already float32, so for them it is
        a no-op; but a model that computes in float64 loses its tail here, and
        silently. Measured on `hawkes`, whose decaying sum spans the whole
        double range: 747 distinct values over email-Enron's 10 153 pairs
        become 206 through this cast alone -- 0.5671 AP against 0.4947. That
        is a SECOND absorption on top of the one `hawkes` already documents,
        and it was found while fixing the first.

        `dtype=None` preserves the matrix's own dtype. Keeping float32 as the
        default is deliberate: it leaves the other 17 call sites bit-identical,
        so this parameter cannot move a published number by itself.
        """
        i, j = self._idx(u, v)
        out = matrix[i, j]
        return out if dtype is None else out.astype(dtype)

    def log_weight(self, base=np.e):
        """1/log(degree) weighting, zero below a degree of 2.

        A degree-1 neighbor connects nothing; a degree-2 one would give log(2)
        and an enormous weight. We set them to zero rather than letting an
        infinity propagate into the matrix product.
        """
        w = np.zeros_like(self.deg, dtype=np.float32)
        ok = self.deg > 1
        w[ok] = 1.0 / (np.log(self.deg[ok]) / np.log(base))
        return w

    def inverse_weight(self):
        """1/degree weighting, the one from Resource Allocation."""
        w = np.zeros_like(self.deg, dtype=np.float32)
        ok = self.deg > 0
        w[ok] = 1.0 / self.deg[ok]
        return w


def state_at(corpus, i_cut):
    """Build the state from events [0, i_cut) only."""
    src = corpus.src[:i_cut]
    dst = corpus.dst[:i_cut]
    t = corpus.t[:i_cut]
    t_cut = float(corpus.t[i_cut]) if i_cut < corpus.m else float(corpus.t[-1])

    if corpus.bipartite:
        shape = (corpus.n_users, corpus.n - corpus.n_users)
        li, lj = src, dst - corpus.n_users
    else:
        shape = (corpus.n, corpus.n)
        li, lj = src, dst

    A = np.zeros(shape, dtype=np.float32)
    np.add.at(A, (li, lj), 1.0)

    t_last = np.full(shape, -np.inf, dtype=np.float64)
    np.maximum.at(t_last, (li, lj), t)

    if not corpus.bipartite:
        A = A + A.T
        t_last = np.maximum(t_last, t_last.T)

    binary = A > 0
    deg = np.zeros(corpus.n, dtype=np.float32)
    if corpus.bipartite:
        deg[: corpus.n_users] = binary.sum(axis=1)
        deg[corpus.n_users :] = binary.sum(axis=0)
    else:
        deg[:] = binary.sum(axis=1)

    return GraphState(
        n=corpus.n,
        n_users=corpus.n_users,
        bipartite=corpus.bipartite,
        i_cut=i_cut,
        t_cut=t_cut,
        A=A,
        t_last=t_last,
        deg=deg,
    )
