import numpy as np

from ..base import RECENCY, Predictor, register


@register
class DecayingRepertoire(Predictor):
    name = "decaying_repertoire"
    family = RECENCY

    def prepare(self, ctx):
        state, c, i = ctx.state, ctx.corpus, ctx.i_cut
        self.state = state
        self.tau = ctx.tau

        src, dst, t = c.src[:i], c.dst[:i], c.t[:i]
        weights = np.exp(-(state.t_cut - t) / self.tau).astype(np.float32)

        if c.bipartite:
            shape = (c.n_users, c.n - c.n_users)
            li, lj = src, dst - c.n_users
        else:
            shape = (c.n, c.n)
            li, lj = src, dst

        S = np.zeros(shape, dtype=np.float32)
        np.add.at(S, (li, lj), weights)
        if not c.bipartite:
            S = S + S.T
        self.S = S
        return self

    def score(self, u, v):
        return self.state.read(self.S, u, v)
