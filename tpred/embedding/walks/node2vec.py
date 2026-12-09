import numpy as np

from ..base import TRANSDUCTIVE, Embedding, register
from .common import (
    NEGATIVES,
    WALK_LENGTH,
    WALKS,
    WINDOW,
    biased_walks,
    skipgram,
    square_adjacency,
)

P = 1.0
Q = 0.5


@register
class Node2Vec(Embedding):
    name = "node2vec"
    family = TRANSDUCTIVE
    needs_gpu = False

    def __init__(self, p=P, q=Q, walks=WALKS, length=WALK_LENGTH,
                 window=WINDOW, negatives=NEGATIVES):
        self.p, self.q = p, q
        self.walks, self.length = walks, length
        self.window, self.negatives = window, negatives

    def fit(self, ctx, dim=32):
        A = square_adjacency(ctx)
        rng = np.random.default_rng(ctx.seed)
        sequences = biased_walks(
            A, self.p, self.q, self.walks, self.length, rng
        )
        Z = skipgram(
            sequences, A.shape[0], dim, self.window, self.negatives, rng=rng
        )
        self.valid = np.asarray(ctx.state.deg > 0)
        Z[~self.valid] = 0.0
        self.Z = Z.astype(np.float32)
        return self

    def coordinates(self):
        return self.Z, self.valid
