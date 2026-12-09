import numpy as np

from ..base import TRANSDUCTIVE, Embedding, register
from .common import NEGATIVES, WINDOW, factorize, netmf_matrix, square_adjacency


@register
class DeepWalk(Embedding):
    name = "deepwalk"
    family = TRANSDUCTIVE
    needs_gpu = False

    def __init__(self, window=WINDOW, negatives=NEGATIVES):
        self.window, self.negatives = window, negatives

    def fit(self, ctx, dim=32):
        A = square_adjacency(ctx)
        M = netmf_matrix(A, self.window, self.negatives)
        self.Z, self.valid = factorize(
            M, dim, seen=np.asarray(ctx.state.deg > 0)
        )
        return self

    def coordinates(self):
        return self.Z, self.valid
