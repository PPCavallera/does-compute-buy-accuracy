from ..base import FREE, Predictor, register
from .common import weighted_paths


def matrix(state):
    w = state.inverse_weight()
    return weighted_paths(state, w_left=w, w_mid=w)


@register
class ResourceAllocation(Predictor):
    name = "resource_allocation"
    family = FREE

    def prepare(self, ctx):
        self.state = ctx.state
        self.M = matrix(ctx.state)
        return self

    def score(self, u, v):
        return self.state.read(self.M, u, v)
