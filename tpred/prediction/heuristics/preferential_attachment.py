from ..base import FREE, Predictor, register


@register
class PreferentialAttachment(Predictor):
    name = "preferential_attachment"
    family = FREE

    def prepare(self, ctx):
        self.deg = ctx.state.deg
        return self

    def score(self, u, v):
        return (self.deg[u] * self.deg[v]).astype("float32")
