from ..base import FREE, Predictor, register


@register
class EdgeBankTimeWindow(Predictor):
    """Has the pair been seen in the last window of duration H.

    The window is relative to the dataset's span, never an absolute constant:
    the corpus runs from 4.2 days to 5.2 years, and a hardcoded 30 days would
    exceed contact-high-school's entire span.
    """

    name = "edgebank_tw"
    family = FREE

    def prepare(self, ctx):
        self.state = ctx.state
        self.window = ctx.H
        return self

    def score(self, u, v):
        return (self.state.age(u, v) <= self.window).astype("float32")
