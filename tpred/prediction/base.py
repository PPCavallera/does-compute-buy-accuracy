from dataclasses import dataclass, field

import numpy as np

FREE = "free"
RECENCY = "recency"
LIGHT = "light"
DEEP = "deep"

FAMILY_ORDER = [FREE, RECENCY, LIGHT, DEEP]


@dataclass
class Context:
    """Everything a predictor may read, and nothing more.

    Deliberately without access to the full corpus beyond i_cut: the exposed
    arrays are already truncated. A predictor therefore cannot look at the
    future even if it wants to.
    """

    corpus: object
    i_cut: int
    state: object
    H: float
    tau: float
    seed: int = 0
    i_fit: int | None = None
    labels: np.ndarray | None = None
    Z: np.ndarray | None = None
    blocks: object | None = None
    extra: dict = field(default_factory=dict)

    @property
    def n(self):
        return self.corpus.n

    @property
    def bipartite(self):
        return self.corpus.bipartite

    def events(self):
        """The visible edges: (src, dst, t), truncated at i_cut."""
        c, i = self.corpus, self.i_cut
        return c.src[:i], c.dst[:i], c.t[:i]


class Predictor:
    """Common contract. Subclass, decorate with @register."""

    name = None
    family = None
    needs_gpu = False
    bipartite_only = False
    unipartite_only = False
    needs_embedding = None
    needs_clustering = None

    def prepare(self, ctx):
        """Compute everything independent of the pairs. Returns self."""
        raise NotImplementedError

    def score(self, u, v):
        """Scores of the (u, v) pairs, in float32, larger = more likely."""
        raise NotImplementedError

    def applicable(self, corpus):
        if self.bipartite_only and not corpus.bipartite:
            return False
        if self.unipartite_only and corpus.bipartite:
            return False
        return True

    def __repr__(self):
        return f"<{type(self).__name__} {self.name!r}>"


REGISTRY = {}


def register(cls):
    """Registration decorator. Rejects duplicate names."""
    if cls.name is None or cls.family is None:
        raise ValueError(f"{cls.__name__} must define name and family")
    if cls.name in REGISTRY:
        raise ValueError(f"predictor name already taken: {cls.name}")
    REGISTRY[cls.name] = cls
    return cls


def by_family(family=None, corpus=None):
    """The registry's classes, filtered then sorted by increasing cost."""
    out = [
        c
        for c in REGISTRY.values()
        if (family is None or c.family == family)
        and (corpus is None or c().applicable(corpus))
    ]
    return sorted(out, key=lambda c: (FAMILY_ORDER.index(c.family), c.name))


def as_f32(x, n, name=""):
    """Check a score output: float32, expected size, finite.

    RAISES RATHER THAN WHITEWASHING, and that is the point. The previous
    version applied nan_to_num(nan=0.0, posinf=0.0, neginf=0.0), which is not a
    guardrail but a whitewash: `state.age()` returns +inf for a pair NEVER
    SEEN, so posinf=0.0 made "never seen" pass for "seen just now" — the most
    damaging inversion possible, and a silent one.

    A non-finite score is a bug in the model. Flagging it is the only useful
    response; replacing it with a plausible value makes it unfindable.
    """
    a = np.asarray(x, dtype=np.float32).ravel()
    if a.shape[0] != n:
        raise ValueError(f"{name}: score of size {a.shape[0]}, expected {n}")
    bad = ~np.isfinite(a)
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        raise ValueError(
            f"{name}: {int(bad.sum())} non-finite score(s) out of {n}, "
            f"first at index {i} (value {a[i]})"
        )
    return a
