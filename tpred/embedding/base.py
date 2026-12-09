import numpy as np

TRANSDUCTIVE = "transductive"
INDUCTIVE = "inductive"


class Embedding:
    """Common contract. Subclass, decorate with @register."""

    name = None
    family = None
    needs_gpu = False

    def fit(self, ctx, dim):
        raise NotImplementedError

    def coordinates(self):
        """(Z, Z_valid) — [n, dim] float32 and [n] bool."""
        raise NotImplementedError

    def __repr__(self):
        return f"<{type(self).__name__} {self.name!r}>"


REGISTRY = {}


def register(cls):
    if cls.name is None or cls.family is None:
        raise ValueError(f"{cls.__name__} must define name and family")
    if cls.name in REGISTRY:
        raise ValueError(f"embedding name already taken: {cls.name}")
    REGISTRY[cls.name] = cls
    return cls


def initial_features(ctx, dim_in=8):
    """Node features, when the corpus provides none.

    No dataset in scope carries usable node features. We therefore manufacture
    some out of the structure and the time, which is honest provided we say so:
    a message-passing model without input features learns only the topology, and that
    notes that this is precisely where the gaps between architectures vanish.

    All these columns are computed on the visible past only, and normalized so
    that training does not depend on the dataset's scale.
    """
    state, c, i = ctx.state, ctx.corpus, ctx.i_cut
    n = c.n
    src, dst, t = c.src[:i], c.dst[:i], c.t[:i]

    deg = state.deg.astype(np.float32)
    events = np.zeros(n, dtype=np.float32)
    np.add.at(events, src, 1.0)
    np.add.at(events, dst, 1.0)

    last_t = np.full(n, -np.inf, dtype=np.float64)
    np.maximum.at(last_t, src, t)
    np.maximum.at(last_t, dst, t)
    age = np.where(np.isfinite(last_t), state.t_cut - last_t, 0.0)

    cols = [
        np.log1p(deg),
        np.log1p(events),
        np.log1p(age / max(ctx.H, 1e-9)),
        (deg > 0).astype(np.float32),
    ]
    if c.bipartite:
        cols.append((np.arange(n) >= c.n_users).astype(np.float32))

    X = np.stack(cols, axis=1).astype(np.float32)
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    return (X - mu) / sd
