import numpy as np

K_NEIGHBORS = 20
TIME_DIM = 100
CHUNK = 1_000_000

REFERENCE_EVENTS = 23093


def epochs_for(ctx, epochs_at_reference):
    """Passes over [0, i_cut) that spend the reference dataset's budget.

    At least one: on a dataset larger than the budget a single pass already
    overspends it, and returning zero would report an untrained model as a
    trained one -- the failure mode this whole constant exists to remove.

    THE UNIT IS EVENT-UPDATES, epochs x i_cut, and the reference is
    email-Enron because that is the dataset the selection ran on. A model
    asking for E epochs there gets E * REFERENCE_EVENTS event-updates
    everywhere: an equal budget by construction, and fewer passes on the
    larger datasets. That second half is a real limitation, and the paper
    states it rather than hiding it in a constant.

    ONE RULE FOR THE FOUR, which is the point of this function. Each model's
    epoch count is selected on the CALIBRATION window -- train on [0, i_fit),
    select on [i_fit, i_split) -- over the grid {3, 20, 60, 150, 300, 600,
    1200}, so neither the fitting loss nor the test window picks it. Three
    files select the cap (tgn, tgat, graphmixer) and one a real turn (jodie,
    300). Each module docstring carries its own curve. The tier used to run at
    150/300/3/3, and its ranking then was its budget's ranking rather than the
    architectures'.

    THE CAP IS A PLATEAU, NOT A LOWER BOUND, AND THAT WAS WORTH MEASURING.
    Three of the four select 1200 and "the curve has not turned" invites the
    reading that a larger budget hides a better model. Carried to
    2400/4800/9600 under the same rule and the same calibration window, it
    does not. Validation AP on email-Enron:

                  1200      2400      4800      9600    spread
       tgn      0.5113    0.5009    0.5084    0.4896    0.0217
       tgat     0.5264    0.5247    0.5337    0.5215    0.0122
       jodie    0.4577    0.4585    0.4048    0.4140    0.0537
       gmixer   0.4269    0.4266    0.3986    0.4462    0.0476

    NOT ONE OF THE FOUR RISES MONOTONICALLY, and each spread is the size of a
    run-to-run gap rather than of a trend: re-running the 1200 point
    reproduces tgat and graphmixer EXACTLY but moves tgn by 0.0176 and jodie
    by 0.0060 -- the two whose memory update goes through `scatter_add_`,
    which is where CUDA stops being reproducible. So tgn's whole extended
    curve, 0.0217 wide, sits inside its own 0.018 of run-to-run noise.

    The steep part is real and lies BELOW the cap: tgn goes 0.1524 -> 0.4937
    between 3 and 1200. It is past 1200 that eight times the budget buys
    nothing. Single runs, on the reference dataset only, as the original
    selection was.
    """
    return max(
        1,
        round(epochs_at_reference * REFERENCE_EVENTS / max(1, ctx.i_cut)),
    )


def device():
    """The GPU when there is one, the CPU otherwise."""
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def temporal_neighborhood(ctx, K=K_NEIGHBORS):
    """The K most recent neighbours of each node, before the cut.

    Returns (neighbors, ages, mask) in [n, K]. Unfilled slots carry a zero
    mask: a node with fewer than K neighbours must not be assigned neighbour 0
    by default, which is a real node.
    """
    c, i = ctx.corpus, ctx.i_cut
    n = c.n
    src, dst, t = c.src[:i], c.dst[:i], c.t[:i]

    a = np.concatenate([src, dst])
    b = np.concatenate([dst, src])
    tt = np.concatenate([t, t])

    order = np.lexsort((tt, a))
    a, b, tt = a[order], b[order], tt[order]

    neighbors = np.zeros((n, K), dtype=np.int64)
    ages = np.zeros((n, K), dtype=np.float32)
    mask = np.zeros((n, K), dtype=np.float32)

    bounds = np.searchsorted(a, np.arange(n + 1))
    for u in range(n):
        lo, hi = bounds[u], bounds[u + 1]
        if hi == lo:
            continue
        taken = min(K, hi - lo)
        recent = slice(hi - taken, hi)
        neighbors[u, :taken] = b[recent]
        ages[u, :taken] = ctx.state.t_cut - tt[recent]
        mask[u, :taken] = 1.0
    return neighbors, ages, mask


_CLASSES = {}


def _build_classes():
    """The nn.Module subclasses, built once on first use.

    THEY CANNOT BE DECLARED AT MODULE LEVEL, because `nn.Module` is their base
    class and evaluating a `class` statement needs that base to exist. Building
    them inside a function is what keeps `import tpred.prediction` free of
    torch. The result is cached because the classes must be the IDENTICAL
    objects across calls: two separately built networks would fail isinstance
    against each other, and a state dict would not transfer.
    """
    if _CLASSES:
        return _CLASSES

    import torch
    import torch.nn as nn

    class TimeEncoder(nn.Module):
        """Functional encoding of elapsed time, FIXED and not learned.

        cos(w_k * dt) with frequencies in geometric progression. That is
        GraphMixer's choice, and its paper makes an explicit argument of it: a
        LEARNED time encoding is often harmful. One of the rare architectures where
        removing parameters improves the result.

        Durations enter normalized by the horizon, never as raw seconds: the corpus
        runs from 4.2 days to 5.2 years of span.
        """

        def __init__(self, dim=TIME_DIM, H=1.0):
            super().__init__()
            self.H = H
            w = 1.0 / (10.0 ** np.linspace(0, 9, dim))
            self.register_buffer("w", torch.as_tensor(w, dtype=torch.float32))

        def forward(self, dt):
            return torch.cos(dt[..., None] / self.H * self.w)

    class LinkHead(nn.Module):
        """MLP over the concatenation of both encodings.

        Here the MLP is defensible, unlike in the GNN case: the temporal encodings
        are not node embeddings in the labeling-trick sense, they depend on the
        HISTORY and therefore distinguish two automorphic nodes with different
        histories.
        """

        def __init__(self, dim, hidden=64):
            super().__init__()
            self.f = nn.Sequential(
                nn.Linear(2 * dim, hidden), nn.ReLU(), nn.Linear(hidden, 1)
            )

        def forward(self, zu, zv):
            return self.f(torch.cat([zu, zv], dim=-1)).squeeze(-1)

    _CLASSES.update(TimeEncoder=TimeEncoder, LinkHead=LinkHead)
    return _CLASSES


def __getattr__(name):
    """Resolve the torch classes on attribute access. PEP 562.

    This is what lets `from .common import LinkHead` keep working without
    making the import eager: the name reaches here only when a caller actually
    touches it, by which point it is inside a function body.
    """
    if name in ("TimeEncoder", "LinkHead"):
        return _build_classes()[name]
    raise AttributeError("module " + repr(__name__) + " has no attribute " + repr(name))


def score_in_chunks(node_encodings, u, v, head, dev, chunk=CHUNK):
    """Apply the link head in chunks, over precomputed encodings.

    `node_encodings` is [n, d] and stays on the GPU; only pair indices travel.
    That is what fits in 8 GB where materializing 17.3 M x d floats would not.
    """
    import torch

    out = np.empty(len(u), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(u), chunk):
            end = min(start + chunk, len(u))
            iu = torch.as_tensor(u[start:end], dtype=torch.long, device=dev)
            iv = torch.as_tensor(v[start:end], dtype=torch.long, device=dev)
            s = head(node_encodings[iu], node_encodings[iv])
            out[start:end] = s.detach().cpu().numpy()
    return out


def sample_negatives(c, n_pos, dev, g):
    """Uniform negatives, respecting the sides in the bipartite case."""
    import torch

    if c.bipartite:
        nu, ni = c.n_users, c.n - c.n_users
        a = torch.randint(0, nu, (n_pos,), device=dev, generator=g)
        b = torch.randint(nu, nu + ni, (n_pos,), device=dev, generator=g)
    else:
        a = torch.randint(0, c.n, (n_pos,), device=dev, generator=g)
        b = torch.randint(0, c.n, (n_pos,), device=dev, generator=g)
    return a, b
