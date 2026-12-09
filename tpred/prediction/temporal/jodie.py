from ..base import DEEP, Predictor, register
from .common import (
    device,
    epochs_for,
    sample_negatives,
    score_in_chunks,
)

EPOCHS = 300
LR = 1e-3
DIM = 64
BATCH = 4096


_CLASSES = {}


def _build_classes():
    """The nn.Module subclasses, built once on first use.

    Deferred for the reason common.py's header gives: nn.Module is their base
    class, so declaring them at module level would make this file -- and with
    it the whole predictor registry -- unimportable without torch.
    """
    if _CLASSES:
        return _CLASSES

    import torch
    import torch.nn as nn

    from .common import LinkHead

    class _Network(nn.Module):
        """Two RNN cells when bipartite, one shared cell otherwise.

        The paper gives users and items their own recurrence because an
        interaction means different things on the two sides. On a unipartite graph
        there are no sides, so a single cell is the only choice that does not
        invent an asymmetry -- see departure 2 in the header.
        """

        def __init__(self, n, dim, bipartite, n_users):
            super().__init__()
            self.n, self.dim = n, dim
            self.bipartite, self.n_users = bipartite, n_users
            self.left = nn.RNNCell(dim + 1, dim)
            self.right = nn.RNNCell(dim + 1, dim) if bipartite else None
            self.node_id = nn.Embedding(n, dim)
            self.drift = nn.Parameter(torch.zeros(dim))

        def _cell(self, side):
            if not self.bipartite or side == "left":
                return self.left
            return self.right

        def update(self, mem, a, b, dt, which):
            """One side's new state, from its partner's state and the gap."""
            msg = torch.cat([mem[b], dt[:, None]], dim=-1)
            return self._cell(which)(msg, mem[a])

        def project(self, z, dt):
            """z_hat = (1 + w * dt) * z. JODIE's contribution, verbatim.

            dt is ALREADY normalized by the horizon when it gets here. Feeding raw
            seconds would make `drift` dataset-dependent across a corpus whose
            spans run from 4.2 days to 5.2 years, which is the reasoning
            TimeEncoder's docstring applies to its own frequencies.
            """
            return (1.0 + self.drift[None, :] * dt[:, None]) * z

    _CLASSES.update(_Network=_Network)
    return _CLASSES


def __getattr__(name):
    """PEP 562: a direct `from this_module import _Network` stays lazy.
    """
    if name in ('_Network',):
        return _build_classes()[name]
    raise AttributeError("module " + repr(__name__) + " has no attribute " + repr(name))


@register
class JODIE(Predictor):
    """EPOCHS = 300, SELECTED ON THE CALIBRATION WINDOW. Train on [0, i_fit),

    select on [i_fit, i_split), so neither the fitting loss nor the test window
    picks the number. On email-Enron:

               3 epochs   loss 1.2702   val AP 0.1440
              20 epochs   loss 0.7967   val AP 0.1968
              60 epochs   loss 0.5146   val AP 0.2489
             150 epochs   loss 0.3056   val AP 0.3306
             300 epochs   loss 0.1867   val AP 0.4695
             600 epochs   loss 0.1460   val AP 0.4640
            1200 epochs   loss 0.1245   val AP 0.4637

    300 AND NOT THE CAP, and this one is a REAL TURN rather than a budget limit:
    the fitting loss keeps falling to 0.1245 while validation AP stops at 300 and
    then drifts down. This is the only one of the four where selecting on the
    calibration window and selecting on the fitting loss disagree, and it is the
    overfitting an earlier comment claimed for TGN -- in the wrong file.
    """
    name = "jodie"
    family = DEEP
    needs_gpu = True

    def __init__(self, dim=DIM, epochs=None, lr=LR, batch=BATCH):
        self.dim, self.epochs, self.lr, self.batch = dim, epochs, lr, batch

    def _pass(self, network, head, ctx, dev, g, opt=None):
        """One pass over the stream. PREDICT-THEN-UPDATE; do not invert it."""
        import torch

        c, i_cut = ctx.corpus, ctx.i_cut
        H = max(float(ctx.H), 1e-9)
        mem = torch.zeros(c.n, self.dim, device=dev)
        src = torch.as_tensor(c.src[:i_cut], dtype=torch.long, device=dev)
        dst = torch.as_tensor(c.dst[:i_cut], dtype=torch.long, device=dev)
        t = torch.as_tensor(c.t[:i_cut], dtype=torch.float32, device=dev)
        last_t = torch.zeros(c.n, device=dev)
        total = 0.0

        for start in range(0, i_cut, self.batch):
            end = min(start + self.batch, i_cut)
            a, b, tt = src[start:end], dst[start:end], t[start:end]
            dt_a = (tt - last_t[a]) / H
            dt_b = (tt - last_t[b]) / H

            za = network.project(mem[a] + network.node_id(a), dt_a)
            zb = network.project(mem[b] + network.node_id(b), dt_b)
            na, nb = sample_negatives(c, len(a), dev, g)
            dt_na = (tt - last_t[na]) / H
            dt_nb = (tt - last_t[nb]) / H
            loss = (
                torch.nn.functional.softplus(-head(za, zb)).mean()
                + torch.nn.functional.softplus(
                    head(
                        network.project(mem[na] + network.node_id(na), dt_na),
                        network.project(mem[nb] + network.node_id(nb), dt_nb),
                    )
                ).mean()
            )

            if opt is not None:
                opt.zero_grad()
                loss.backward()
                opt.step()
            total += float(loss.item())

            base = mem.detach()
            new_a = network.update(base, a, b, dt_a, "left")
            new_b = network.update(base, b, a, dt_b, "right")
            mem = base.index_copy(0, a, new_a).index_copy(0, b, new_b)
            with torch.no_grad():
                last_t = last_t.clone()
                last_t[a] = tt
                last_t[b] = tt

        return (
            mem.detach(),
            last_t,
            total / max(1, (i_cut + self.batch - 1) // self.batch),
        )

    def prepare(self, ctx):
        import torch

        from .common import LinkHead

        cls = _build_classes()
        dev = device()
        c = ctx.corpus
        torch.manual_seed(ctx.seed)
        self.dev = dev
        self.n_epochs = (
            self.epochs if self.epochs is not None
            else epochs_for(ctx, EPOCHS)
        )

        network = cls["_Network"](
            c.n, self.dim, c.bipartite, c.n_users
        ).to(dev)
        head = LinkHead(self.dim).to(dev)
        opt = torch.optim.Adam(
            list(network.parameters()) + list(head.parameters()), lr=self.lr
        )
        g = torch.Generator(device=dev)
        g.manual_seed(ctx.seed)

        for _ in range(self.n_epochs):
            mem, last_t, self.loss = self._pass(network, head, ctx, dev, g, opt)

        network.eval()
        with torch.no_grad():
            H = max(float(ctx.H), 1e-9)
            dt = (
                torch.as_tensor(
                    ctx.state.t_cut, dtype=torch.float32, device=dev
                )
                - last_t
            ) / H
            ids = torch.arange(c.n, device=dev)
            self.Z = network.project(mem + network.node_id(ids), dt)
        self.head = head.eval()
        self.network = network
        self.mem = mem
        self.last_t = last_t
        return self

    def score(self, u, v):
        return score_in_chunks(self.Z, u, v, self.head, self.dev)
