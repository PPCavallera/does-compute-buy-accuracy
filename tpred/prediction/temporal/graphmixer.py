import numpy as np
from ..base import DEEP, Predictor, register
from .common import (
    K_NEIGHBORS,
    TIME_DIM,
    device,
    epochs_for,
    sample_negatives,
    score_in_chunks,
    temporal_neighborhood,
)

EPOCHS = 1200
LR = 1e-3
DIM = 64


_CLASSES = {}


def _build_classes():
    """The two nn.Module subclasses, built once on first use.

    Deferred for the reason common.py's header gives: nn.Module is their base
    class, so declaring them at module level would make this file -- and with
    it the whole predictor registry -- unimportable without torch.
    """
    if _CLASSES:
        return _CLASSES

    import torch
    import torch.nn as nn

    from .common import TimeEncoder

    class _Mixer(nn.Module):
        def __init__(self, K, d, hidden=64):
            super().__init__()
            self.n1 = nn.LayerNorm(d)
            self.tokens = nn.Sequential(
                nn.Linear(K, hidden), nn.GELU(), nn.Linear(hidden, K)
            )
            self.n2 = nn.LayerNorm(d)
            self.channels = nn.Sequential(
                nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, d)
            )

        def forward(self, H):
            H = H + self.tokens(self.n1(H).transpose(1, 2)).transpose(1, 2)
            return H + self.channels(self.n2(H))


    class _Network(nn.Module):
        def __init__(self, n, K, dim, H_span, d_time=TIME_DIM):
            super().__init__()
            self.time_enc = TimeEncoder(d_time, H_span)
            self.node_id = nn.Embedding(n, dim)
            self.input_proj = nn.Linear(d_time + dim, dim)
            self.mixer = _Mixer(K, dim)
            self.output_proj = nn.Linear(dim, dim)

        def forward(self, neighbors, ages, mask):
            H = torch.cat([self.time_enc(ages), self.node_id(neighbors)], dim=-1)
            H = self.input_proj(H) * mask[..., None]
            H = self.mixer(H)
            weights = mask.sum(1, keepdim=True).clamp(min=1.0)
            return self.output_proj((H * mask[..., None]).sum(1) / weights)

    _CLASSES.update(_Mixer=_Mixer, _Network=_Network)
    return _CLASSES


def __getattr__(name):
    """PEP 562: `from .graphmixer import _Mixer` stays lazy.

    The verification harness imports `_Mixer` directly to check that masked
    slots do not influence the present ones, and that must keep working.
    """
    if name in ("_Mixer", "_Network"):
        return _build_classes()[name]
    raise AttributeError("module " + repr(__name__) + " has no attribute " + repr(name))


@register
class GraphMixer(Predictor):
    """EPOCHS = 1200, SELECTED ON THE CALIBRATION WINDOW. Train on [0, i_fit),

    select on [i_fit, i_split). On email-Enron, validation AP beside the fitting
    loss:

               3 epochs   loss 1.3666   val AP 0.2001
              20 epochs   loss 1.2099   val AP 0.2263
              60 epochs   loss 0.9504   val AP 0.2339
             150 epochs   loss 0.6241   val AP 0.3139
             300 epochs   loss 0.4378   val AP 0.3809
             600 epochs   loss 0.3516   val AP 0.4076
            1200 epochs   loss 0.2933   val AP 0.4269

    1200 is the grid's cap. An earlier stop at 300 invoked cost, which was real
    but small: 1.9 s at 300 epochs on this dataset against 2.8 s at 1200. Its own
    reservation -- the gain had not flattened at 300 -- was right. See
    `common.epochs_for` for the measurement past the cap.

    A NOTE ON WHAT "BARELY TRAINED" LOOKS LIKE HERE: 30 steps leave the model at
    a loss of 1.240 against 1.386 = ln(4) for a null model.
    """
    name = "graphmixer"
    family = DEEP
    needs_gpu = True

    def __init__(self, K=K_NEIGHBORS, dim=DIM, epochs=None, lr=LR):
        self.K, self.dim, self.epochs, self.lr = K, dim, epochs, lr

    def prepare(self, ctx):
        import torch

        cls = _build_classes()
        dev = device()
        c = ctx.corpus
        torch.manual_seed(ctx.seed)
        self.dev = dev
        self.n_epochs = (
            self.epochs if self.epochs is not None
            else epochs_for(ctx, EPOCHS)
        )

        neighbors, ages, mask = temporal_neighborhood(ctx, self.K)
        V = torch.as_tensor(neighbors, device=dev)
        A = torch.as_tensor(ages, device=dev)
        M = torch.as_tensor(mask, device=dev)

        from .common import LinkHead

        network = cls["_Network"](c.n, self.K, self.dim, ctx.H).to(dev)
        head = LinkHead(self.dim).to(dev)
        opt = torch.optim.Adam(
            list(network.parameters()) + list(head.parameters()), lr=self.lr
        )

        pairs = np.unique(
            np.stack([c.src[: ctx.i_cut], c.dst[: ctx.i_cut]], 1), axis=0
        )
        P = torch.as_tensor(pairs, dtype=torch.long, device=dev)
        g = torch.Generator(device=dev)
        g.manual_seed(ctx.seed)

        for _ in range(self.n_epochs):
            network.train()
            opt.zero_grad()
            Z = network(V, A, M)
            na, nb = sample_negatives(c, P.shape[0], dev, g)
            loss = (
                torch.nn.functional.softplus(
                    -head(Z[P[:, 0]], Z[P[:, 1]])
                ).mean()
                + torch.nn.functional.softplus(head(Z[na], Z[nb])).mean()
            )
            loss.backward()
            opt.step()
        self.loss = float(loss.item())

        network.eval()
        with torch.no_grad():
            self.Z = network(V, A, M)
        self.head = head.eval()
        self.network = network
        self.neighborhood = (V, A, M)
        return self

    def score(self, u, v):
        return score_in_chunks(self.Z, u, v, self.head, self.dev)
