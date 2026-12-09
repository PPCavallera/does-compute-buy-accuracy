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
HEADS = 2
LAYERS = 1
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

    from .common import TimeEncoder

    class _Attention(nn.Module):
        """One temporal attention layer, multi-head, with a masked softmax."""

        def __init__(self, dim, d_time, heads):
            super().__init__()
            self.heads, self.dim = heads, dim
            self.d_head = dim // heads
            self.q = nn.Linear(dim + d_time, dim)
            self.k = nn.Linear(dim + d_time, dim)
            self.v = nn.Linear(dim + d_time, dim)
            self.merge = nn.Sequential(
                nn.Linear(2 * dim, dim), nn.ReLU(), nn.Linear(dim, dim)
            )

        def forward(self, z_self, z_nbr, phi_self, phi_nbr, mask):
            """z_self [N, d], z_nbr [N, K, d], mask [N, K] with 1.0 where present."""
            n, k, _ = z_nbr.shape
            q = self.q(torch.cat([z_self, phi_self], dim=-1))
            kk = self.k(torch.cat([z_nbr, phi_nbr], dim=-1))
            vv = self.v(torch.cat([z_nbr, phi_nbr], dim=-1))

            q = q.view(n, self.heads, 1, self.d_head)
            kk = kk.view(n, k, self.heads, self.d_head).transpose(1, 2)
            vv = vv.view(n, k, self.heads, self.d_head).transpose(1, 2)

            logits = (q * kk).sum(-1) / (self.d_head**0.5)
            present = mask[:, None, :] > 0
            logits = logits.masked_fill(~present, float("-inf"))
            attn = torch.softmax(logits, dim=-1)
            attn = torch.nan_to_num(attn, nan=0.0)

            out = (attn[..., None] * vv).sum(2).reshape(n, self.dim)
            return self.merge(torch.cat([z_self, out], dim=-1))


    class _Network(nn.Module):
        def __init__(self, n, dim, H_span, heads=HEADS, layers=LAYERS,
                     d_time=TIME_DIM):
            super().__init__()
            self.dim = dim
            self.time_enc = TimeEncoder(d_time, H_span)
            self.node_id = nn.Embedding(n, dim)
            self.layers = nn.ModuleList(
                _Attention(dim, d_time, heads) for _ in range(layers)
            )

        def encode(self, neighbors, ages, mask, hop2=None, ages2=None, mask2=None):
            """Node encodings, two hops when the second is supplied.

            The hops are consumed from the outside in: the deepest layer builds the
            first-hop neighbours' own representations from the second hop, then the
            shallow layer attends over those.
            """
            zero = torch.zeros_like(ages[:, :1])
            phi_self = self.time_enc(zero.squeeze(-1) if zero.dim() > 2 else zero[:, 0])
            h = self.node_id.weight

            if hop2 is not None and len(self.layers) > 1:
                n, k = neighbors.shape
                z_nbr_self = h[neighbors]
                z_hop2 = h[hop2]
                phi_nbr_self = self.time_enc(torch.zeros_like(ages))
                phi_hop2 = self.time_enc(ages2)
                deep = self.layers[-1](
                    z_nbr_self.reshape(n * k, -1),
                    z_hop2.reshape(n * k, k, -1),
                    phi_nbr_self.reshape(n * k, -1),
                    phi_hop2.reshape(n * k, k, -1),
                    mask2.reshape(n * k, k),
                ).reshape(n, k, -1)
            else:
                deep = h[neighbors]

            return self.layers[0](h, deep, phi_self, self.time_enc(ages), mask)

    _CLASSES.update(_Attention=_Attention, _Network=_Network)
    return _CLASSES


def __getattr__(name):
    """PEP 562: a direct `from this_module import _Attention` stays lazy.

    The verification harness imports `_Attention` directly to check that an
    all-masked row stays finite, and that must keep working.
    """
    if name in ('_Attention', '_Network'):
        return _build_classes()[name]
    raise AttributeError("module " + repr(__name__) + " has no attribute " + repr(name))


@register
class TGAT(Predictor):
    """EPOCHS = 1200, SELECTED ON THE CALIBRATION WINDOW. Train on [0, i_fit),

    select on [i_fit, i_split), so neither the fitting loss nor the test window
    picks the number. On email-Enron, validation AP against the fitting loss:

               3 epochs   loss 1.3130   val AP 0.1455
              20 epochs   loss 0.6601   val AP 0.2168
              60 epochs   loss 0.5258   val AP 0.2464
             150 epochs   loss 0.3609   val AP 0.3300
             300 epochs   loss 0.2983   val AP 0.3736
             600 epochs   loss 0.2201   val AP 0.5118
            1200 epochs   loss 0.1801   val AP 0.5264

    1200 is the grid's cap, and it is a PLATEAU rather than a lower bound --
    "the curve has not turned, so this is a lower bound on what the architecture
    reaches" would be the wrong reading. See `common.epochs_for`, which carries
    the measurement past the cap.
    """
    name = "tgat"
    family = DEEP
    needs_gpu = True

    def __init__(self, K=K_NEIGHBORS, dim=DIM, epochs=None, lr=LR,
                 batch=BATCH, layers=LAYERS):
        self.K, self.dim, self.epochs = K, dim, epochs
        self.lr, self.batch, self.layers = lr, batch, layers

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

        neighbors, ages, mask = temporal_neighborhood(ctx, self.K)
        V = torch.as_tensor(neighbors, device=dev)
        A = torch.as_tensor(ages, device=dev)
        M = torch.as_tensor(mask, device=dev)
        if self.layers > 1:
            V2, A2, M2 = V[V], A[V], M[V]
        else:
            V2 = A2 = M2 = None

        network = cls["_Network"](
            c.n, self.dim, ctx.H, layers=self.layers
        ).to(dev)
        head = LinkHead(self.dim).to(dev)
        opt = torch.optim.Adam(
            list(network.parameters()) + list(head.parameters()), lr=self.lr
        )
        g = torch.Generator(device=dev)
        g.manual_seed(ctx.seed)

        src = torch.as_tensor(c.src[: ctx.i_cut], dtype=torch.long, device=dev)
        dst = torch.as_tensor(c.dst[: ctx.i_cut], dtype=torch.long, device=dev)

        self.loss = float("nan")
        for _ in range(self.n_epochs):
            total, steps = 0.0, 0
            for start in range(0, ctx.i_cut, self.batch):
                end = min(start + self.batch, ctx.i_cut)
                a, b = src[start:end], dst[start:end]
                Z = network.encode(V, A, M, V2, A2, M2)
                na, nb = sample_negatives(c, len(a), dev, g)
                loss = (
                    torch.nn.functional.softplus(-head(Z[a], Z[b])).mean()
                    + torch.nn.functional.softplus(head(Z[na], Z[nb])).mean()
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss.item())
                steps += 1
            self.loss = total / max(1, steps)

        network.eval()
        with torch.no_grad():
            self.Z = network.encode(V, A, M, V2, A2, M2)
        self.head = head.eval()
        self.network = network
        return self

    def score(self, u, v):
        return score_in_chunks(self.Z, u, v, self.head, self.dev)
