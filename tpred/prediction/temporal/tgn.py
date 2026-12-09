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

    class _Network(nn.Module):
        def __init__(self, n, K, dim, H_span, d_time=TIME_DIM):
            super().__init__()
            self.n, self.dim = n, dim
            self.time_enc = TimeEncoder(d_time, H_span)
            self.memory_updater = nn.GRUCell(2 * dim + d_time, dim)
            self.node_id = nn.Embedding(n, dim)
            self.embed_proj = nn.Linear(2 * dim + d_time, dim)

        def message(self, mem, a, b, dt):
            return torch.cat([mem[a], mem[b], self.time_enc(dt)], dim=-1)

        def embed(self, mem, neighbors, ages, mask):
            """Node memory fused with its temporal neighbourhood."""
            nbr = mem[neighbors] + self.node_id(neighbors)
            H = torch.cat(
                [
                    mem[:, None, :].expand_as(nbr),
                    nbr,
                    self.time_enc(ages),
                ],
                dim=-1,
            )
            H = torch.relu(self.embed_proj(H)) * mask[..., None]
            weights = mask.sum(1, keepdim=True).clamp(min=1.0)
            return H.sum(1) / weights

    _CLASSES.update(_Network=_Network)
    return _CLASSES


def __getattr__(name):
    """PEP 562: a direct `from this_module import _Network` stays lazy.

    step 5 reaches for nothing here, but keeping the hook uniform across the
    four deep files is what makes the pattern checkable at a glance.
    """
    if name in ('_Network',):
        return _build_classes()[name]
    raise AttributeError("module " + repr(__name__) + " has no attribute " + repr(name))


@register
class TGN(Predictor):
    """EPOCHS = 1200, SELECTED ON THE CALIBRATION WINDOW. Train on [0, i_fit),

    select on [i_fit, i_split), so neither the fitting loss nor the test window
    picks the number. On email-Enron, validation AP beside the fitting loss:

               3 epochs   loss 1.3509   val AP 0.1524
              20 epochs   loss 1.0833   val AP 0.1730
              60 epochs   loss 0.7990   val AP 0.2034
             150 epochs   loss 0.5680   val AP 0.3172
             300 epochs   loss 0.4174   val AP 0.3988
             600 epochs   loss 0.3498   val AP 0.4441
            1200 epochs   loss 0.2698   val AP 0.4937

    1200 is the grid's cap and the rise below it is steep: at 150 this model sits
    at 64% of the validation AP it reaches at 1200. See `common.epochs_for` for
    why the cap is a plateau and not a lower bound.

    AN EARLIER READING PICKED 150 OFF THE FITTING LOSS, and recording it is the
    point: the criterion was the weak link, not the measurement. The loss stops
    falling around there -- 0.5085 against 0.5246 at 200 -- but that is a local
    wobble, and with a calibration window to select on, nothing stops at 150.

    AND THIS MODEL DID NOT OVERFIT, IT WAS NOT TRAINED. Before the gradient fix,
    a falling AP against a falling loss read as "TGN overfits almost immediately
    on 143 nodes", and the model was capped at 3 epochs on that basis. The
    measurements were reproducible; the diagnosis was not. Four of the GRU's
    tensors and both of `embed_proj`'s received NO GRADIENT AT ALL, and the head
    was trained on mem+node_id while score() applied it to embed(...). What fell
    with training was a path nothing optimised. Post-fix the direction reverses:

               3 epochs   loss 1.3188   AP 0.0722   AUC 0.5282
              20 epochs   loss 1.0496   AP 0.0864   AUC 0.5828
              60 epochs   loss 0.7449   AP 0.1294   AUC 0.6755
             150 epochs   loss 0.5085   AP 0.3024   AUC 0.8040
             200 epochs   loss 0.5246   AP 0.3266   AUC 0.8092
    """
    name = "tgn"
    family = DEEP
    needs_gpu = True

    def __init__(self, K=K_NEIGHBORS, dim=DIM, epochs=None, lr=LR, batch=BATCH):
        self.K, self.dim, self.epochs, self.lr, self.batch = (
            K, dim, epochs, lr, batch
        )

    def _pass(self, network, head, ctx, dev, g, V, A, M, opt=None):
        """One pass over the stream. THE PREDICT-THEN-UPDATE ORDER IS THE
        LEAK-AVOIDANCE CONTRACT: do not invert it."""
        import torch

        c, i_cut = ctx.corpus, ctx.i_cut
        mem = torch.zeros(c.n, self.dim, device=dev)
        src = torch.as_tensor(c.src[:i_cut], dtype=torch.long, device=dev)
        dst = torch.as_tensor(c.dst[:i_cut], dtype=torch.long, device=dev)
        t = torch.as_tensor(c.t[:i_cut], dtype=torch.float32, device=dev)
        last_t = torch.zeros(c.n, device=dev)
        total = 0.0

        for start in range(0, i_cut, self.batch):
            end = min(start + self.batch, i_cut)
            a, b, tt = src[start:end], dst[start:end], t[start:end]

            Z = network.embed(mem, V, A, M)
            na, nb = sample_negatives(c, len(a), dev, g)
            loss = (
                torch.nn.functional.softplus(-head(Z[a], Z[b])).mean()
                + torch.nn.functional.softplus(head(Z[na], Z[nb])).mean()
            )

            if opt is not None:
                opt.zero_grad()
                loss.backward()
                opt.step()
            total += float(loss.item())

            base = mem.detach()
            dt_a = tt - last_t[a]
            dt_b = tt - last_t[b]
            m_a = network.message(base, a, b, dt_a)
            m_b = network.message(base, b, a, dt_b)
            mem = base.index_copy(
                0, a, network.memory_updater(m_a, base[a])
            ).index_copy(0, b, network.memory_updater(m_b, base[b]))
            with torch.no_grad():
                last_t = last_t.clone()
                last_t[a] = tt
                last_t[b] = tt

        return (
            mem.detach(),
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

        neighbors, ages, mask = temporal_neighborhood(ctx, self.K)
        V = torch.as_tensor(neighbors, device=dev)
        A = torch.as_tensor(ages, device=dev)
        M = torch.as_tensor(mask, device=dev)

        network = cls["_Network"](c.n, self.K, self.dim, ctx.H).to(dev)
        head = LinkHead(self.dim).to(dev)
        opt = torch.optim.Adam(
            list(network.parameters()) + list(head.parameters()), lr=self.lr
        )
        g = torch.Generator(device=dev)
        g.manual_seed(ctx.seed)

        for _ in range(self.n_epochs):
            mem, self.loss = self._pass(network, head, ctx, dev, g, V, A, M, opt)

        network.eval()
        with torch.no_grad():
            self.Z = network.embed(mem, V, A, M)
        self.head = head.eval()
        self.network = network
        self.mem = mem
        return self

    def score(self, u, v):
        return score_in_chunks(self.Z, u, v, self.head, self.dev)
