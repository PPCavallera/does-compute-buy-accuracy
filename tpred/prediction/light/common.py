import numpy as np

from ..base import LIGHT, Predictor
from ..recency.calibration import king_zeng_correction
from ..heuristics.adamic_adar import matrix as adamic_adar_matrix
from ..heuristics.common import path_length, weighted_paths
from ..heuristics.resource_allocation import matrix as resource_allocation_matrix
from ..state import state_at
from .logistic import Standardizer, fit_logistic

NEG_PER_POS = 10
MAX_ROWS = 2_000_000

CHUNK = 1_000_000


def _window_pairs(corpus, start, end):
    """The distinct (u, v) pairs of the events in [start, end).

    O(number of events), NOT O(n_pairs). Enumerating the pairs at the inner cut
    would cost the 17.3 M of bitcoinotc for a window that holds a few thousand
    distinct couples.
    """
    if end <= start:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty
    a = corpus.src[start:end].astype(np.int64)
    b = corpus.dst[start:end].astype(np.int64)
    if not corpus.bipartite:
        a, b = np.minimum(a, b), np.maximum(a, b)
    pairs = np.unique(np.stack([a, b], axis=1), axis=0)
    return pairs[:, 0], pairs[:, 1]


_EXACT_POOL_SHARE = 0.2
_EXACT_POOL_CAP = 2_000_000


def _enumerate_negatives(corpus, positive_lookup):
    """Every enumerable pair that is not a window positive, as absolute (u, v)."""
    a, b = np.nonzero(~positive_lookup)
    if corpus.bipartite:
        return a.astype(np.int64), b.astype(np.int64) + corpus.n_users
    keep = a < b
    return a[keep].astype(np.int64), b[keep].astype(np.int64)


def _draw_negatives(corpus, positive_lookup, count, rng):
    """`count` negatives over the ENUMERABLE pairs, drawn WITHOUT REPLACEMENT.

    Endpoints are drawn directly, respecting the sides when bipartite, and a
    draw that lands on a window positive is rejected through a dense boolean
    lookup: 34 MB on bitcoinotc, against the 17.3 M-entry array an index-space
    rejection would need. No inverse of `_pair_index` is needed -- and none
    exists for the full enumeration.

    WITHOUT REPLACEMENT IS THE WHOLE POINT, and drawing with it was wrong by a
    third. The budget is capped by the pool (see `prepare`), and on five of the
    eight datasets it asks for a LARGE SHARE of that pool: 100% on
    email-Enron, 68% on mooc, 61% on lastfm, 44% on contact-high-school, 22%
    on email-Eu-core. Drawing k times with replacement from a pool of N yields
    only N(1 - (1-1/N)^k) distinct pairs, so at k = N that is 1 - 1/e: measured
    5 740 distinct out of the 9 055 asked on email-Enron, 3 315 negatives never
    entering the fit while the others are silently duplicated and reweighted.
    That is a change to the fitted beta, so it moves AP and AUC -- it is not
    the cosmetic half. (The cosmetic half is that `negative_rate` then read
    1.0, which made the King-Zeng correction a no-op; that one costs nothing,
    because the correction shifts the intercept and reorders nothing.)

    So: above `_EXACT_POOL_SHARE` of a pool we can materialise, enumerate and
    choose; below it, reject and deduplicate, where the collision rate is
    0.3% and enumeration would cost 277 MB on bitcoinotc for nothing. When the
    budget reaches the pool the fit becomes EXHAUSTIVE on the negatives too,
    hence seed-independent -- which is the protocol's own argument applied one
    level down, and it takes email-Enron's seed deviation on average precision
    from 0.0095 over twenty draws to exactly 0.
    """
    n_pos = int(positive_lookup.sum())
    total = max(corpus.n_pairs - n_pos, 1)

    if count >= _EXACT_POOL_SHARE * total and total <= _EXACT_POOL_CAP:
        pool_u, pool_v = _enumerate_negatives(corpus, positive_lookup)
        if count >= len(pool_u):
            return pool_u, pool_v
        idx = rng.choice(len(pool_u), size=count, replace=False)
        idx.sort()
        return pool_u[idx], pool_v[idx]

    n = corpus.n
    keys = np.zeros(0, dtype=np.int64)
    attempts = 0
    while len(keys) < count and attempts < 20:
        attempts += 1
        size = int((count - len(keys)) * 1.3) + 16
        if corpus.bipartite:
            a = rng.integers(0, corpus.n_users, size)
            b = rng.integers(corpus.n_users, corpus.n, size)
        else:
            a = rng.integers(0, corpus.n, size)
            b = rng.integers(0, corpus.n, size)
            keep = a != b
            a, b = a[keep], b[keep]
            a, b = np.minimum(a, b), np.maximum(a, b)
        fresh = ~positive_lookup[a, b - (corpus.n_users if corpus.bipartite else 0)]
        keys = np.unique(np.concatenate([keys, a[fresh] * n + b[fresh]]))
    if len(keys) > count:
        keys = rng.choice(keys, size=count, replace=False)
    return keys // n, keys % n


class PairFeatures:
    """The structural feature map, built once per (dataset, cut).

    The dense similarity matrices are the real cost of this tier, not the fit:
    the path count plus its Adamic-Adar and Resource-Allocation weightings are
    three dense n^2 float32, 415 MB on bitcoinotc and 100 MB on tgbl-wiki's
    8227 x 1000 block.

    PPR IS EXCLUDED FROM THE FEATURE SET although it is a free predictor,
    and the reason is a number: `ppr` reassembles a dense n x n square and asks
    for ~1.36 GB on tgbl-wiki. Adding it here would make the entire tier that
    much heavier on the dataset where it is already heaviest, for one column
    out of twelve. Recorded as a known gap against §A0.7.
    """

    COLUMNS = (
        "log1p_paths",
        "log1p_paths_aa",
        "log1p_paths_ra",
        "log1p_deg_prod",
        "log1p_deg_u",
        "log1p_deg_v",
        "log1p_count",
        "decay_pair",
        "seen_pair",
        "decay_u",
        "decay_v",
        "both_active",
    )

    def __init__(self, state, tau):
        self.state = state
        self.tau = max(float(tau), 1e-9)
        self.paths = weighted_paths(state)
        self.paths_aa = adamic_adar_matrix(state)
        self.paths_ra = resource_allocation_matrix(state)
        self.path_length = path_length(state)

        t_last = state.t_last
        if state.bipartite:
            t_last_node = np.concatenate(
                [t_last.max(axis=1), t_last.max(axis=0)]
            )
        else:
            t_last_node = t_last.max(axis=1)
        age_node = np.where(
            np.isfinite(t_last_node), state.t_cut - t_last_node, np.inf
        )
        self.decay_node = np.exp(-age_node / self.tau).astype(np.float32)
        self.deg = state.deg.astype(np.float32)

    def build(self, u, v):
        """[len(u), F] float32. Called in chunks; never on all pairs at once."""
        st = self.state
        count = st.count(u, v)
        decay_pair = np.exp(-st.age(u, v) / self.tau)
        deg_u, deg_v = self.deg[u], self.deg[v]
        cols = [
            np.log1p(st.read(self.paths, u, v)),
            np.log1p(st.read(self.paths_aa, u, v)),
            np.log1p(st.read(self.paths_ra, u, v)),
            np.log1p(deg_u * deg_v),
            np.log1p(deg_u),
            np.log1p(deg_v),
            np.log1p(count),
            decay_pair,
            (count > 0).astype(np.float32),
            self.decay_node[u],
            self.decay_node[v],
            ((deg_u > 0) & (deg_v > 0)).astype(np.float32),
        ]
        return np.stack(cols, axis=1).astype(np.float32)


EMBEDDING_COLUMNS = ("dot", "cos", "norm_u", "norm_v", "both_valid", "n_valid")


def embedding_features(Z, valid, u, v):
    """Six basis-invariant summaries of a pair's two vectors.

    THE HADAMARD PRODUCT z_u * z_v IS REJECTED, AND NOT FOR COST. Two
    independent fits of the same embedder -- one at the inner cut, one at the
    outer -- differ by an arbitrary rotation, permutation and per-column sign
    of the latent axes. A coefficient learned on column k of the first is
    meaningless applied to column k of the second: a per-coordinate feature set
    is not merely noisy here, it is UNDEFINED. For `deepwalk` the point is
    sharper still, since eigh's eigenvector signs are arbitrary across LAPACK
    builds, so such a feature set would not even be reproducible within one
    cut.

    Each column below is invariant under any orthogonal change of basis and
    under per-column sign flips -- a flip negates both factors of every
    product. That invariance is what makes the two-cut design sound AND what
    makes the witness reproducible.

    A RESERVATION TO RECORD: invariance does not give SCALE comparability. The
    two fits can differ in the overall magnitude of their dot products, and the
    Standardizer's statistics are fitted at the inner cut only. The mitigation,
    a per-cut rank transform of the columns, is deliberately not pre-emptively
    added; it would hide the effect rather than measure it.
    """
    zu, zv = Z[u], Z[v]
    dot = np.einsum("ij,ij->i", zu, zv)
    nu = np.linalg.norm(zu, axis=1)
    nv = np.linalg.norm(zv, axis=1)
    cos = dot / np.maximum(nu * nv, 1e-12)
    vu, vv_ = valid[u].astype(np.float32), valid[v].astype(np.float32)
    return np.stack([dot, cos, nu, nv, vu * vv_, vu + vv_], axis=1).astype(
        np.float32
    )


CLUSTER_COLUMNS = (
    "same_block",
    "log_theta",
    "log_lam",
    "pi_u_bv",
    "pi_v_bu",
    "pi_dot",
    "newcomer_count",
    "affinity_u",
    "affinity_v",
)

PI_BUDGET = 4_000_000


def cluster_features(blocks, u, v):
    """Seven columns read off a Blocks. Three symmetric, four per node.

    THE SPLIT IS THE POINT, AND IT IS WHAT MAKES THE RESULT ATTRIBUTABLE.
    `same_block`, `log_theta` and `log_lam` are functions of the two block
    labels alone, so they are constant over a whole block pair and flat in the
    inductive stratum except through theta's newcomer row -- the defect that
    pins preferential attachment at exactly 0.5000 there. `pi_u_bv`,
    `pi_v_bu`, `pi_dot` and `newcomer_count` are per node and are not. That
    distinction is asserted in step 4 rather than assumed, because the family's
    whole claim rests on it.

    same_block IS ZERO WHEN EITHER ENDPOINT IS A NEWCOMER, which is the trap
    the newcomer block names up front. clustering/blocks.py already moved the -1 nodes
    into an explicit newcomer block so that `labels[u] == labels[v]` cannot
    read as "same community" for two nodes with no history; honouring that here
    means excluding block k from the equality, or two unseen nodes would come
    out maximally co-located.
    """
    k = blocks.k
    bu, bv = blocks.block[u], blocks.block[v]
    fresh_u, fresh_v = bu == k, bv == k

    same = ((bu == bv) & ~fresh_u & ~fresh_v).astype(np.float32)
    log_theta = np.log1p(blocks.theta[bu, bv]).astype(np.float32)
    log_lam = np.log1p(blocks.lam[bu, bv]).astype(np.float32)
    pi = blocks.pi
    pi_u_bv = pi[u, bv]
    pi_v_bu = pi[v, bu]

    step = max(1, PI_BUDGET // max(pi.shape[1], 1))
    pi_dot = np.empty(len(u), dtype=np.float32)
    for start in range(0, len(u), step):
        sl = slice(start, start + step)
        pi_dot[sl] = np.einsum("ij,ij->i", pi[u[sl]], pi[v[sl]])

    newcomers = (fresh_u.astype(np.float32) + fresh_v.astype(np.float32))

    aff = blocks.affinity
    return np.stack(
        [
            same,
            log_theta,
            log_lam,
            pi_u_bv,
            pi_v_bu,
            pi_dot,
            newcomers,
            aff[u],
            aff[v],
        ],
        axis=1,
    ).astype(np.float32)


class LightModel(Predictor):
    """Shared skeleton: fit at the inner cut, score at the outer one.

    Subclasses set `name`, optionally `needs_embedding` and `needs_gpu`, and
    nothing else. The one-model-one-file rule of CLAUDE.md is respected by
    keeping this base here, exactly as the three GNNs share gnn/common.py and
    GraphMixer and TGN share temporal/common.py.
    """

    family = LIGHT

    uses_pair_features = True

    def _embedding(self, ctx, inner):
        """(Z, valid) at the requested cut, or None when no embedder is declared."""
        if self.needs_embedding is None:
            return None
        if inner:
            Z = ctx.extra.get("Z_fit")
            valid = ctx.extra.get("Z_valid_fit")
        else:
            Z = ctx.Z
            valid = ctx.extra.get("Z_valid")
        if Z is None or valid is None:
            raise ValueError(
                f"{self.name} declares needs_embedding="
                f"{self.needs_embedding!r} but the context carries no "
                f"{'inner-cut ' if inner else ''}coordinates"
            )
        return np.asarray(Z), np.asarray(valid)

    def _blocks(self, ctx, inner):
        """The Blocks of the requested cut, or None when none is declared.

        The inner cut's partition comes from ctx.extra, exactly as the inner
        cut's coordinates do, and for the same reason: coefficients fitted
        against an outer-cut partition would have been trained on a view of
        [i_fit, i_cut). ClusteringCache fills both.
        """
        if self.needs_clustering is None:
            return None
        blocks = ctx.extra.get("blocks_fit") if inner else ctx.blocks
        if blocks is None:
            raise ValueError(
                f"{self.name} declares needs_clustering="
                f"{self.needs_clustering!r} but the context carries no "
                f"{'inner-cut ' if inner else ''}partition"
            )
        return blocks

    def _features(self, pf, emb, blk, u, v):
        cols = [] if pf is None else [pf.build(u, v)]
        if emb is not None:
            cols.append(embedding_features(emb[0], emb[1], u, v))
        if blk is not None:
            cols.append(cluster_features(blk, u, v))
        if not cols:
            raise ValueError(f"{self.name}: empty design matrix")
        return cols[0] if len(cols) == 1 else np.concatenate(cols, axis=1)

    def prepare(self, ctx):
        if ctx.i_fit is None:
            raise ValueError(
                f"{self.name} needs an inner cut: Context.i_fit is None. "
                "Falling back on i_cut would fit on the evaluation window."
            )
        if not 0 < ctx.i_fit < ctx.i_cut:
            raise ValueError(
                f"{self.name}: i_fit={ctx.i_fit} must lie strictly inside "
                f"(0, i_cut={ctx.i_cut})"
            )

        corpus = ctx.corpus
        rng = np.random.default_rng(ctx.seed)

        inner_state = state_at(corpus, ctx.i_fit)
        pos_u, pos_v = _window_pairs(corpus, ctx.i_fit, ctx.i_cut)
        n_pos = len(pos_u)
        if n_pos == 0:
            raise ValueError(
                f"{self.name}: no distinct pair in [i_fit, i_cut), nothing to fit on"
            )

        shape = (
            (corpus.n_users, corpus.n - corpus.n_users)
            if corpus.bipartite
            else (corpus.n, corpus.n)
        )
        lookup = np.zeros(shape, dtype=bool)
        lookup[pos_u, pos_v - (corpus.n_users if corpus.bipartite else 0)] = True

        total_negatives = max(corpus.n_pairs - n_pos, 1)
        budget = min(
            n_pos * NEG_PER_POS, total_negatives, max(MAX_ROWS - n_pos, n_pos)
        )
        neg_u, neg_v = _draw_negatives(corpus, lookup, budget, rng)
        del lookup

        fit_u = np.concatenate([pos_u, neg_u]).astype(np.int32)
        fit_v = np.concatenate([pos_v, neg_v]).astype(np.int32)
        target = np.concatenate([np.ones(n_pos), np.zeros(len(neg_u))])

        inner_pf = PairFeatures(inner_state, ctx.tau) if self.uses_pair_features else None
        X = self._features(
            inner_pf,
            self._embedding(ctx, inner=True),
            self._blocks(ctx, inner=True),
            fit_u,
            fit_v,
        )
        self.scaler = Standardizer().fit(X)
        self.beta, intercept, self.iters, self.converged = fit_logistic(
            self.scaler.apply(X), target
        )

        self.negative_rate = min(1.0, len(neg_u) / total_negatives)
        self.intercept = intercept
        self.intercept_corrected = king_zeng_correction(
            intercept, self.negative_rate
        )
        self.n_fit_positives = n_pos
        self.n_fit_negatives = len(neg_u)
        self.path_length = None if inner_pf is None else inner_pf.path_length

        del X, inner_pf, inner_state, fit_u, fit_v, target

        self.pf = PairFeatures(ctx.state, ctx.tau) if self.uses_pair_features else None
        self.emb = self._embedding(ctx, inner=False)
        self.blk = self._blocks(ctx, inner=False)
        return self

    def score(self, u, v):
        """The LINEAR PREDICTOR, not the probability.

        sigmoid is monotone so the ranking is identical, but it saturates to
        1.0 in float32 and manufactures enormous tie groups. step 4 measured
        exactly that failure mode for the isotonic calibrator -- distinct
        values collapsing, and the AP moving with them. Returning eta keeps the
        resolution the model actually has.
        """
        out = np.empty(len(u), dtype=np.float32)
        for start in range(0, len(u), CHUNK):
            sl = slice(start, start + CHUNK)
            X = self._features(self.pf, self.emb, self.blk, u[sl], v[sl])
            out[sl] = (
                self.scaler.apply(X) @ self.beta + self.intercept
            ).astype(np.float32)
            del X
        return out

    def detail(self):
        """One line for the panel's `detail` column. No timings: see panel."""
        paths = (
            "no structural column"
            if self.path_length is None
            else f"paths of length {self.path_length}"
        )
        return (
            f"fit at i_fit on {self.n_fit_positives} positives and "
            f"{self.n_fit_negatives} negatives (rate {self.negative_rate:.2e}), "
            f"IRLS {self.iters} iters converged={self.converged}, "
            f"{paths}, "
            f"intercept {self.intercept:+.4f} -> {self.intercept_corrected:+.4f} "
            f"King-Zeng (reorders nothing)"
        )
