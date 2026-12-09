import time
import tracemalloc
from dataclasses import dataclass
from functools import partial

import numpy as np

from ..evaluation import (
    INDUCTIVE,
    NEW_LINK,
    TRANSDUCTIVE,
    auc,
    average_precision,
    chance,
    enumerate_pairs,
    hits_at_k,
    hits_chance,
    mask,
    mrr,
    mrr_chance,
    source_ranks,
    targets_and_regimes,
)
from ..loading import ORDER, load, splits
from ..prediction import Context, as_f32, by_family, state_at
from ..prediction.base import FAMILY_ORDER

STRATA = [
    ("all", None),
    ("transductive_pair", TRANSDUCTIVE),
    ("new_link", NEW_LINK),
    ("inductive", INDUCTIVE),
]

OK = "ok"
SKIPPED_BIPARTITE = "bipartite_only"
SKIPPED_UNIPARTITE = "unipartite_only"
SKIPPED_GPU = "skipped_gpu"
GPU_MISSING = "gpu_missing"
CPU_FALLBACK = "cpu_fallback"
MEMORY = "memory"
ERROR = "error"
EMBEDDING_FAILED = "embedding_failed"
EMBEDDING_MISSING = "embedding_missing"
CLUSTERING_FAILED = "clustering_failed"
CLUSTERING_MISSING = "clustering_missing"


@dataclass
class Row:
    """One (dataset x model x stratum) cell of the report."""

    dataset: str
    model: str
    family: str
    stratum: str
    status: str
    ap: float
    area: float
    chance: float
    mrr: float
    hits: float
    mrr_chance: float
    hits_chance: float
    n_pairs: int
    n_positives: int
    mrr_filtered: float = float("nan")
    hits_filtered: float = float("nan")
    mrr_chance_filtered: float = float("nan")
    hits_chance_filtered: float = float("nan")
    t_prepare: float = float("nan")
    t_score: float = float("nan")
    peak_mb: float = float("nan")
    detail: str = ""

    @property
    def lift(self):
        """AP relative to chance. An AP of 0.29 is excellent in new_link
        (chance 0.022) and worthless in the transductive stratum (chance
        0.293): the raw column is unreadable without this one."""
        if not np.isfinite(self.ap) or not np.isfinite(self.chance):
            return float("nan")
        return self.ap / self.chance if self.chance > 0 else float("nan")


@dataclass
class Header:
    """What one needs to know about a dataset in order to read its block.

    `splits` points at the spread of H from one dataset to the next — 1.04 days
    on contact-high-school against 821 days on bitcoinotc — as the main thing to
    be wary of when reading the panel. The panel is therefore obliged to print
    the data behind its own reservation.
    """

    dataset: str
    n: int
    n_users: int
    m: int
    n_pairs: int
    bipartite: bool
    splits: str
    strata: list


def torch_state():
    """(torch present, cuda available). Never an exception."""
    try:
        import torch
    except ImportError:
        return False, False
    try:
        return True, bool(torch.cuda.is_available())
    except Exception:
        return True, False


def _synchronize(needs_gpu, cuda):
    """Barrier before a GPU stopwatch boundary.

    WITHOUT IT WE TIME THE KERNEL LAUNCH AND NOT THE COMPUTATION. CUDA launches
    are asynchronous: a `time.perf_counter()` taken right after returns a few
    microseconds whatever the real load. That is the classic GPU benchmarking
    trap, and it produces figures more flattering than true.
    """
    if not (needs_gpu and cuda):
        return
    import torch

    torch.cuda.synchronize()


def chosen_classes(families=None, models=None):
    """The registry's classes, filtered, sorted by increasing cost.

    `by_family` is called WITHOUT a corpus: filtering by applicability is done
    by the panel itself, so that it can emit a marked row for the cells that
    did not run rather than omitting them.
    """
    out = by_family()
    if models:
        wanted = set(models)
        unknown = wanted - {c.name for c in out}
        if unknown:
            raise ValueError(f"unknown model: {', '.join(sorted(unknown))}")
        out = [c for c in out if c.name in wanted]
    elif families:
        wanted = set(families)
        unknown = wanted - set(FAMILY_ORDER)
        if unknown:
            raise ValueError(f"unknown family: {', '.join(sorted(unknown))}")
        out = [c for c in out if c.family in wanted]
    return out


def requested_families(families=None, models=None):
    """The families a run ASKED FOR, in FAMILY_ORDER.

    NOT the families that produced rows, and the difference is the whole
    reason this exists. A family can end up with no row for two unrelated
    reasons -- nobody asked for it, or nobody ever wrote a model in it -- and
    only the second is a bug. The renderers announce `NO MODEL REGISTERED` for
    a rowless family, which is the one output this module was built to
    produce, so they have to be told which of the two they are looking at.

    DERIVING THIS FROM THE RESOLVED CLASSES WOULD COLLAPSE THE TWO CASES, and
    that is the trap: `--families deep` on a hypothetically empty `deep` would
    resolve to no class, hence to no family, and the report would go silent
    exactly where this module must speak up. So the `families` branch returns
    what was asked, not what was found.

    Validation is delegated to `chosen_classes`, which raises on an unknown
    name -- so a typo cannot reach a renderer and be read as an empty family.
    """
    chosen = chosen_classes(families, models)
    if models:
        asked = {c.family for c in chosen}
    elif families:
        asked = set(families)
    else:
        asked = set(FAMILY_ORDER)
    return [f for f in FAMILY_ORDER if f in asked]


def _empty_rows(dataset, cls, status, strata, detail=""):
    """The four rows of a cell that did not run.

    Stratum sizes are a property of the DATASET and not of the model: we fill
    them even here. Without them, a `nan` is indistinguishable from an empty
    stratum — and contact-high-school's inductive stratum is empty by
    construction.
    """
    return [
        Row(
            dataset=dataset,
            model=cls.name,
            family=cls.family,
            stratum=name,
            status=status,
            ap=float("nan"),
            area=float("nan"),
            chance=float("nan"),
            mrr=float("nan"),
            hits=float("nan"),
            mrr_chance=float("nan"),
            hits_chance=float("nan"),
            n_pairs=n_p,
            n_positives=n_pos,
            detail=detail,
        )
        for name, n_p, n_pos in strata
    ]


def _precondition_status(cls, corpus, no_gpu, has_torch, cuda):
    """Why this cell will not run, or None when it does."""
    probe = cls()
    if not probe.applicable(corpus):
        return SKIPPED_BIPARTITE if probe.bipartite_only else SKIPPED_UNIPARTITE
    if probe.needs_gpu:
        if no_gpu:
            return SKIPPED_GPU
        if not has_torch:
            return GPU_MISSING
    return None


class EmbeddingCache:
    """{(embedder_name, i_cut): (Z, valid)}, built lazily, one dataset at a time.

    KEYED ON THE EVENT INDEX, NEVER ON A FLOAT TIME, which is the repository's
    rule for every cache key.

    TWO ENTRIES PER EMBEDDER, AND THAT IS THE LEAK FIX. A light model fits its
    coefficients on features built at the inner cut and applies them at the
    outer one; the embedding columns have to follow, or the coefficients are
    trained against a representation that has already seen [i_fit, i_cut).
    Shared across models and strata: without the cache, four light models times
    four strata would refit the same embedding sixteen times. Z is n x 32
    float32, 1.2 MB at n = 9227, so the cache itself is free.
    """

    def __init__(self, ctx, i_fit):
        self.ctx = ctx
        self.i_fit = i_fit
        self._store = {}

    def _fit(self, name, i_cut):
        from ..embedding import get as embedding_get
        from ..prediction import state_at as _state_at

        cut_ctx = Context(
            corpus=self.ctx.corpus,
            i_cut=i_cut,
            state=self.ctx.state if i_cut == self.ctx.i_cut
            else _state_at(self.ctx.corpus, i_cut),
            H=self.ctx.H,
            tau=self.ctx.tau,
            seed=self.ctx.seed,
        )
        cut_ctx.labels = (
            self.ctx.labels
            if i_cut == self.ctx.i_cut
            else self.ctx.extra.get("labels_fit")
        )
        return embedding_get(name)().fit(cut_ctx, dim=32).coordinates()

    def inject(self, name):
        """Fill ctx.Z and ctx.extra for `name`. Raises for the panel to map."""
        variant = self.ctx.extra.get("partition")
        for i_cut in (self.i_fit, self.ctx.i_cut):
            key = (name, i_cut, variant)
            if key not in self._store:
                self._store[key] = self._fit(name, i_cut)
        Z_fit, valid_fit = self._store[(name, self.i_fit, variant)]
        Z, valid = self._store[(name, self.ctx.i_cut, variant)]
        self.ctx.Z = Z
        self.ctx.extra["Z_valid"] = valid
        self.ctx.extra["Z_fit"] = Z_fit
        self.ctx.extra["Z_valid_fit"] = valid_fit
        self.ctx.extra["embedder"] = name

    def clear(self):
        self.ctx.Z = None
        for key in ("Z_valid", "Z_fit", "Z_valid_fit", "embedder"):
            self.ctx.extra.pop(key, None)


class ClusteringCache:
    """{(variant, i_cut): (labels, Blocks)}, built lazily, one dataset at a time.

    THE SAME SHAPE AS EmbeddingCache ABOVE, AND FOR THE SAME REASON. Keyed on
    the event index, never on a float time. Two entries per variant, because a
    model that fits coefficients at the inner cut and applies them at the outer
    one needs the partition to follow -- reusing the outer partition at the
    inner cut would hand the fit a view of [i_fit, i_cut), which is exactly the
    leak the three-window split exists to prevent.

    TWO VARIANTS, AND THE SECOND IS NOT OPTIONAL. "real" is the dendrogram's
    cut at the k that maximizes train modularity. "shuffled" permutes those
    labels at PRESERVED BLOCK SIZES, which is the null the paper requires: the
    partition is computed to minimize the cut, so inter-block pairs are the
    ones it declares improbable, and a block prior scoring well on them is
    partly scoring its own construction. The two arms differ in the partition
    and in nothing else -- same k, same sizes, same theta estimator, same cut.

    Cost: one dendrogram per cut, shared across every model and stratum. The
    Fiedler bisection is cheap enough that the sharing is a convenience rather
    than a necessity -- 0.69 s on bitcoinotc, the largest tree of the corpus --
    but the four block arms would otherwise rebuild the identical tree four
    times, and the shuffled arm has to permute THE SAME partition the real arm
    cut, or the two differ in more than the shuffle.
    """

    REAL = "real"
    SHUFFLED = "shuffled"

    FINE_FACTOR = 4

    def __init__(self, ctx, i_fit, i_fit2=0, k_blocks=None):
        self.ctx = ctx
        self.i_fit = i_fit
        self.k_blocks = k_blocks
        self._prev = {ctx.i_cut: i_fit, i_fit: i_fit2}
        self._store = {}
        self._trees = {}

    def _tree(self, i_cut):
        from ..clustering import hierarchy

        if i_cut not in self._trees:
            self._trees[i_cut] = hierarchy(self.ctx.corpus, i_cut)
        return self._trees[i_cut]

    def _labels(self, i_cut):
        """The dendrogram's cut at the k maximizing train modularity.

        Or at self.k_blocks when that is set, CLAMPED to the tree's k_max --
        the two cuts have different heights (17 and 14 bipartitions on
        email-Enron), so a forced k above either one means "as deep as this
        tree goes" rather than failing, and the effective value is what
        Blocks.k reports.
        """
        import numpy as np
        import scipy.sparse as sp

        from ..clustering import choose_k

        corpus = self.ctx.corpus
        dendro = self._tree(i_cut)
        if not dendro.bipartitions:
            return np.full(corpus.n, -1, dtype=np.int32), 0

        if self.k_blocks is not None:
            k = min(dendro.k_max, max(1, self.k_blocks))
            return dendro.cut(k), k

        src, dst = corpus.src[:i_cut], corpus.dst[:i_cut]
        W = sp.coo_matrix(
            (np.ones(len(src), dtype=np.float64), (src, dst)),
            shape=(corpus.n, corpus.n),
        ).tocsr()
        W = W + W.T
        k, _, _ = choose_k(dendro, W, corpus.bipartite, corpus.n_users)
        return dendro.cut(k), k

    def _shuffle(self, labels, i_cut):
        """Permute the labels of the ACTIVE nodes, sizes preserved.

        The inactive ones keep -1: they are not a block, and moving them would
        change the newcomer population between the two arms, which would make
        the comparison measure two things at once.
        """
        import numpy as np

        out = labels.copy()
        active = np.flatnonzero(labels >= 0)
        rng = np.random.default_rng((self.ctx.seed, i_cut))
        out[active] = labels[rng.permutation(active)]
        return out

    def _build(self, variant, i_cut):
        from ..clustering import blocks_at

        labels, k = self._labels(i_cut)
        fine = self._fine_labels(i_cut, k)
        if variant == self.SHUFFLED:
            labels = self._shuffle(labels, i_cut)
            fine = self._shuffle(fine, i_cut)
        build = partial(
            blocks_at,
            self.ctx.corpus,
            i_cut,
            tau=self.ctx.tau,
            i_prev=self._prev.get(i_cut, 0),
        )
        return labels, build(labels), build(fine)

    def _fine_labels(self, i_cut, k):
        """The same tree cut FINE_FACTOR times lower, capped at k_max."""
        import numpy as np

        dendro = self._tree(i_cut)
        if not dendro.bipartitions:
            return np.full(self.ctx.corpus.n, -1, dtype=np.int32)
        return dendro.cut(min(dendro.k_max, max(k * self.FINE_FACTOR, k + 1)))

    def inject(self, variant):
        """Fill ctx.labels and ctx.blocks for `variant`. Raises for the panel."""
        for i_cut in (self.i_fit, self.ctx.i_cut):
            key = (variant, i_cut)
            if key not in self._store:
                self._store[key] = self._build(variant, i_cut)
        labels_fit, blocks_fit, fine_fit = self._store[(variant, self.i_fit)]
        labels, blocks, fine = self._store[(variant, self.ctx.i_cut)]
        self.ctx.labels = labels
        self.ctx.blocks = blocks
        self.ctx.extra["labels_fit"] = labels_fit
        self.ctx.extra["blocks_fit"] = blocks_fit
        self.ctx.extra["blocks_fine"] = fine
        self.ctx.extra["blocks_fine_fit"] = fine_fit
        self.ctx.extra["partition"] = variant

    def clear(self):
        self.ctx.labels = None
        self.ctx.blocks = None
        for key in (
            "labels_fit",
            "blocks_fit",
            "blocks_fine",
            "blocks_fine_fit",
            "partition",
        ):
            self.ctx.extra.pop(key, None)


def evaluate_cell(cls, ctx, u, v, y, regime, strata, *, chrono=False,
                  memory=False, cuda=False):
    """One (dataset x model) cell: prepare, score, reduce to the four strata.

    THE SCORE VECTOR DOES NOT SURVIVE ITS REDUCTION. It weighs 69 MB on
    bitcoinotc; keeping twelve at a time would be 830 MB for nothing. We reduce
    to four Rows then free, which makes the panel's memory cost independent of
    the number of models.
    """
    model = cls()
    fallback = model.needs_gpu and not cuda
    status = CPU_FALLBACK if fallback else OK

    if memory:
        tracemalloc.start()
    t0 = time.perf_counter()
    model.prepare(ctx)
    _synchronize(model.needs_gpu, cuda)
    t1 = time.perf_counter()
    scores = model.score(u, v)
    _synchronize(model.needs_gpu, cuda)
    t2 = time.perf_counter()
    peak = float("nan")
    if memory:
        peak = tracemalloc.get_traced_memory()[1] / 1e6
        tracemalloc.stop()

    scores = as_f32(scores, len(u), f"{ctx.corpus.name}/{cls.name}")

    note = ""
    if chrono and hasattr(model, "detail"):
        note = model.detail()

    rows = []
    for (name, code), (_, n_p, n_pos) in zip(STRATA, strata):
        m = mask(regime, code)
        s_s, y_s = scores[m], y[m]
        sr = source_ranks(ctx.corpus, scores, y, where=m)
        r_lo, g, cand = sr.r_lo, sr.g, sr.c
        rows.append(
            Row(
                dataset=ctx.corpus.name,
                model=cls.name,
                family=cls.family,
                stratum=name,
                status=status,
                ap=average_precision(s_s, y_s),
                area=auc(s_s, y_s),
                chance=chance(y_s),
                mrr=mrr(r_lo, g),
                hits=hits_at_k(r_lo, g),
                mrr_chance=mrr_chance(cand),
                hits_chance=hits_chance(cand),
                n_pairs=n_p,
                n_positives=n_pos,
                mrr_filtered=mrr(sr.r_lo_f, sr.g_f),
                hits_filtered=hits_at_k(sr.r_lo_f, sr.g_f),
                mrr_chance_filtered=mrr_chance(sr.c_f),
                hits_chance_filtered=hits_chance(sr.c_f),
                t_prepare=(t1 - t0) if chrono else float("nan"),
                t_score=(t2 - t1) if chrono else float("nan"),
                peak_mb=peak,
                detail=note if name == "all" else "",
            )
        )
    del scores
    return rows


def evaluate_dataset(name, data_dir="data", *, families=None, models=None,
                     seed=0, no_gpu=False, chrono=False, memory=False,
                     k_blocks=None):
    """Return (Header, [Row]) for one dataset. One Corpus at a time.

    Module 2 has one operator here, the recursive spectral bisection of
    bisection.py -- Fiedler on a unipartite group, Dhillon co-clustering on a
    bipartite one -- which is what every reported number uses and what the
    witnesses pin.

    `k_blocks` forces the cut level of the partition instead of letting
    choose_k select it; None is the reported configuration. ClusteringCache
    says why the override exists.
    """
    has_torch, cuda = torch_state()
    corpus = load(name, data_dir)
    k = splits(corpus)
    state = state_at(corpus, k.i_split)
    ctx = Context(
        corpus=corpus,
        i_cut=k.i_split,
        state=state,
        H=k.H,
        tau=k.H_cal,
        seed=seed,
        i_fit=k.i_fit,
    )
    cache = EmbeddingCache(ctx, k.i_fit)
    clusters = ClusteringCache(
        ctx, k.i_fit, k.i_fit2, k_blocks=k_blocks
    )
    u, v = enumerate_pairs(corpus)
    y, regime = targets_and_regimes(corpus, k.i_split)

    strata = []
    for stratum_name, code in STRATA:
        m = mask(regime, code)
        strata.append((stratum_name, int(m.sum()), int(y[m].sum())))

    header = Header(
        dataset=name,
        n=corpus.n,
        n_users=corpus.n_users,
        m=corpus.m,
        n_pairs=corpus.n_pairs,
        bipartite=corpus.bipartite,
        splits=k.describe(),
        strata=strata,
    )

    rows = []
    for cls in chosen_classes(families, models):
        precondition = _precondition_status(cls, corpus, no_gpu, has_torch, cuda)
        if precondition is not None:
            rows.extend(_empty_rows(name, cls, precondition, strata))
            continue

        if cls.needs_clustering is not None:
            if cls.needs_clustering not in (
                ClusteringCache.REAL,
                ClusteringCache.SHUFFLED,
            ):
                rows.extend(
                    _empty_rows(
                        name, cls, CLUSTERING_MISSING, strata,
                        f"unknown partition variant: {cls.needs_clustering!r}",
                    )
                )
                continue
            try:
                clusters.inject(cls.needs_clustering)
            except Exception as exc:  # noqa:
                rows.extend(
                    _empty_rows(
                        name, cls, CLUSTERING_FAILED, strata,
                        f"{type(exc).__name__}: {exc}"[:120],
                    )
                )
                continue
        else:
            clusters.clear()

        if cls.needs_embedding is not None:
            try:
                cache.inject(cls.needs_embedding)
            except KeyError as exc:
                rows.extend(
                    _empty_rows(
                        name, cls, EMBEDDING_MISSING, strata, str(exc)[:120]
                    )
                )
                continue
            except ImportError as exc:
                rows.extend(
                    _empty_rows(name, cls, GPU_MISSING, strata, str(exc)[:120])
                )
                continue
            except Exception as exc:  # noqa:
                rows.extend(
                    _empty_rows(
                        name, cls, EMBEDDING_FAILED, strata,
                        f"{type(exc).__name__}: {exc}"[:120],
                    )
                )
                continue
        else:
            cache.clear()

        try:
            rows.extend(
                evaluate_cell(
                    cls, ctx, u, v, y, regime, strata,
                    chrono=chrono, memory=memory, cuda=cuda,
                )
            )
        except (MemoryError, RuntimeError) as exc:
            rows.extend(
                _empty_rows(name, cls, MEMORY, strata, str(exc)[:120])
            )
        except Exception as exc:  # noqa:
            rows.extend(
                _empty_rows(
                    name, cls, ERROR, strata, f"{type(exc).__name__}: {exc}"[:120]
                )
            )
    return header, rows


def panel(datasets=None, data_dir="data", **kw):
    """Generator of (Header, [Row]), one dataset at a time.

    A GENERATOR AND NOT A LIST, so the caller can render a block then free: a
    single Corpus and a single GraphState live at a time. On bitcoinotc, `A`
    weighs 138 MB and `t_last` 277 MB; keeping them for all eight datasets
    would be gratuitously impossible.
    """
    for name in datasets or ORDER:
        header, rows = evaluate_dataset(name, data_dir, **kw)
        yield header, rows
        del header, rows
