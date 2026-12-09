from typing import NamedTuple

import numpy as np


class SourceRanks(NamedTuple):
    """What source_ranks returns: three arrays twice, raw then filtered.

        r_lo, g, c          ranked against the source's WHOLE masked row
        r_lo_f, g_f, c_f    ranked against that row MINUS the source's other
                            positives, which is TGB's filtered convention

    BOTH, ALWAYS, AND OUT OF ONE SORT. A `filtered=True` flag was the obvious
    alternative and it is worse twice over: it would either sort each source's
    row a second time -- the only expensive thing this function does -- or make
    the return ARITY depend on an argument, which is unreadable at a call site
    that unpacks. A bare 6-tuple was the other option, and its failure mode is
    silent: r_lo_f and g_f are both small positive int64 arrays, so a
    positional slip giving mrr(r_lo, g_f) returns a plausible number instead of
    raising. Named fields cost nothing here, since every call site had to be
    touched anyway.

    STILL A TUPLE, so `zip(*(a.tolist() for a in source_ranks(...)))` keeps
    working in the verification harness.
    """

    r_lo: np.ndarray
    g: np.ndarray
    c: np.ndarray
    r_lo_f: np.ndarray
    g_f: np.ndarray
    c_f: np.ndarray


def enumerate_pairs(corpus):
    """Return (u, v) for every evaluable pair, in canonical order.

    ALWAYS A TUPLE, ON BOTH BRANCHES. The unipartite branch used to return a
    generator, hence consumable only once, where the bipartite one returned a
    tuple: a caller looping over the 8 datasets broke on one branch and not on
    the other. And the laziness was illusory — in a generator expression the
    outermost iterable is evaluated AT CREATION, so triu_indices had already
    allocated its two int64 arrays before any consumption. Only the .astype was
    deferred.

    Allocation peak on bitcoinotc: 2 x int64 x 17 290 140 = 277 MB for
    triu_indices, plus 2 x int32 = 138 MB after conversion, i.e. 415 MB
    transient. This is the panel's enumeration floor, and it comes from here
    and not from a model.
    """
    if corpus.bipartite:
        n_items = corpus.n - corpus.n_users
        u = np.repeat(
            np.arange(corpus.n_users, dtype=np.int32), n_items
        )
        v = np.tile(
            np.arange(corpus.n_users, corpus.n, dtype=np.int32), corpus.n_users
        )
        return u, v
    i, j = np.triu_indices(corpus.n, k=1)
    return i.astype(np.int32), j.astype(np.int32)


def _pair_index(corpus, u, v):
    """Linear index of a pair within the canonical enumeration.

    Lets us mark a set of pairs without building a dictionary: on bitcoinotc
    there are 17.3 M pairs, and a Python dict would cost gigabytes where a
    boolean array fits in 17 MB.
    """
    if corpus.bipartite:
        n_items = corpus.n - corpus.n_users
        return u.astype(np.int64) * n_items + (v.astype(np.int64) - corpus.n_users)
    n = np.int64(corpus.n)
    uu = u.astype(np.int64)
    vv = v.astype(np.int64)
    return uu * (2 * n - uu - 1) // 2 + (vv - uu - 1)


def _pairs_in(corpus, start, end):
    """Boolean set of the pairs appearing in [start, end)."""
    marked = np.zeros(corpus.n_pairs, dtype=bool)
    if end > start:
        marked[_pair_index(corpus, corpus.src[start:end], corpus.dst[start:end])] = True
    return marked


def _row_offsets(corpus):
    """off[u] = linear index of the pair (u, u+1). Unipartite only.

    Length n, so it costs nothing, and it is what makes a node's candidate row
    reachable without holding the full (u, v) enumeration.
    """
    n = np.int64(corpus.n)
    uu = np.arange(n, dtype=np.int64)
    return uu * (2 * n - uu - 1) // 2


def _unrank(corpus, idx, off=None):
    """(u, v) of the given linear indices. The inverse of _pair_index.

    DELIBERATELY RESTRICTED TO A SUBSET. A full inverse over n_pairs would cost
    the 138 MB per array that this module's header exists to avoid; applied to
    the positives alone it is a few thousand entries. That asymmetry is the
    whole reason this function takes indices instead of returning arrays sized
    by the enumeration.
    """
    idx = np.asarray(idx, dtype=np.int64)
    if corpus.bipartite:
        n_items = corpus.n - corpus.n_users
        return (idx // n_items).astype(np.int32), (
            idx % n_items + corpus.n_users
        ).astype(np.int32)
    if off is None:
        off = _row_offsets(corpus)
    u = np.searchsorted(off, idx, side="right") - 1
    v = idx - off[u] + u + 1
    return u.astype(np.int32), v.astype(np.int32)


def _candidate_row(corpus, s, off):
    """Linear indices of every pair in which node `s` is an endpoint.

    Unipartite: two gathers, because the u < v storage convention splits the
    row in two. The pairs (s, v>s) are CONTIGUOUS, the pairs (w<s, s) are a
    strided arange expression. Length n - 1 either way.

    Bipartite: one contiguous slice of length n_items. `s` is a user; items are
    never sources, see source_ranks.
    """
    if corpus.bipartite:
        n_items = corpus.n - corpus.n_users
        base = np.int64(s) * n_items
        return np.arange(base, base + n_items, dtype=np.int64)
    n = corpus.n
    lower = off[:s] + (s - np.arange(s, dtype=np.int64) - 1)
    upper = np.arange(off[s], off[s] + (n - 1 - s), dtype=np.int64)
    return np.concatenate((lower, upper))


def source_ranks(corpus, scores, y, where=None):
    """Rank of each positive partner within its source's candidate set.

    Returns (r_lo, g, c), one entry per (source, positive partner) slot:

        r_lo  rank of the TOP of the tie group the partner falls in, 1-based
              and counted by decreasing score
        g     size of that tie group
        c     size of the source's candidate set, after `where`

    THE TIE GROUP IS RETURNED, NOT A SINGLE RANK, and that is the point of the
    signature. MRR is not linear in the rank, so an averaged rank is not the
    expectation of its reciprocal; the caller needs the bounds to compute the
    expectation exactly. See metrics.mrr.

    THE CANDIDATE SET IS COMPLETE, which is what this protocol buys -- but the
    comparison this docstring used to draw was factually wrong, and the error
    had been copied into the paper's novelty claim. TGB DOES NOT SAMPLE ON
    tgbl-wiki: v2 ranks the true destination against every possible destination
    of the source, all 1000, because that dataset is its smallest. It samples
    on the larger ones, and the paper's section 2.1 records which. So
    exhaustive enumeration is a PRECEDENT here, not an invention, and on the
    one dataset the two corpora share.

    ONE CONVENTION SEPARATED US FROM TGB, AND NOW BOTH ARE RETURNED. TGB
    filters -- a positive is never offered as a negative to the same query --
    and the raw columns do not, so a source's other positives over the whole
    evaluation window compete in its own row: 8.9 per source on tgbl-wiki, 111
    at worst. Measured with an oracle scorer, a perfect RAW ranking therefore
    reaches MRR 0.7067 there and not 1.0, H@10 0.9215 and not 1.0 -- step2
    recomputes both from y alone, so those two numbers are now checks rather
    than claims. The FILTERED columns have an oracle ceiling of exactly 1.0 and
    are the ones that compare to a published MRR, which is what removes the
    ad-hoc division by 0.7067 the comparison used to need.

    THE FILTERED COLUMN OVER-CORRECTS, because our filtering is per-WINDOW
    where TGB's is per-TIMESTAMP: we drop every other positive of the source
    over the whole evaluation window, up to 110 candidates of 1000, where TGB
    drops the handful colliding at that single t. Raw therefore under-states
    and filtered over-states, which predicted that a published MRR would fall
    BETWEEN the two columns.

    THAT PREDICTION WAS MEASURED AND IT IS FALSE, which is worth more than the
    prediction was. On the five models tgbl-wiki shares with TGB, the bracket
    contains NONE of the published figures, and the reason is that filtering is
    a small effect: +1.1% on graphmixer to +13.6% on edgebank_tw. The residual
    is the per-event weighting instead -- TGB ranks ~23 600 test events where
    we rank 5 593 unique pairs once, and the duplicates we drop are the
    recurrent, hence easy, ones. The direction is not even constant: four of
    the five sit below their published figure and `tgat` sits ABOVE it, 0.2114
    filtered against 0.141 published. So the gap is not our reductions being
    crippled, and dividing by the 0.7067 ceiling -- which this repository did
    report once -- over-stated us by about 40% where the honest correction is
    14% at most. The paper's section 3.1 carries the distinction and the numbers.

    DIRECTION IS ASYMMETRIC BETWEEN THE TWO GRAPH TYPES, deliberately.
    Unipartite: each positive pair yields TWO slots, u querying v and v
    querying u. The relation is symmetric and no endpoint is privileged, so
    keeping one direction would make the metric depend on the u < v storage
    convention -- exactly the order-dependence that auc's tie handling exists
    to remove. Bipartite: ONE slot, the user querying the item. Users and items
    are not interchangeable, and ranking items for a user is the convention
    the recommendation literature invokes.

    RANKING HAPPENS INSIDE THE STRATUM when `where` is given, so that a source
    competes only against its masked pairs. This keeps the row consistent: ap,
    auc and chance on the same Row are all computed on the masked subset. The
    alternative reading -- a transductive positive should compete against
    everything -- is defensible but would make one column of a row answer a
    different question from its neighbours.

    NO SORT OVER THE ENUMERATION. Grouping by a lexsort over the doubled source
    array is 34.6 M slots on bitcoinotc's `all` stratum, ~0.9 GB transient and
    some ten seconds per model per stratum. Instead the layout is exploited
    directly (see _candidate_row), each source's own row is sorted once, and
    only the sources holding at least one positive are visited -- hundreds to
    thousands, never n.
    """
    scores = np.asarray(scores)
    positive = np.asarray(y, dtype=bool)
    if where is not None:
        positive = positive & np.asarray(where, dtype=bool)
    idx = np.flatnonzero(positive)

    empty = np.empty(0, dtype=np.int64)
    if len(idx) == 0:
        return SourceRanks(empty, empty, empty, empty, empty, empty)

    off = None if corpus.bipartite else _row_offsets(corpus)
    pu, pv = _unrank(corpus, idx, off)

    if corpus.bipartite:
        src_of_slot, partner_of_slot = pu, pv
    else:
        src_of_slot = np.concatenate((pu, pv))
        partner_of_slot = np.concatenate((pv, pu))

    order = np.argsort(src_of_slot, kind="stable")
    src_sorted = src_of_slot[order]
    sources, starts = np.unique(src_sorted, return_index=True)
    bounds = np.append(starts, len(src_sorted))

    r_lo = np.empty(len(src_sorted), dtype=np.int64)
    g = np.empty(len(src_sorted), dtype=np.int64)
    c = np.empty(len(src_sorted), dtype=np.int64)
    r_lo_f = np.empty(len(src_sorted), dtype=np.int64)
    g_f = np.empty(len(src_sorted), dtype=np.int64)
    c_f = np.empty(len(src_sorted), dtype=np.int64)

    for k, s in enumerate(sources):
        row = _candidate_row(corpus, int(s), off)
        if where is not None:
            row = row[np.asarray(where, dtype=bool)[row]]
        candidates = np.sort(scores[row])
        n_cand = len(candidates)

        slot = slice(bounds[k], bounds[k + 1])
        partners = partner_of_slot[order[slot]]
        value = scores[_pair_index(corpus, *_as_pair(corpus, s, partners))]

        hi = np.searchsorted(candidates, value, side="right")
        lo = np.searchsorted(candidates, value, side="left")
        r_lo[slot] = n_cand - hi + 1
        g[slot] = hi - lo
        c[slot] = n_cand

        own = np.sort(value)
        q = len(own)
        own_hi = np.searchsorted(own, value, side="right")
        own_lo = np.searchsorted(own, value, side="left")
        r_lo_f[slot] = (n_cand - hi - (q - own_hi)) + 1
        g_f[slot] = (hi - lo) - ((own_hi - own_lo) - 1)
        c_f[slot] = n_cand - (q - 1)

    return SourceRanks(r_lo, g, c, r_lo_f, g_f, c_f)


def _as_pair(corpus, s, partners):
    """Put (s, partners) back into the canonical (u, v) order.

    Unipartite storage is u < v, so a source querying a smaller partner has to
    be swapped before _pair_index can be applied. Bipartite needs no swap: the
    source is always the user, hence always the first coordinate.
    """
    s = np.full(len(partners), s, dtype=np.int32)
    if corpus.bipartite:
        return s, partners
    return np.minimum(s, partners), np.maximum(s, partners)


TRANSDUCTIVE, NEW_LINK, INDUCTIVE = 0, 1, 2
REGIME_NAMES = {
    TRANSDUCTIVE: "transductive_pair",
    NEW_LINK: "new_link",
    INDUCTIVE: "inductive",
}


def targets_and_regimes(corpus, i_split):
    """Return (y, regime) for every pair, in canonical order.

    y        : does the pair appear in the test window [i_split, m) ?
    regime   : one of the three strata, which form a PARTITION.

    The usual trichotomy "all / transductive / inductive" silently merges the
    "both nodes seen but the pair unseen" stratum into one of the buckets. Yet
    that is where most of the mass lies on datasets with high edge turnover. We
    therefore separate it:

        transductive_pair : the pair has already been seen in training
        new_link          : unseen pair, but both nodes are known
        inductive         : at least one node never seen in training

    Consequence verified at step 1: `inductive` is EMPTY on
    contact-high-school (0 unseen nodes out of 327) and holds THREE unseen
    nodes on email-Enron -- "a single node" stood here and was wrong. The count
    matters beyond the typo, because the stratum's SAMPLE SIZE is the node
    count and not the pair count: those three nodes generate
    3*(143-3) + C(3,2) = 423 pairs, and all 22 of the stratum's positives hang
    off the same three. An interval computed on 423 pairs as if they were
    independent is therefore badly over-confident, and the same holds on the
    other six: 110 unseen nodes generate lastfm's 108 176 pairs, 1 220 generate
    tgbl-wiki's 1 382 918. Resample NODES, not pairs.

    The metrics will return nan on an empty stratum, by construction and not by
    failure.
    """
    y = _pairs_in(corpus, i_split, corpus.m)
    seen = _pairs_in(corpus, 0, i_split)

    active = np.zeros(corpus.n, dtype=bool)
    active[corpus.src[:i_split]] = True
    active[corpus.dst[:i_split]] = True

    u, v = enumerate_pairs(corpus)
    known = active[u] & active[v]

    regime = np.full(corpus.n_pairs, INDUCTIVE, dtype=np.int8)
    regime[known] = NEW_LINK
    regime[seen] = TRANSDUCTIVE
    return y, regime


def mask(regime, code=None):
    """Mask of one stratum, or everything when `code` is None."""
    if code is None:
        return np.ones(len(regime), dtype=bool)
    return regime == code
