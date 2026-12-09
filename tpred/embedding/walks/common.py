import numpy as np

WINDOW = 10
NEGATIVES = 5
WALKS = 10
WALK_LENGTH = 80

WALKER_CHUNK = 8192

SGD_BATCH = 4096
SGD_LR = 0.025

MAX_PAIRS = 2_000_000
SGD_EPOCHS = 1

MAX_NORM = 10.0


def project_rows(Z, max_norm):
    """Scale back, in place, the rows whose norm exceeds `max_norm`.

    A row under the cap is NEVER WRITTEN -- not multiplied by 1.0 -- so a fit
    that stays inside the ball is untouched down to the bit rather than merely
    to rounding. That is the property the witness depends on.
    """
    nrm = np.linalg.norm(Z, axis=1)
    over = nrm > max_norm
    if over.any():
        Z[over] *= (max_norm / nrm[over])[:, None]


def square_adjacency(ctx):
    """Binary symmetric [n, n] float32, both sides merged when bipartite."""
    state = ctx.state
    B = state.binary()
    if not state.bipartite:
        return B
    n, nu = state.n, state.n_users
    A = np.zeros((n, n), dtype=np.float32)
    A[:nu, nu:] = B
    A[nu:, :nu] = B.T
    return A


def netmf_matrix(A, window=WINDOW, negatives=NEGATIVES):
    """DeepWalk's implicit matrix, Qiu et al. 2018.

        M = (vol(G) / (b T)) * ( sum_{r=1..T} (D^-1 A)^r ) D^-1

    Computed through ONE symmetric eigendecomposition instead of T dense
    products. With A_hat = D^-1/2 A D^-1/2 = U diag(lam) U.T,

        (D^-1 A)^r D^-1 = D^-1/2 A_hat^r D^-1/2

    so the whole sum is D^-1/2 U diag(f(lam)) U.T D^-1/2 with
    f(lam) = sum_{r=1..T} lam^r. T dense matmuls would be 10 n^3; this is one
    eigh plus one gemm.

    f IS SUMMED DIRECTLY, NOT THROUGH ITS CLOSED FORM, and that is deliberate.
    The closed form lam (1 - lam^T) / (1 - lam) is ill-conditioned as lam -> 1,
    and lam = 1 is ATTAINED on every connected component, so it needs a guard
    whose own accuracy then has to be argued. Summing ten terms costs ten
    vector multiplies over n values and is exact for every lam, guard included.
    The guard was planned and then deleted: at T = 10 there is nothing to gain
    by being clever.

    An isolated node has dinv = 0, hence a zero row, hence -- after the
    log(max(M, 1)) of `factorize` -- a zero embedding. That is the OPPOSITE of
    the GNN decision in gnn/common.py not to zero anything out, and both are
    right: a transductive table genuinely has no row for an unseen node, where
    a function returns the generic newcomer. embedding/base.py argues exactly
    that, and this is the cleanest illustration of it in the package.
    """
    deg = A.sum(axis=1)
    vol = float(deg.sum())
    seen = deg > 0
    dinv = np.zeros_like(deg, dtype=np.float64)
    dinv[seen] = deg[seen] ** -0.5

    A_hat = (dinv[:, None] * A) * dinv[None, :]
    lam, U = np.linalg.eigh(A_hat)
    del A_hat

    f = np.zeros_like(lam)
    power = np.ones_like(lam)
    for _ in range(window):
        power *= lam
        f += power

    M = (U * f[None, :]) @ U.T
    del U, lam, f, power
    M *= vol / (negatives * window)
    M *= dinv[:, None]
    M *= dinv[None, :]
    return M


def factorize(M, dim, seen=None):
    """Z = U_d |lam_d|^(1/2) over log(max(M, 1)). Returns (Z, Z_valid).

    Qiu et al. take the truncated SVD of log(max(M, 1)); M is symmetric here,
    so eigh and svd agree up to the sign absorbed into |lam|^(1/2), and eigh is
    one deterministic LAPACK call. The log is the paper's, and it is what turns
    the pointwise mutual information into something a dot product can read.

    THE TRUNCATION ZEROES WHOLE ROWS, AND THAT IS THE PAPER'S BEHAVIOUR, NOT A
    BUG -- but it is severe enough to be stated. max(M, 1) sends every entry
    below 1 to exactly 1, hence to 0 after the log, so a node whose every
    co-occurrence sits under the threshold gets no representation at all.
    Measured: 67 of email-Enron's 143 rows are identically zero, and 1292 of
    tgbl-wiki's 9227 -- of which 72 belong to nodes that DO have an edge, so
    `Z_valid` (which is deg > 0 by contract, uniform across the package)
    overstates what this model actually delivers. The information is not lost:
    a consumer reading |z_u| sees the zero, and the light tier does exactly
    that. It is also the most likely cause of this model's weak AUC on small
    graphs -- 0.548 on email-Enron against node2vec's 0.782.

    M IS CONSUMED IN PLACE. It is an n x n float64, 681 MB at n = 9227, and the
    caller has no use for it afterwards.
    """
    L = np.maximum(M, 1.0, out=M)
    np.log(L, out=L)
    nonzero_rows = np.abs(L).sum(axis=1) > 0
    lam, U = np.linalg.eigh(L)
    order = np.argsort(-np.abs(lam))[:dim]
    Z = (U[:, order] * np.sqrt(np.abs(lam[order]))[None, :]).astype(np.float32)
    if seen is None:
        seen = nonzero_rows
    Z[~seen] = 0.0
    return Z, seen


def adjacency_lists(A):
    """CSR-style (indptr, indices, deg) over the square adjacency.

    Needed because the walks must not depend on the maximum degree. A padded
    [n, max_deg] gather would be 182 MB on mooc, whose 97 items give one of
    them 6369 neighbours, and the per-step cost would follow that worst case
    rather than the mean degree of 3.2 to 130.8.
    """
    nbr = [np.flatnonzero(row) for row in A > 0]
    deg = np.array([len(x) for x in nbr], dtype=np.int64)
    indptr = np.zeros(len(deg) + 1, dtype=np.int64)
    np.cumsum(deg, out=indptr[1:])
    indices = (
        np.concatenate(nbr).astype(np.int32)
        if indptr[-1]
        else np.zeros(0, dtype=np.int32)
    )
    return indptr, indices, deg


def biased_walks(A, p, q, walks=WALKS, length=WALK_LENGTH, rng=None,
                 chunk=WALKER_CHUNK):
    """node2vec's second-order walks. Returns [n_started, length] int32.

    At (prev = t, cur = v) a candidate x gets weight 1/p if x == t, 1 if x is a
    neighbour of t, and 1/q otherwise.

    SAMPLED BY REJECTION, WHICH IS WHAT MAKES THIS AFFORDABLE. The reference
    implementation precomputes an alias table per (edge, neighbour), i.e.
    O(sum deg^2), which explodes on a lastfm user with 50 853 interactions. The
    obvious repair -- gather the candidate row and weight it -- is O(deg) per
    step, and on mooc's degree-6369 item that is 3.6e10 operations for the
    corpus.

    But the weights take only THREE values, so rejection sampling applies:
    propose x uniformly among N(v), accept with probability w(x) / w_max. The
    expected number of proposals is w_max / mean(w), bounded and small -- with
    p = 1 and q = 0.5 the weights are 1, 1 and 2, so w_max = 2 and at least one
    proposal in two is accepted. Each round is O(batch) and never O(deg).

    Walkers advance together and in chunks; the transient is the dense
    membership test A[prev, x], which is why `chunk` exists.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    n = A.shape[0]
    indptr, indices, deg = adjacency_lists(A)
    adjacent = A > 0

    starts = np.repeat(np.flatnonzero(deg > 0), walks)
    if len(starts) == 0:
        return np.zeros((0, length), dtype=np.int32)

    w_max = max(1.0 / p, 1.0, 1.0 / q)
    out = np.empty((len(starts), length), dtype=np.int32)

    def uniform_neighbor(cur, size_rng):
        slot = (size_rng * deg[cur]).astype(np.int64)
        return indices[indptr[cur] + slot]

    for lo in range(0, len(starts), chunk):
        block = starts[lo : lo + chunk]
        b = len(block)
        walk = np.empty((b, length), dtype=np.int32)
        walk[:, 0] = block

        cur = uniform_neighbor(block, rng.random(b))
        walk[:, 1] = cur
        prev = block

        for step in range(2, length):
            x = uniform_neighbor(cur, rng.random(b))
            w = np.full(b, 1.0 / q)
            w[adjacent[prev, x]] = 1.0
            w[x == prev] = 1.0 / p
            pending = rng.random(b) >= w / w_max
            for _ in range(8):
                if not pending.any():
                    break
                idx = np.flatnonzero(pending)
                y = uniform_neighbor(cur[idx], rng.random(len(idx)))
                wy = np.full(len(idx), 1.0 / q)
                wy[adjacent[prev[idx], y]] = 1.0
                wy[y == prev[idx]] = 1.0 / p
                take = rng.random(len(idx)) < wy / w_max
                x[idx[take]] = y[take]
                pending[idx[take]] = False
            walk[:, step] = x
            prev, cur = cur, x

        out[lo : lo + b] = walk
    return out


def sample_context_pairs(sequences, count, window, rng):
    """`count` (center, context) pairs drawn from the walks, without
    materialising the full harvest.

    A DYNAMIC WINDOW, WHICH IS WORD2VEC'S OWN BEHAVIOUR rather than a shortcut
    forced by the budget. The offset is drawn uniformly in 1..window for every
    pair, exactly as word2vec resamples its window size per centre, so near
    contexts are seen more often than far ones -- the implicit distance
    weighting DeepWalk inherits. A fixed-offset harvest would weight all
    distances equally, which is not what either paper does.

    One direction only. The walk is reversible, so (a as centre, b as context)
    and its mirror have the same distribution; emitting both would double the
    cost to sample the same thing twice.
    """
    n_walks, length = sequences.shape
    if n_walks == 0 or length < 2:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    rows = rng.integers(0, n_walks, count)
    offsets = rng.integers(1, min(window, length - 1) + 1, count)
    starts = (rng.random(count) * (length - offsets)).astype(np.int64)
    return (
        sequences[rows, starts].astype(np.int64),
        sequences[rows, starts + offsets].astype(np.int64),
    )


def skipgram(sequences, n, dim, window=WINDOW, negatives=NEGATIVES,
             epochs=SGD_EPOCHS, rng=None, batch=SGD_BATCH, lr=SGD_LR,
             max_pairs=MAX_PAIRS, max_norm=MAX_NORM):
    """Skip-gram with negative sampling, by minibatch SGD.

    Two matrices, as in word2vec: the input one is returned, which is the
    convention node2vec inherits without restating it. Negatives are drawn
    from the unigram distribution over the walks raised to 0.75, also
    word2vec's, also inherited silently by node2vec.

    The pair budget is capped at `max_pairs` -- see the constant for the
    arithmetic that fixes it and for why no scatter-add trick removes the need.

    Both matrices are projected onto the ball of radius `max_norm` after each
    minibatch. See MAX_NORM: that bound is what the per-cluster fits of
    percluster.py need and what the global fits never touch.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    if sequences.shape[0] == 0:
        return np.zeros((n, dim), dtype=np.float32)

    centers, contexts = sample_context_pairs(sequences, max_pairs, window, rng)
    if len(centers) == 0:
        return np.zeros((n, dim), dtype=np.float32)

    freq = np.bincount(sequences.ravel(), minlength=n).astype(np.float64)
    noise = freq**0.75
    total = noise.sum()
    noise = noise / total if total > 0 else np.full(n, 1.0 / n)
    noise_cdf = np.cumsum(noise)

    Z_in = rng.normal(0, 0.01, (n, dim)).astype(np.float32)
    Z_out = np.zeros((n, dim), dtype=np.float32)

    n_pairs = len(centers)
    steps = max(1, (n_pairs + batch - 1) // batch) * epochs
    done = 0
    for _ in range(epochs):
        order = rng.permutation(n_pairs)
        for start in range(0, n_pairs, batch):
            sel = order[start : start + batch]
            c, o = centers[sel], contexts[sel]
            step_lr = lr * max(1e-4, 1.0 - done / steps)
            done += 1

            zc = Z_in[c]
            s = np.einsum("ij,ij->i", zc, Z_out[o])
            g = (1.0 / (1.0 + np.exp(np.clip(s, -30, 30))))[:, None]
            np.add.at(Z_in, c, step_lr * g * Z_out[o])
            np.add.at(Z_out, o, step_lr * g * zc)

            for _ in range(negatives):
                neg = np.searchsorted(noise_cdf, rng.random(len(sel)))
                neg = np.clip(neg, 0, n - 1)
                s = np.einsum("ij,ij->i", zc, Z_out[neg])
                g = (-1.0 / (1.0 + np.exp(np.clip(-s, -30, 30))))[:, None]
                np.add.at(Z_in, c, step_lr * g * Z_out[neg])
                np.add.at(Z_out, neg, step_lr * g * zc)

            project_rows(Z_in, max_norm)
            project_rows(Z_out, max_norm)

    return Z_in
