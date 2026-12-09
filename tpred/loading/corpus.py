from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ..formats.timestamps import guess_timescale
from .arrays import load_edgelist, load_hypergraph
from .registry import REGISTRY


class InvalidCorpus(Exception):
    """A load invariant is violated. Always fatal: carrying on would give
    silently wrong numbers."""


@dataclass(frozen=True)
class Corpus:
    """A loaded and normalized dataset. Module 1's contract towards module 2."""

    name: str
    n: int
    n_users: int
    src: np.ndarray
    dst: np.ndarray
    t: np.ndarray
    state_label: np.ndarray | None
    divisor: float
    original_ids: np.ndarray
    self_loops_removed: int
    activity_nodes: np.ndarray | None = None
    activity_t: np.ndarray | None = None

    @property
    def m(self):
        return len(self.t)

    def activity(self):
        """Stream (node, t) of activity events. Always defined."""
        if self.activity_nodes is not None:
            return self.activity_nodes, self.activity_t
        return (
            np.concatenate([self.src, self.dst]),
            np.concatenate([self.t, self.t]),
        )

    @property
    def bipartite(self):
        return self.n_users != self.n

    @property
    def span(self):
        return float(self.t[-1])

    @property
    def n_pairs(self):
        """Number of pairs the exhaustive evaluation will have to score.

        In the bipartite case only user x item pairs are enumerable: pairs on
        the same side cannot be edges, and counting them would add negatives no
        model can miss. On tgbl-wiki that makes 8.2 M instead of 42.6 M.
        """
        if self.bipartite:
            return self.n_users * (self.n - self.n_users)
        return self.n * (self.n - 1) // 2

    def truncate(self, i):
        """The same corpus limited to its first i events.

        Used by the leak test: a feature computed at cut i must give the same
        result on the whole corpus and on its truncation, otherwise it is
        looking past the cut.
        """
        t_cut = self.t[i - 1] if i else -np.inf
        if self.activity_nodes is None:
            nodes, node_t = None, None
        else:
            keep = self.activity_t <= t_cut
            nodes, node_t = self.activity_nodes[keep], self.activity_t[keep]
        return replace(
            self,
            src=self.src[:i],
            dst=self.dst[:i],
            t=self.t[:i],
            state_label=None if self.state_label is None else self.state_label[:i],
            activity_nodes=nodes,
            activity_t=node_t,
        )


def _reindex(src, dst, n_users_raw, extra=None):
    """Return contiguous identifiers over [0, n), left side first.

    Mandatory: source identifiers have holes. bitcoinotc has 5881 distinct
    nodes for a maximal identifier of 6005, email-Eu-core 986 for 1004. Working
    on the raw ones would allocate matrices 4 % too large and, worse, would
    leave empty rows that the clustering would take for isolated nodes.

    `extra` is the per-node activity stream. It goes through the same table and
    may contain nodes absent from the edges — a size-1 simplex produces one.

    Also returns the mapping function, so the caller can map other identifier
    arrays without rebuilding the table.
    """
    if n_users_raw is None:
        chunks = [src, dst] if extra is None else [src, dst, extra]
        ids = np.unique(np.concatenate(chunks))
        table = {v: i for i, v in enumerate(ids.tolist())}
        n_users = len(ids)
    else:
        left, right = np.unique(src), np.unique(dst)
        table = {v: i for i, v in enumerate(left.tolist())}
        table.update({v: len(left) + i for i, v in enumerate(right.tolist())})
        ids = np.concatenate([left, right])
        n_users = len(left)

    def apply_map(a):
        return np.array([table[v] for v in a.tolist()], dtype=np.int32)

    return apply_map(src), apply_map(dst), ids, n_users, apply_map


def _assemble(
    name, src, dst, ts, state_label, dataset, activity_nodes=None, activity_t=None
):
    """The only path to a Corpus. Normalizes then checks."""
    keep = src != dst
    n_self_loops = int((~keep).sum())
    src, dst, ts = src[keep], dst[keep], ts[keep]
    if state_label is not None:
        state_label = state_label[keep]

    src, dst, original_ids, n_users, apply_map = _reindex(
        src, dst, dataset.n_users if dataset.bipartite else None, extra=activity_nodes
    )
    n = len(original_ids)
    if activity_nodes is not None:
        order_n = np.argsort(activity_t, kind="stable")
        activity_nodes = apply_map(activity_nodes[order_n])
        activity_t = (activity_t[order_n] - ts.min()) / dataset.divisor

    if not dataset.bipartite:
        lo = np.minimum(src, dst)
        hi = np.maximum(src, dst)
        src, dst = lo, hi

    order = np.argsort(ts, kind="stable")
    src, dst, ts = src[order], dst[order], ts[order]
    if state_label is not None:
        state_label = state_label[order]
    t = (ts - ts[0]) / dataset.divisor

    corpus = Corpus(
        name=name,
        n=n,
        n_users=n_users if dataset.bipartite else n,
        src=src,
        dst=dst,
        t=t,
        state_label=state_label,
        divisor=dataset.divisor,
        original_ids=original_ids,
        self_loops_removed=n_self_loops,
        activity_nodes=activity_nodes,
        activity_t=activity_t,
    )
    _check_invariants(corpus, dataset, ts)
    return corpus


def _check_invariants(c, dataset, raw_ts):
    """Six assertions, all falsifiable, all fatal."""
    errors = []

    if c.t[0] != 0.0:
        errors.append(f"t[0] = {c.t[0]} instead of 0")
    if not np.all(np.diff(c.t) >= 0):
        errors.append("timestamps not sorted")

    if c.bipartite:
        if not (c.src < c.n_users).all():
            errors.append("a src exceeds n_users in the bipartite case")
        if not (c.dst >= c.n_users).all():
            errors.append("a dst falls on the left side in the bipartite case")
    elif not (c.src < c.dst).all():
        errors.append("u < v convention violated")

    seen = np.unique(np.concatenate([c.src, c.dst]))
    if seen.size != c.n or seen[0] != 0 or seen[-1] != c.n - 1:
        errors.append(
            f"non-contiguous identifiers: {seen.size} values, max {seen[-1]}"
        )

    if c.n != dataset.n:
        errors.append(f"n = {c.n}, the registry declares {dataset.n}")
    if c.n_users != dataset.n_users:
        errors.append(
            f"n_users = {c.n_users}, the registry declares {dataset.n_users}"
        )

    if c.m != dataset.m_ref:
        errors.append(f"m = {c.m}, the registry declares {dataset.m_ref}")

    gap = abs(c.span - dataset.span_ref) / dataset.span_ref
    if gap >= 0.02:
        errors.append(
            f"span {c.span / 86400:.2f} d against {dataset.span_ref / 86400:.2f} d "
            f"expected ({gap:.1%} off)"
        )

    guessed = guess_timescale(raw_ts.min(), raw_ts.max())
    if guessed != dataset.divisor:
        errors.append(
            f"divisor {dataset.divisor} but the heuristic says {guessed}"
        )

    if errors:
        raise InvalidCorpus(f"{c.name} : " + " ; ".join(errors))


def load(name, data_dir=Path("data")):
    """Load a dataset from the registry, normalized and checked."""
    dataset = REGISTRY[name]
    path = dataset.resolve(data_dir)

    if dataset.hypergraph:
        src, dst, ts, nodes, node_t = load_hypergraph(path, path.name)
        return _assemble(name, src, dst, ts, None, dataset, nodes, node_t)

    if dataset.has_state_label:
        src, dst, ts, state_label = load_edgelist(
            path, dataset.kind, with_state_label=True
        )
    else:
        src, dst, ts = load_edgelist(path, dataset.kind)
        state_label = None

    return _assemble(name, src, dst, ts, state_label, dataset)
