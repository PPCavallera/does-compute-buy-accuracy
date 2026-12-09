from dataclasses import dataclass

import numpy as np

COMPONENT = "component"
FIEDLER = "fiedler"
DHILLON = "dhillon"
SOLVER_FAILURE = "solver_failure"


@dataclass
class Bipartition:
    """One cut: a group divides in two."""

    parent: np.ndarray
    left: np.ndarray
    right: np.ndarray
    reason: str
    value: float

    @property
    def size(self):
        return len(self.parent)


@dataclass
class Dendrogram:
    """Sequence of bipartitions, replayable up to any level."""

    n: int
    bipartitions: list
    active: np.ndarray
    n_forced: int

    @property
    def k_max(self):
        return len(self.bipartitions) + 1

    @property
    def k_min_useful(self):
        """Below this, the partition describes no community structure.

        The first n_forced bipartitions separate connected components: they are
        imposed by the topology, not found by the spectrum. On bitcoinotc, k=4
        with n_forced=3 gives sizes [4859, 1018, 2, 2] and a modularity of
        exactly 0.000. Any grid of k must start here, otherwise the panel
        compares incomparable steps from one dataset to the next.
        """
        return self.n_forced + 2

    def cut(self, k):
        """Labels after the first k-1 bipartitions. -1 for inactive nodes."""
        if not 1 <= k <= self.k_max:
            raise ValueError(f"k={k} outside [1, {self.k_max}]")

        label = np.full(self.n, -1, dtype=np.int32)
        label[self.active] = 0
        for i, s in enumerate(self.bipartitions[: k - 1]):
            label[s.right] = i + 1

        seen = label >= 0
        _, compact = np.unique(label[seen], return_inverse=True)
        out = np.full(self.n, -1, dtype=np.int32)
        out[seen] = compact.astype(np.int32)
        return out

    def sizes(self, k):
        lab = self.cut(k)
        return sorted(np.bincount(lab[lab >= 0]).tolist(), reverse=True)

    def describe(self, k):
        t = self.sizes(k)
        preview = t if len(t) <= 8 else t[:7] + [f"... (+{len(t) - 7})"]
        return f"k={k} sizes {preview}"
