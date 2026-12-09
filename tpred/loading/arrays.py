import numpy as np

from ..formats.kinds import COLUMNS, HEADER_ROWS, REINDEXED_PER_SIDE


STATE_LABEL_COLUMN = {"jodie": 3}


def load_edgelist(path, kind, *, with_state_label=False):
    """Return (src, dst, ts) as int64/float64, ids in a global space.

    `with_state_label=True` appends the state label in fourth position. It only
    exists in the JODIE format (dropout on mooc, ban on tgbl-wiki); asking for
    it elsewhere raises.
    """
    cols = COLUMNS[kind]
    if with_state_label:
        if kind not in STATE_LABEL_COLUMN:
            raise ValueError(f"no state label in format {kind}")
        cols = (*cols, STATE_LABEL_COLUMN[kind])

    if kind == "snap_txt":
        raw = np.loadtxt(path, usecols=cols, ndmin=2)
    else:
        raw = np.loadtxt(
            path, delimiter=",", skiprows=HEADER_ROWS[kind], usecols=cols, ndmin=2
        )

    src = raw[:, 0].astype(np.int64)
    dst = raw[:, 1].astype(np.int64)
    ts = raw[:, 2].astype(np.float64)

    if kind in REINDEXED_PER_SIDE:
        dst = dst + src.max() + 1

    if with_state_label:
        return src, dst, ts, raw[:, 3].astype(np.int8)
    return src, dst, ts


def load_hypergraph(directory, stem):
    """Project simplices onto a pairwise graph (one clique per simplex).

    A hypergraph snapshot has no "edges" of its own; we therefore count the
    pairs of the projection, while keeping the nodes drawn from the simplices
    themselves so that size-1 simplices stay visible on the node side.
    """
    sizes = np.loadtxt(directory / f"{stem}-nverts.txt", dtype=np.int64, ndmin=1)
    times = np.loadtxt(directory / f"{stem}-times.txt", dtype=np.float64, ndmin=1)
    verts = np.loadtxt(directory / f"{stem}-simplices.txt", dtype=np.int64, ndmin=1)

    offsets = np.concatenate(([0], np.cumsum(sizes)))
    src, dst, ts = [], [], []
    node_ids, node_ts = [], []

    for i, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:])):
        members = verts[lo:hi]
        node_ids.append(members)
        node_ts.append(np.full(len(members), times[i]))
        if len(members) < 2:
            continue
        a, b = np.triu_indices(len(members), k=1)
        src.append(members[a])
        dst.append(members[b])
        ts.append(np.full(len(a), times[i]))

    return (
        np.concatenate(src),
        np.concatenate(dst),
        np.concatenate(ts),
        np.concatenate(node_ids),
        np.concatenate(node_ts),
    )


def load_raw(dataset):
    """Dispatch on a DatasetRef. Returns (src, dst, ts) or the hypergraph
    quintuple."""
    if dataset.hypergraph:
        return load_hypergraph(dataset.path, dataset.stem)
    return load_edgelist(dataset.path, dataset.kind)
