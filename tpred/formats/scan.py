import csv
import os

from .kinds import COLUMNS, HEADER_ROWS, REINDEXED_PER_SIDE
from .timestamps import fmt_span


def scan_edgelist(path, kind):
    """Walk a timestamped edge list, return a dict of stats."""
    src_nodes, dst_nodes = set(), set()
    n_edges = 0
    t_min, t_max = float("inf"), float("-inf")
    n_feats = 0
    i_src, i_dst, i_ts = COLUMNS[kind]

    with open(path, newline="") as fh:
        if kind == "snap_txt":
            for line in fh:
                parts = line.split()
                if len(parts) < 3:
                    continue
                src_nodes.add(parts[i_src])
                dst_nodes.add(parts[i_dst])
                ts = float(parts[i_ts])
                t_min = min(t_min, ts)
                t_max = max(t_max, ts)
                n_edges += 1
        else:
            reader = csv.reader(fh)
            for _ in range(HEADER_ROWS[kind]):
                next(reader)
            for row in reader:
                src_nodes.add(row[i_src])
                dst_nodes.add(row[i_dst])
                ts = float(row[i_ts])
                t_min = min(t_min, ts)
                t_max = max(t_max, ts)
                n_edges += 1
                if n_edges == 1 and kind == "jodie":
                    n_feats = max(0, len(row) - 4)

    bipartite = kind in REINDEXED_PER_SIDE
    n_nodes = (
        len(src_nodes) + len(dst_nodes) if bipartite else len(src_nodes | dst_nodes)
    )

    return {
        "interactions": n_edges,
        "nodes": n_nodes,
        "nodes_detail": f"{len(src_nodes)} + {len(dst_nodes)} (bipartite)"
        if bipartite
        else f"{n_nodes} (unipartite)",
        "span": fmt_span(t_min, t_max),
        "features": n_feats,
        "bytes": os.path.getsize(path),
    }


def scan_hypergraph(directory, stem):
    """Walk a timestamped-simplex dataset (Benson format)."""
    nverts_path = directory / f"{stem}-nverts.txt"
    times_path = directory / f"{stem}-times.txt"
    simplices_path = directory / f"{stem}-simplices.txt"

    sizes = [int(l) for l in open(nverts_path) if l.strip()]
    times = [int(l) for l in open(times_path) if l.strip()]
    nodes = {l.strip() for l in open(simplices_path) if l.strip()}

    total_bytes = sum(
        os.path.getsize(p) for p in (nverts_path, times_path, simplices_path)
    )

    return {
        "interactions": len(sizes),
        "nodes": len(nodes),
        "nodes_detail": f"{len(nodes)} (hypergraph)",
        "span": fmt_span(min(times), max(times)),
        "simplex_size": f"mean {sum(sizes) / len(sizes):.2f}, max {max(sizes)}",
        "bytes": total_bytes,
    }
