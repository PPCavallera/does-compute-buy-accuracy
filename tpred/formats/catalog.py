from dataclasses import dataclass
from pathlib import Path

from .kinds import sniff_csv_kind


@dataclass(frozen=True)
class DatasetRef:
    """A dataset present on disk, not yet read."""

    name: str
    family: str
    kind: str
    path: Path
    stem: str | None = None

    @property
    def hypergraph(self):
        return self.kind == "hyper"


def discover(data_dir):
    """Return the list of DatasetRef present, in display order."""
    datasets = []

    for path in sorted((data_dir / "ctdg").glob("*.csv")):
        datasets.append(
            DatasetRef(path.stem, "CTDG bipartite (JODIE)", "jodie", path)
        )

    for path in sorted((data_dir / "tgb").glob("*_edgelist_*.csv")):
        datasets.append(
            DatasetRef(
                path.stem.split("_")[0], "CTDG (TGB)", sniff_csv_kind(path), path
            )
        )

    for path in sorted((data_dir / "snap").glob("*")):
        if path.suffix not in (".txt", ".csv"):
            continue
        kind = "snap_csv" if path.suffix == ".csv" else "snap_txt"
        datasets.append(DatasetRef(path.stem, "edge list (SNAP)", kind, path))

    ho_dir = data_dir / "higher-order"
    if ho_dir.is_dir():
        for sub in sorted(p for p in ho_dir.iterdir() if p.is_dir()):
            datasets.append(
                DatasetRef(
                    sub.name, "timestamped simplices", "hyper", sub, stem=sub.name
                )
            )

    return datasets
