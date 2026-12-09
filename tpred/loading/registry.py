from dataclasses import dataclass
from pathlib import Path

DAY = 86400.0
YEAR = 365.25 * DAY


@dataclass(frozen=True)
class Dataset:
    """Reference description of a dataset. All of it is checkable at load."""

    name: str
    path: str
    kind: str
    divisor: float
    n: int
    n_users: int
    span_ref: float
    m_ref: int
    has_state_label: bool = False

    @property
    def bipartite(self):
        return self.n_users != self.n

    @property
    def hypergraph(self):
        return self.kind == "hyper"

    def resolve(self, data_dir=Path("data")):
        return Path(data_dir) / self.path


REGISTRY = {
    d.name: d
    for d in [
        Dataset("email-Enron", "higher-order/email-Enron", "hyper",
                1000.0, 143, 143, 3.6 * YEAR, 28867),
        Dataset("contact-high-school", "higher-order/contact-high-school", "hyper",
                1.0, 327, 327, 4.2 * DAY, 189928),
        Dataset("email-Eu-core", "snap/email-Eu-core-temporal.txt", "snap_txt",
                1.0, 986, 986, 2.2 * YEAR, 332334),
        Dataset("CollegeMsg", "snap/CollegeMsg.txt", "snap_txt",
                1.0, 1899, 1899, 194 * DAY, 59835),
        Dataset("lastfm", "ctdg/lastfm.csv", "jodie",
                1.0, 1980, 980, 4.3 * YEAR, 1293103),
        Dataset("bitcoinotc", "snap/soc-sign-bitcoinotc.csv", "snap_csv",
                1.0, 5881, 5881, 5.2 * YEAR, 35592),
        Dataset("mooc", "ctdg/mooc.csv", "jodie",
                1.0, 7144, 7047, 30 * DAY, 411749, has_state_label=True),
        Dataset("tgbl-wiki", "tgb/tgbl-wiki_edgelist_v2.csv", "jodie",
                1.0, 9227, 8227, 31 * DAY, 157474, has_state_label=True),
    ]
}

ORDER = sorted(REGISTRY, key=lambda name: REGISTRY[name].n)
