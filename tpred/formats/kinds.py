import csv

COLUMNS = {
    "jodie": (0, 1, 2),
    "tgb_native": (1, 2, 0),
    "snap_csv": (0, 1, 3),
    "snap_txt": (0, 1, 2),
}

HEADER_ROWS = {"jodie": 1, "tgb_native": 1, "snap_csv": 0, "snap_txt": 0}

REINDEXED_PER_SIDE = {"jodie"}


def sniff_csv_kind(path):
    """Tell apart the two column layouts of the CSVs that carry a header.

    TGB mixes two formats: tgbl-wiki follows the JODIE layout
    (user_id,item_id,timestamp,...) whereas tgbl-review uses
    ts,source,target,weight. Reading one with the other's parser yields
    silently wrong stats, hence the sniffing on the header.
    """
    with open(path, newline="") as fh:
        header = next(csv.reader(fh))
    lowered = [c.strip().lower() for c in header]
    if lowered[:3] == ["user_id", "item_id", "timestamp"]:
        return "jodie"
    if lowered[:3] == ["ts", "source", "target"]:
        return "tgb_native"
    raise ValueError(f"unrecognized CSV header in {path.name}: {header}")
