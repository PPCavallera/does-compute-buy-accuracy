import os
import platform
import subprocess
import sys
from datetime import datetime, timezone

RUNS = "runs"

SUPPRESS_ENV = "TPRED_NO_REPORT"

_SAFE = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"


def suppressed():
    """True when the caller is a harness replay and must leave no file."""
    return bool(os.environ.get(SUPPRESS_ENV))


def slugify(parts, limit=60):
    """A filename fragment out of datasets, models and flags.

    Truncated rather than hashed: a human has to recognize the run in a
    directory listing, and `panel-tgbl-wiki-filtered` does that where a digest
    does not. Collisions are handled by the timestamp, which is per second and
    precedes the slug.

    TRUNCATION DROPS THE TAIL, SO THE CALLER MUST ORDER PARTS BY HOW MUCH THEY
    DISTINGUISH THE RUN. This bit once: a five-model list placed ahead of the
    flags pushed `filtered` past the limit, and two runs whose columns meant
    different things got names that differed in nothing.
    """
    raw = "-".join(str(p) for p in parts if p)
    kept = "".join(ch if ch in _SAFE else "-" for ch in raw)
    while "--" in kept:
        kept = kept.replace("--", "-")
    return kept.strip("-")[:limit] or "run"


def run_path(kind, parts=(), now=None, runs=RUNS):
    """runs/<YYYYmmdd-HHMMSS>-<kind>-<slug>.txt. Creates nothing.

    The timestamp leads so that a listing sorts chronologically, which is the
    order a reader wants when two runs of the same shape differ by a fix made
    between them.

    IT USED TO mkdir HERE, AND THAT WAS WRONG ONCE SUPPRESSION EXISTED: this
    function is called inline to build Report's argument, so a suppressed run
    would still have left an empty runs/ behind. Creating the directory belongs
    to whatever actually opens a file, which is Report.__enter__.
    """
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    return os.path.join(runs, f"{stamp}-{slugify([kind, *parts])}.txt")


def _git(args):
    """A git field, or None. Never raises: provenance must not break a run."""
    try:
        out = subprocess.run(
            ["git", *args],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None


def provenance(extra=None):
    """The header block, as a list of lines.

    THE DIRTY FLAG IS NOT DECORATION. A result produced on an uncommitted tree
    is not attributable to a commit, and that is precisely the state a working
    session is in most of the time. Printing the commit alone would assert
    something false; `+dirty` is what makes the line honest.
    """
    commit = _git(["rev-parse", "--short", "HEAD"])
    if commit is not None and _git(["status", "--porcelain"]):
        commit += "+dirty"

    argv = getattr(sys, "orig_argv", None) or sys.argv

    lines = [
        "# run provenance",
        f"#   date      {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"#   commit    {commit or 'unknown (not a git checkout?)'}",
        f"#   command   {' '.join(argv)}",
        f"#   python    {platform.python_version()} ({sys.executable})",
        f"#   platform  {platform.platform()}",
    ]
    for key, value in (extra or {}).items():
        lines.append(f"#   {key:<9} {value}")
    lines.append("")
    return lines


class Report:
    """The file a run writes as it goes.

    FLUSHED AFTER EVERY BLOCK, NOT AT THE END. A full panel pass is about an
    hour with the GPU; buffering it would mean that a crash on the seventh
    dataset destroys the six that already succeeded -- the exact failure the
    file exists to prevent. Line buffering plus an explicit flush costs
    nothing at this volume and makes a partial run readable while it runs.

    Context manager, so that the notice naming the file is printed once, on
    STDERR, after the file has actually been written and closed.

    A NO-OP UNDER SUPPRESS_ENV, and silently so. The two entry points keep
    their `with report:` unchanged; nothing is created, nothing is written and
    nothing is announced. Silence is the correct behaviour here because the
    only caller that suppresses is the verification harness replaying a frozen
    command, and a line on stderr saying "no report written" would be noise in
    front of a PASS/FAIL table.
    """

    def __init__(self, path, extra=None, stream=None):
        self.path = path
        self._extra = extra
        self._stream = stream if stream is not None else sys.stderr
        self._fh = None
        self.off = suppressed()

    def __enter__(self):
        if self.off:
            return self
        parent = os.path.dirname(self.path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._fh = open(self.path, "w", encoding="utf-8")
        self.write("\n".join(provenance(self._extra)))
        return self

    def write(self, text):
        """One block. Mirrors what the caller is printing on stdout."""
        if self.off:
            return
        if self._fh is None:
            raise RuntimeError("Report used outside its context manager")
        self._fh.write(text)
        if not text.endswith("\n"):
            self._fh.write("\n")
        self._fh.flush()

    def __exit__(self, exc_type, exc, tb):
        if self.off:
            return False
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        print(f"report written to {self.path}", file=self._stream)
        return False
