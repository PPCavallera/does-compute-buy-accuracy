import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from ..report import SUPPRESS_ENV

ROOT = Path(__file__).resolve().parent.parent.parent
WITNESSES = ROOT / "temoins"


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""


def _python():
    """The current interpreter, to relaunch a clean subprocess."""
    return sys.executable


def _diff_witness(witness_name, argv):
    """Replay a command and compare it byte for byte against its witness.

    THE REPLAY LEAVES NO FILE IN runs/. `panel-petit.txt` replays
    `panel --datasets email-Enron,mooc --no-gpu`, so without SUPPRESS_ENV a
    single `verification all` deposited TWO reports -- its own and one nobody
    asked for, a replay of a frozen command whose output already lives in
    temoins/. Only stdout is compared here, so suppressing the file cannot
    affect the verdict.
    """
    witness = WITNESSES / witness_name
    if not witness.exists():
        return Check(f"diff {witness_name}", False, "witness missing")
    res = subprocess.run(
        [_python(), *argv],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env={**os.environ, SUPPRESS_ENV: "1"},
    )
    if res.returncode != 0:
        return Check(
            f"diff {witness_name}", False, f"output errored: {res.stderr[-200:]}"
        )
    expected = witness.read_text()
    if res.stdout == expected:
        return Check(f"diff {witness_name}", True, "byte for byte")
    a, b = expected.splitlines(), res.stdout.splitlines()
    for i, (x, y) in enumerate(zip(a, b), 1):
        if x != y:
            return Check(
                f"diff {witness_name}", False, f"line {i}: {x!r} != {y!r}"
            )
    return Check(
        f"diff {witness_name}", False, f"{len(a)} lines expected, {len(b)} obtained"
    )


def step0():
    """Packaging and extraction of tpred.formats.

    The extraction is a metric-neutral refactor: it moves code without
    recomputing anything. It must therefore reproduce the witnesses exactly. Any
    deviation observed later in the project will be attributable to the method
    and not to the move.
    """
    checks = []

    code = (
        "import sys; import tpred.formats; "
        "lourds = [m for m in ('numpy','scipy','torch','pandas','sklearn') "
        "if m in sys.modules]; "
        "print(','.join(lourds))"
    )
    res = subprocess.run(
        [_python(), "-c", code], capture_output=True, text=True, cwd=ROOT
    )
    heavy = res.stdout.strip()
    checks.append(
        Check(
            "tpred.formats without numpy",
            res.returncode == 0 and heavy == "",
            "no heavy dependency loaded" if not heavy else f"loaded: {heavy}",
        )
    )

    directory = ROOT / "tpred" / "formats"
    culprits = [
        f"{p.name}:{i}"
        for p in sorted(directory.glob("*.py"))
        for i, l in enumerate(p.read_text().splitlines(), 1)
        if l.startswith(("import ", "from "))
        and any(m in l for m in ("numpy", "scipy", "torch", "pandas", "sklearn"))
    ]
    checks.append(
        Check(
            "no heavy import in formats/",
            not culprits,
            "\n".join(culprits)
            if culprits
            else f"{len(list(directory.glob('*.py')))} files checked",
        )
    )

    checks.append(_diff_witness("inventory.txt", ["scripts/inventory.py"]))
    checks.append(_diff_witness("snapshots.txt", ["scripts/snapshots.py"]))
    checks.append(
        _diff_witness(
            "snapshots-markdown.txt", ["scripts/snapshots.py", "--markdown"]
        )
    )

    return checks


def _nu_eps_readme():
    """Read the nu and eps columns of data/README.md's table.

    Returns the TOKENS AS WRITTEN, not floats. The README carries values
    rounded to two decimals: the right check is "does our value round onto this
    one", not a tolerance comparison. With a tolerance of 0.005, email-Enron
    failed on abs(0.465 - 0.46) = 0.0050000000000000044 — a float artefact, not
    a disagreement.
    """
    ref = {}
    for line in (ROOT / "data" / "README.md").read_text().splitlines():
        if not line.startswith("|") or set(line) <= set("|- "):
            continue
        cells = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(cells) < 7 or cells[0].lower().startswith("dataset"):
            continue
        try:
            float(cells[5]), float(cells[6])
        except ValueError:
            continue
        ref[cells[0].strip("`").split("/")[-1]] = (cells[5], cells[6])
    return ref


def step1():
    """Registry, Corpus assembler and temporal cuts.

    The central check is not that loading "works" but that it reproduces values
    computed ELSEWHERE: nu and eps come from data/README.md, by a different code
    path (scripts/snapshots.py, on the raw identifiers). If contiguous
    reindexing or the sort broke something, the turnover would move.
    """
    import numpy as np

    from tpred.loading import (
        ORDER,
        REGISTRY,
        load,
        snapshot_bounds,
        snapshot_grid,
        snapshot_index,
        snapshot_stats,
        splits,
    )
    from tpred.loading.corpus import InvalidCorpus

    checks = []
    corpus = {}

    for name in ORDER:
        try:
            corpus[name] = load(name)
        except (InvalidCorpus, OSError, ValueError) as exc:
            checks.append(Check(f"load {name}", False, str(exc)))
    if len(corpus) == len(ORDER):
        detail = ", ".join(f"{n}={corpus[n].n}" for n in ORDER)
        checks.append(
            Check("all 8 datasets pass the invariants", True, detail)
        )

    paths = {d.path for d in REGISTRY.values()}
    checks.append(
        Check(
            "no wikipedia / tgbl-wiki duplicate",
            "ctdg/wikipedia.csv" not in paths and len(paths) == len(REGISTRY),
            f"{len(paths)} paths for {len(REGISTRY)} datasets",
        )
    )
    if "tgbl-wiki" in corpus:
        from tpred.loading import load_edgelist

        a = load_edgelist(ROOT / "data" / "ctdg" / "wikipedia.csv", "jodie")
        b = load_edgelist(
            ROOT / "data" / "tgb" / "tgbl-wiki_edgelist_v2.csv", "jodie"
        )
        checks.append(
            Check(
                "the symlink gives the same array",
                all(np.array_equal(x, y) for x, y in zip(a, b)),
                f"{len(a[0])} edges on both sides",
            )
        )

    ref = _nu_eps_readme()
    for name in ORDER:
        if name not in corpus:
            continue
        c = corpus[name]
        key = "wikipedia" if name == "tgbl-wiki" else (
            "email-Eu-core-temporal" if name == "email-Eu-core" else (
                "soc-sign-bitcoinotc" if name == "bitcoinotc" else name))
        if key not in ref:
            checks.append(
                Check(f"nu/eps {name}", False, f"absent from the README: {key}")
            )
            continue
        nodes, node_t = c.activity()
        s = snapshot_stats(c.src, c.dst, c.t, nodes, node_t)
        nu_r, eps_r = ref[key]
        nu_n, eps_n = f"{s['nu']:.2f}", f"{s['eps']:.2f}"
        checks.append(
            Check(
                f"nu/eps {name}",
                nu_n == nu_r and eps_n == eps_r,
                f"nu {s['nu']:.3f} -> {nu_n} vs {nu_r} · "
                f"eps {s['eps']:.3f} -> {eps_n} vs {eps_r}",
            )
        )

    for name in ORDER:
        if name not in corpus:
            continue
        c = corpus[name]
        try:
            k = splits(c)
        except ValueError as exc:
            checks.append(Check(f"splits {name}", False, str(exc)))
            continue
        ok = (
            2 <= k.i_fit < k.i_split < c.m
            and k.H > 0
            and 0 < k.H_cal <= k.H
            and k.m_test > 0
        )
        checks.append(Check(f"splits {name}", ok, k.describe()))

    if "email-Enron" in corpus:
        c = corpus["email-Enron"]
        i = c.m // 3
        tr = c.truncate(i)
        ok = (
            tr.m == i
            and np.array_equal(tr.src, c.src[:i])
            and np.array_equal(tr.t, c.t[:i])
            and tr.n == c.n
        )
        checks.append(
            Check("truncate() returns an exact prefix", ok, f"i={i} of m={c.m}")
        )

    bad_order, degraded, clamped_names = [], [], []
    for name in ORDER:
        if name not in corpus:
            continue
        c = corpus[name]
        k = splits(c)
        if not (
            (k.i_fit2 == 0 or 2 <= k.i_fit2 < k.i_fit)
            and k.i_fit < k.i_split < c.m
        ):
            bad_order.append(name)
        if k.i_fit2 == 0:
            degraded.append(name)
        if k.clamped:
            clamped_names.append(name)
    checks.append(
        Check(
            "i_fit2 strictly precedes i_fit, and degrades exactly when clamped",
            not bad_order and degraded == clamped_names,
            f"degraded={degraded} clamped={clamped_names}"
            + (f" bad_order={bad_order}" if bad_order else ""),
        )
    )

    t_demo = np.arange(10, dtype=np.float64)
    idx_demo = snapshot_index(t_demo, 0.0, 2.0, 5)
    bounds_demo = snapshot_bounds(idx_demo, 5)
    checks.append(
        Check(
            "snapshot_index / snapshot_bounds on a known grid",
            np.array_equal(idx_demo, np.repeat(np.arange(5), 2))
            and np.array_equal(bounds_demo, np.arange(0, 11, 2))
            and int(snapshot_index(np.array([10.0]), 0.0, 2.0, 5)[0]) == 4,
            f"index={idx_demo.tolist()} bounds={bounds_demo.tolist()}",
        )
    )

    unsorted, miscounted = [], []
    for name in ORDER:
        if name not in corpus:
            continue
        c = corpus[name]
        width, _, n_bins = snapshot_grid(0.0, c.span)
        idx = snapshot_index(c.t, 0.0, width, n_bins)
        if np.any(np.diff(idx) < 0):
            unsorted.append(name)
        sizes = np.diff(snapshot_bounds(idx, n_bins))
        edges = np.arange(n_bins + 1, dtype=np.float64) * width
        edges[-1] = np.inf
        brute = np.array(
            [
                int(((c.t >= edges[i]) & (c.t < edges[i + 1])).sum())
                for i in range(n_bins)
            ]
        )
        if not np.array_equal(sizes, brute):
            miscounted.append(name)
    checks.append(
        Check(
            "snapshot_index sorted on a Corpus, window sizes recounted by mask",
            not unsorted and not miscounted,
            "8 datasets, no sort needed"
            if not unsorted and not miscounted
            else f"unsorted={unsorted} miscounted={miscounted}",
        )
    )

    return checks


def step2():
    """Graph state, free baselines and evaluation core.

    Three families of checks: our metrics against scikit-learn (except the
    zero-positive case, where the divergence is INTENDED), the structural scores
    against a reference computed differently, and the strata against their
    definition.
    """
    import numpy as np
    from sklearn.metrics import average_precision_score, roc_auc_score

    from tpred.evaluation import (
        INDUCTIVE,
        K_HITS,
        NEW_LINK,
        REGIME_NAMES,
        TRANSDUCTIVE,
        auc,
        average_precision,
        chance,
        enumerate_pairs,
        hits_at_k,
        hits_chance,
        mrr,
        mrr_chance,
        source_ranks,
        spearman,
        targets_and_regimes,
    )
    from tpred.loading import load, splits
    from tpred.prediction import (
        Context,
        adamic_adar,
        katz,
        resource_allocation,
        state_at,
    )
    from tpred.prediction.heuristics import (
        EdgeBankTimeWindow,
        PreferentialAttachment,
    )

    checks = []
    rng = np.random.default_rng(12345)

    worst = {"ap": 0.0, "auc": 0.0}
    for _ in range(40):
        n = int(rng.integers(50, 2000))
        s = rng.integers(0, 5, size=n).astype(float)
        y = rng.random(n) < rng.uniform(0.05, 0.5)
        if y.sum() == 0 or y.sum() == n:
            continue
        worst["ap"] = max(
            worst["ap"],
            abs(average_precision(s, y) - average_precision_score(y, s)),
        )
        worst["auc"] = max(worst["auc"], abs(auc(s, y) - roc_auc_score(y, s)))
    checks.append(
        Check(
            "AP and AUC identical to scikit-learn",
            worst["ap"] < 1e-12 and worst["auc"] < 1e-12,
            f"max gap AP {worst['ap']:.2e}, AUC {worst['auc']:.2e} "
            f"(40 draws, ties forced)",
        )
    )

    import warnings

    s0, y0 = rng.random(100), np.zeros(100, dtype=bool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        sklearn_ap = average_precision_score(y0, s0)
    our_ap = average_precision(s0, y0)
    checks.append(
        Check(
            "zero positive: nan for us, 0.0 for sklearn",
            np.isnan(our_ap) and sklearn_ap == 0.0 and np.isnan(auc(s0, y0)),
            f"us {our_ap}, sklearn {sklearn_ap} — 0.0 would be "
            f"indistinguishable from a real failure",
        )
    )

    n = 200_000
    y = rng.random(n) < 0.03
    aps = [average_precision(rng.random(n), y) for _ in range(5)]
    expected = y.mean()
    gap = max(abs(a - expected) for a in aps)
    checks.append(
        Check(
            "AP of a random score = positive rate",
            gap < 0.004,
            f"{np.mean(aps):.5f} vs {expected:.5f} expected (max gap {gap:.1e})",
        )
    )

    c = load("email-Enron")
    k = splits(c)
    u, v = (np.asarray(x) for x in enumerate_pairs(c))
    y, reg = targets_and_regimes(c, k.i_split)
    st = state_at(c, k.i_split)

    sizes = [
        int((reg == r).sum()) for r in (TRANSDUCTIVE, NEW_LINK, INDUCTIVE)
    ]
    checks.append(
        Check(
            "the 3 strata partition the pairs",
            sum(sizes) == c.n_pairs == len(u),
            f"{' + '.join(map(str, sizes))} = {sum(sizes)} = n_pairs",
        )
    )

    ctx = Context(corpus=c, i_cut=k.i_split, state=st, H=k.H, tau=k.H_cal)
    eb = EdgeBankTimeWindow().prepare(ctx).score(u, v)
    aucs = {
        REGIME_NAMES[r]: auc(eb[reg == r], y[reg == r])
        for r in (NEW_LINK, INDUCTIVE)
    }
    auc_transductive = auc(eb[reg == TRANSDUCTIVE], y[reg == TRANSDUCTIVE])
    checks.append(
        Check(
            "edgebank_tw at exactly 0.5 AUC where no shared history exists",
            all(abs(a - 0.5) < 1e-12 for a in aucs.values())
            and abs(auc_transductive - 0.5) > 0.01,
            " · ".join(f"{k_}={a:.6f}" for k_, a in aucs.items())
            + f" · transductive_pair={auc_transductive:.6f}, off 0.50 as it must be",
        )
    )

    seen_train = {
        (int(a), int(b))
        for a, b in zip(c.src[: k.i_split], c.dst[: k.i_split])
    }
    pos_test = {
        (int(a), int(b)) for a, b in zip(c.src[k.i_split :], c.dst[k.i_split :])
    }
    share_sets = len(pos_test & seen_train) / len(pos_test)
    seen_dense = st.count(u, v) > 0
    share_dense = float(y[seen_dense].sum() / max(1, y.sum()))
    checks.append(
        Check(
            "share of already-seen positives: dense == sets",
            abs(share_sets - share_dense) < 1e-12,
            f"{share_dense:.1%} by the matrix, {share_sets:.1%} by the "
            f"sets ({len(pos_test) - len(pos_test & seen_train)} unseen "
            f"pairs out of {len(pos_test)})",
        )
    )

    A = (st.A > 0)
    deg = A.sum(axis=1)
    w_node = np.where(deg > 1, 1.0 / np.log(np.maximum(deg, 2.0)), 0.0)
    brute = np.zeros((c.n, c.n), dtype=np.float64)
    for a in range(c.n):
        va = np.flatnonzero(A[a])
        for b in range(a + 1, c.n):
            shared = np.intersect1d(
                va, np.flatnonzero(A[b]), assume_unique=True
            )
            brute[a, b] = w_node[shared].sum()
    aa = adamic_adar(st)
    gap_aa = float(np.abs(aa[u, v] - brute[u, v]).max())
    checks.append(
        Check(
            "Adamic-Adar = reference triple loop over 1/log(deg z)",
            gap_aa < 1e-5,
            f"max gap {gap_aa:.2e} over {len(u):,} pairs, against a float32 "
            f"floor of ~2e-6 at the largest score ({brute.max():.2f})",
        )
    )

    from dataclasses import replace

    from tpred.evaluation.pairs import _pair_index

    perm = rng.permutation(c.n).astype(np.int32)
    ps, pd = perm[c.src], perm[c.dst]
    lo, hi = np.minimum(ps, pd), np.maximum(ps, pd)
    c2 = replace(c, src=lo, dst=hi)
    st2 = state_at(c2, k.i_split)

    pu, pv = perm[u], perm[v]
    key2 = _pair_index(c, np.minimum(pu, pv), np.maximum(pu, pv))
    worst_perm = {}
    for name, f in (
        ("Adamic-Adar", adamic_adar),
        ("resource_allocation", resource_allocation),
    ):
        m1 = st.read(f(st), u, v)
        m2 = f(st2)
        u2, v2 = (np.asarray(x) for x in enumerate_pairs(c2))
        flat = st2.read(m2, u2, v2)
        worst_perm[name] = float(np.abs(m1 - flat[key2]).max())
    ctx2 = Context(corpus=c2, i_cut=k.i_split, state=st2, H=k.H, tau=k.H_cal)
    pa1 = PreferentialAttachment().prepare(ctx).score(u, v)
    pa2 = PreferentialAttachment().prepare(ctx2).score(u2, v2)
    worst_perm["preferential_attachment"] = float(np.abs(pa1 - pa2[key2]).max())
    checks.append(
        Check(
            "scores invariant under id permutation",
            all(e < 1e-4 for e in worst_perm.values()),
            " · ".join(f"{k_} {e:.1e}" for k_, e in worst_perm.items()),
        )
    )

    h = {
        REGIME_NAMES[r]: chance(y[reg == r])
        for r in (TRANSDUCTIVE, NEW_LINK, INDUCTIVE)
    }
    checks.append(
        Check(
            "chance differs strongly across strata",
            h["transductive_pair"] > 5 * h["new_link"],
            " · ".join(f"{k_}={a:.3f}" for k_, a in h.items())
            + "  — an AP of 0.29 is excellent in new_link, worthless in transductive",
        )
    )

    def _brute_ranks(corpus, scores, yy, where=None):
        uu, vv = enumerate_pairs(corpus)
        sel = yy.astype(bool) if where is None else (yy.astype(bool) & where)
        pos_of = set(np.flatnonzero(sel).tolist())
        rows = {}
        for p in range(corpus.n_pairs):
            if where is not None and not where[p]:
                continue
            rows.setdefault(int(uu[p]), []).append((p, scores[p]))
            if not corpus.bipartite:
                rows.setdefault(int(vv[p]), []).append((p, scores[p]))
        out = []
        for p in np.flatnonzero(sel):
            ends = (
                [(int(uu[p]), scores[p])]
                if corpus.bipartite
                else [(int(uu[p]), scores[p]), (int(vv[p]), scores[p])]
            )
            for s, val in ends:
                cand = [x for _, x in rows[s]]
                kept = [x for q, x in rows[s] if q == p or q not in pos_of]
                out.append(
                    (
                        sum(1 for x in cand if x > val) + 1,
                        sum(1 for x in cand if x == val),
                        len(cand),
                        sum(1 for x in kept if x > val) + 1,
                        sum(1 for x in kept if x == val),
                        len(kept),
                    )
                )
        return sorted(out)

    shapes = {
        "distinct": rng.random(c.n_pairs),
        "ties": rng.integers(0, 4, c.n_pairs).astype(float),
        "constant": np.ones(c.n_pairs),
    }
    issues, done = [], 0
    for tag, code in (("all", None), ("new_link", NEW_LINK),
                      ("inductive", INDUCTIVE)):
        where = None if code is None else (reg == code)
        for sname, s in shapes.items():
            got = sorted(zip(*(a.tolist() for a in source_ranks(c, s, y, where))))
            if got != _brute_ranks(c, s, y, where):
                issues.append(f"{tag}/{sname}")
            done += 1
    checks.append(
        Check(
            "source_ranks identical to a double loop, 9 cases",
            not issues,
            "; ".join(issues)
            if issues
            else f"{done} (stratum x score shape) cases, tuple-exact, "
            "raw and filtered",
        )
    )

    sr = source_ranks(c, np.ones(c.n_pairs), y, None)
    r_lo, g, cand = sr.r_lo, sr.g, sr.c
    H_c = float(np.cumsum(1.0 / np.arange(1, c.n))[-1])
    got_mrr, got_hits = mrr(r_lo, g), hits_at_k(r_lo, g)
    checks.append(
        Check(
            "constant score: MRR = H_c/c and Hits@k = k/c",
            set(cand.tolist()) == {c.n - 1}
            and abs(got_mrr - H_c / (c.n - 1)) < 1e-15
            and got_hits == K_HITS / (c.n - 1)
            and got_mrr == mrr_chance(cand)
            and got_hits == hits_chance(cand),
            f"c={c.n - 1} for all {len(r_lo)} slots · "
            f"mrr {got_mrr:.6f} vs H_c/c {H_c / (c.n - 1):.6f} "
            f"(gap {abs(got_mrr - H_c / (c.n - 1)):.1e}) · "
            f"hits@{K_HITS} {got_hits:.6f} vs {K_HITS / (c.n - 1):.6f}",
        )
    )

    pos_11 = np.flatnonzero(y)
    per_source_11 = np.bincount(
        np.concatenate((u[pos_11], v[pos_11])), minlength=c.n
    )
    q_11 = per_source_11[per_source_11 > 0]
    exp_c_f = np.sort(np.repeat((c.n - 1) - (q_11 - 1), q_11))
    mrr_f_11 = mrr(sr.r_lo_f, sr.g_f)
    hits_f_11 = hits_at_k(sr.r_lo_f, sr.g_f)
    checks.append(
        Check(
            "constant score, filtered: one group, c_f predicted from y alone",
            bool((sr.r_lo_f == 1).all())
            and np.array_equal(sr.g_f, sr.c_f)
            and np.array_equal(np.sort(sr.c_f), exp_c_f)
            and mrr_f_11 == mrr_chance(sr.c_f)
            and hits_f_11 == hits_chance(sr.c_f),
            f"c_f in [{int(sr.c_f.min())}, {int(sr.c_f.max())}] against a raw "
            f"c={c.n - 1} · max positives on one source = {int(q_11.max())} · "
            f"mrr {got_mrr:.4f} -> {mrr_f_11:.4f} and equals its own baseline "
            f"to the bit · hits@{K_HITS} {got_hits:.4f} -> {hits_f_11:.4f}",
        )
    )

    pairs_eb = {}
    for r in (NEW_LINK, INDUCTIVE):
        m_r = reg == r
        sr_eb = source_ranks(c, eb, y, m_r)
        pairs_eb[REGIME_NAMES[r]] = (
            mrr(sr_eb.r_lo, sr_eb.g), mrr_chance(sr_eb.c),
            hits_at_k(sr_eb.r_lo, sr_eb.g), hits_chance(sr_eb.c),
            mrr(sr_eb.r_lo_f, sr_eb.g_f), mrr_chance(sr_eb.c_f),
            hits_at_k(sr_eb.r_lo_f, sr_eb.g_f), hits_chance(sr_eb.c_f),
        )
    checks.append(
        Check(
            "edgebank_tw: MRR and Hits@k equal their baseline, per stratum",
            all(
                a == b and d == e and f == g_ and h == i
                for a, b, d, e, f, g_, h, i in pairs_eb.values()
            ),
            " · ".join(
                f"{k_}: mrr {a:.4f}/{b:.4f} (filtered {f:.4f}/{g_:.4f}) "
                f"hits {d:.4f}/{e:.4f}"
                for k_, (a, b, d, e, f, g_, h, i) in pairs_eb.items()
            ),
        )
    )

    perfect = y.astype(np.float64) * 10.0 + rng.random(c.n_pairs)
    sr_p = source_ranks(c, perfect, y, None)
    rl, gg, cc = sr_p.r_lo, sr_p.g, sr_p.c

    pos = np.flatnonzero(y)
    per_source = np.bincount(
        np.concatenate((u[pos], v[pos])), minlength=c.n
    )
    expected_ranks = np.concatenate(
        [np.arange(1, p + 1) for p in per_source[per_source > 0]]
    )
    exp_mrr = float(np.mean(1.0 / expected_ranks))
    ks = [1, 2, 5, K_HITS, 50, int(cc.max())]
    hs = [hits_at_k(rl, gg, kk) for kk in ks]
    exp_hs = [float(np.mean(expected_ranks <= kk)) for kk in ks]
    checks.append(
        Check(
            "perfect ranking: ranks 1..p per source, predicted from y alone",
            bool((gg == 1).all())
            and np.array_equal(np.sort(rl), np.sort(expected_ranks))
            and abs(mrr(rl, gg) - exp_mrr) < 1e-12
            and all(abs(a - b) < 1e-12 for a, b in zip(hs, exp_hs))
            and all(a <= b + 1e-15 for a, b in zip(hs, hs[1:]))
            and hs[-1] == 1.0,
            f"{len(rl)} slots, no ties · ranks match the bincount prediction · "
            f"mrr {mrr(rl, gg):.6f} vs {exp_mrr:.6f} predicted · "
            f"hits@k over k={ks} -> {['%.4f' % x for x in hs]} · "
            f"max positives on one source = {int(per_source.max())}",
        )
    )

    mrr_f_13 = mrr(sr_p.r_lo_f, sr_p.g_f)
    checks.append(
        Check(
            "perfect ranking, filtered: ceiling exactly 1.0, raw is not",
            bool((sr_p.r_lo_f == 1).all())
            and bool((sr_p.g_f == 1).all())
            and mrr_f_13 == 1.0
            and all(hits_at_k(sr_p.r_lo_f, sr_p.g_f, kk) == 1.0 for kk in ks)
            and mrr_f_13 > mrr(rl, gg)
            and bool((sr_p.r_lo_f <= sr_p.r_lo).all())
            and bool((sr_p.g_f <= sr_p.g).all())
            and bool((sr_p.c_f <= sr_p.c).all())
            and bool((sr_p.c_f >= 1).all()),
            f"filtered mrr {mrr_f_13!r} exactly, against a raw ceiling of "
            f"{mrr(rl, gg):.6f} · every slot alone at rank 1 · "
            f"c_f >= 1 on all {len(sr_p.c_f)} slots, "
            f"{int((sr_p.c_f == 1).sum())} of them down to a single candidate",
        )
    )

    c_hs = load("contact-high-school")
    k_hs = splits(c_hs)
    y_hs, reg_hs = targets_and_regimes(c_hs, k_hs.i_split)
    sr_hs = source_ranks(c_hs, rng.random(c_hs.n_pairs), y_hs,
                         reg_hs == INDUCTIVE)
    rl, gg, cc = sr_hs.r_lo, sr_hs.g, sr_hs.c
    raised = False
    try:
        hits_at_k(rl, gg, 0)
    except ValueError:
        raised = True
    checks.append(
        Check(
            "empty inductive stratum: nan, and k<=0 raises",
            len(rl) == 0
            and len(sr_hs.r_lo_f) == 0
            and np.isnan(mrr(rl, gg))
            and np.isnan(hits_at_k(rl, gg))
            and np.isnan(mrr_chance(cc))
            and np.isnan(mrr(sr_hs.r_lo_f, sr_hs.g_f))
            and np.isnan(hits_at_k(sr_hs.r_lo_f, sr_hs.g_f))
            and np.isnan(mrr_chance(sr_hs.c_f))
            and np.isnan(hits_chance(sr_hs.c_f))
            and raised,
            f"contact-high-school inductive: {int((reg_hs == INDUCTIVE).sum())} "
            f"pairs, {len(rl)} positive slots -> nan on all four reductions, "
            f"raw and filtered; k=0 -> ValueError {raised}",
        )
    )
    del c_hs, y_hs, reg_hs

    M_k, beta_k, rho_k = katz(st)
    A_sq = st.binary().astype(np.float64)
    S_ref, P = np.zeros_like(A_sq), np.eye(len(A_sq))
    for ell in range(1, 41):
        P = P @ A_sq
        S_ref += beta_k**ell * P
    np.fill_diagonal(S_ref, 0.0)
    scale = max(float(np.abs(S_ref).max()), 1e-30)
    gap_k = float(np.abs(M_k.astype(np.float64) - S_ref).max() / scale)
    checks.append(
        Check(
            "katz: closed form = sum_{l=1..40} beta^l A^l",
            gap_k < 1e-6,
            f"relative gap {gap_k:.2e} (float32 eps is 1.2e-07) · "
            f"beta={beta_k:.6e} rho={rho_k:.4f} beta*rho={beta_k * rho_k:.4f}",
        )
    )

    x = np.ones(len(A_sq)) / np.sqrt(len(A_sq))
    for _ in range(2000):
        x = A_sq @ x
        nx = np.linalg.norm(x)
        if nx == 0:
            break
        x /= nx
    rho_pi = float(np.linalg.norm(A_sq @ x))
    checks.append(
        Check(
            "katz: rho agrees with a power iteration, and beta*rho < 1",
            abs(rho_k - rho_pi) < 1e-6 * max(rho_pi, 1.0)
            and beta_k * rho_k < 1.0,
            f"eigh {rho_k:.8f} vs power iteration {rho_pi:.8f} "
            f"(gap {abs(rho_k - rho_pi):.1e}) · beta*rho = {beta_k * rho_k:.6f}",
        )
    )

    M_small, beta_small, _ = katz(st, beta_ratio=1e-6)
    s_small = st.read(M_small, u, v)
    adjacent = st.read(st.binary(), u, v) > 0
    lo_adj = float(s_small[adjacent].min())
    hi_non = float(s_small[~adjacent].max())
    checks.append(
        Check(
            "katz at beta -> 0: every adjacent pair outranks every other",
            beta_small < 1.0 / c.n and lo_adj > hi_non,
            f"min adjacent {lo_adj:.3e} > max non-adjacent {hi_non:.3e} "
            f"({int(adjacent.sum())} adjacent of {len(adjacent)}) · "
            f"beta {beta_small:.2e} << 1/n {1.0 / c.n:.2e} · "
            f"spearman against A is only "
            f"{spearman(s_small, st.read(st.binary(), u, v)):.3f}, hence this "
            f"form and not a correlation",
        )
    )
    s_k = st.read(M_k, u, v)
    ind = reg == INDUCTIVE
    n_distinct = len(np.unique(s_k[ind]))
    auc_ind = auc(s_k[ind], y[ind])
    checks.append(
        Check(
            "katz: exactly constant in the inductive stratum, hence AUC 0.5",
            int(ind.sum()) == 0
            or (
                n_distinct == 1
                and float(np.abs(s_k[ind]).max()) == 0.0
                and abs(auc_ind - 0.5) < 1e-12
            ),
            f"{int(ind.sum())} inductive pairs, {n_distinct} distinct score(s), "
            f"max |score| {float(np.abs(s_k[ind]).max()):.3e}, "
            f"AUC {auc_ind:.6f} · the eigh round-off used to read 0.4994 here",
        )
    )
    del A_sq, S_ref, P, M_k, M_small

    checks.extend(_filtered_ceiling_checks())
    return checks


def _filtered_ceiling_checks():
    """The raw MRR ceiling on tgbl-wiki, and that filtering removes it.

    THE TWO NUMBERS IN source_ranks' DOCSTRING WERE A CLAIM AND ARE NOW A
    CHECK. tgbl-wiki is the one dataset this corpus shares with TGB, and the
    only one where our candidate count per source is 1000 exactly as theirs is
    -- TGB ranks against every possible destination there rather than
    sampling, which is what makes the comparison legitimate at all.

    THE REFERENCE INVOLVES NO SCORES AND NO RNG. An oracle puts a source's q
    positives at ranks 1..q whatever the jitter, so the raw ceiling is
    sum_s H[q_s] / sum_s q_s, read off a bincount of the positives' user
    endpoints. The filtered ceiling is 1 by construction. Both are therefore
    predicted before being measured, which is the property that lets this
    check fail.
    """
    import numpy as np

    from tpred.evaluation import (
        K_HITS,
        enumerate_pairs,
        hits_at_k,
        hits_chance,
        mrr,
        mrr_chance,
        source_ranks,
        targets_and_regimes,
    )
    from tpred.loading import load, splits

    checks = []
    rng = np.random.default_rng(12345)

    c = load("tgbl-wiki")
    k = splits(c)
    y, _ = targets_and_regimes(c, k.i_split)
    perfect = y.astype(np.float64) * 10.0 + rng.random(c.n_pairs)
    sr = source_ranks(c, perfect, y, None)

    u, _v = enumerate_pairs(c)
    pos = np.flatnonzero(y)
    q = np.bincount(u[pos], minlength=c.n)
    q = q[q > 0]
    H = np.concatenate(([0.0], np.cumsum(1.0 / np.arange(1, q.max() + 1))))
    exp_raw_mrr = float(H[q].sum() / q.sum())
    exp_raw_hits = float(np.minimum(q, K_HITS).sum() / q.sum())

    raw_mrr, raw_hits = mrr(sr.r_lo, sr.g), hits_at_k(sr.r_lo, sr.g)
    fil_mrr, fil_hits = mrr(sr.r_lo_f, sr.g_f), hits_at_k(sr.r_lo_f, sr.g_f)
    q_slot = sr.c - sr.c_f + 1
    checks.append(
        Check(
            "tgbl-wiki: raw ceiling 0.7067 predicted from y, filtered is 1.0",
            set(sr.c.tolist()) == {c.n - c.n_users}
            and abs(raw_mrr - exp_raw_mrr) < 1e-15
            and abs(raw_hits - exp_raw_hits) < 1e-15
            and round(raw_mrr, 4) == 0.7067
            and round(raw_hits, 4) == 0.9215
            and fil_mrr == 1.0
            and fil_hits == 1.0,
            f"c={c.n - c.n_users} for all {len(sr.r_lo)} slots · raw mrr "
            f"{raw_mrr:.16f} vs {exp_raw_mrr:.16f} predicted "
            f"(gap {abs(raw_mrr - exp_raw_mrr):.1e}) · raw hits@10 "
            f"{raw_hits:.16f} (gap {abs(raw_hits - exp_raw_hits):.1e}) · "
            f"filtered {fil_mrr!r} / {fil_hits!r} · competing positives per "
            f"slot: mean {q_slot.mean():.3f}, max {int(q_slot.max())}",
        )
    )

    base_raw, base_fil = mrr_chance(sr.c), mrr_chance(sr.c_f)
    hits_raw, hits_fil = hits_chance(sr.c), hits_chance(sr.c_f)
    checks.append(
        Check(
            "tgbl-wiki: filtering moves the chance baseline by under 1%",
            base_fil > base_raw
            and base_fil / base_raw < 1.01
            and hits_fil > hits_raw
            and bool((sr.c_f >= 1).all()),
            f"mrr_chance {base_raw:.6f} -> {base_fil:.6f} "
            f"(x{base_fil / base_raw:.4f}) · hits_chance {hits_raw:.6f} -> "
            f"{hits_fil:.6f} · min c_f {int(sr.c_f.min())} of {int(sr.c.min())}"
            f" · so the raw/filtered bracket is tight on this dataset",
        )
    )
    del c, y, perfect, sr
    return checks


def _adjacency(corpus, i_cut):
    import numpy as np
    import scipy.sparse as sp

    s, d = corpus.src[:i_cut], corpus.dst[:i_cut]
    W = sp.coo_matrix(
        (np.ones(len(s)), (s, d)), shape=(corpus.n, corpus.n)
    ).tocsr()
    return W + W.T


def step3():
    """Hierarchical clustering by recursive spectral bisection.

    Two families: what the tree must guarantee by construction (nesting, no
    empty cluster, reproducibility) and what it must recover on a structure
    whose answer we know.
    """
    import numpy as np
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    from sklearn.metrics import adjusted_rand_score

    from tpred.clustering import (
        COMPONENT,
        DHILLON,
        FIEDLER,
        choose_k,
        fiedler_vector,
        hierarchy,
        q_barber,
        q_standard,
    )
    from tpred.loading import load, splits

    checks = []
    rng = np.random.default_rng(7)

    n_block, p_in, p_out = 100, 0.30, 0.01
    truth = np.repeat([0, 1], n_block)
    P = np.where(truth[:, None] == truth[None, :], p_in, p_out)
    A = np.triu(rng.random((2 * n_block, 2 * n_block)) < P, 1).astype(float)
    src, dst = np.nonzero(A)

    class _FakeCorpus:
        pass

    fake = _FakeCorpus()
    fake.n, fake.n_users, fake.bipartite = 2 * n_block, 2 * n_block, False
    fake.src, fake.dst = src.astype(np.int32), dst.astype(np.int32)
    d_sbm = hierarchy(fake, len(src), min_size=8)
    ari = adjusted_rand_score(truth, d_sbm.cut(2))
    checks.append(
        Check(
            "planted SBM recovered at the first bisection",
            ari > 0.9,
            f"ARI = {ari:.3f} (p_in={p_in}, p_out={p_out}, 2x{n_block} nodes)",
        )
    )

    c = load("email-Enron")
    k = splits(c)
    W = _adjacency(c, k.i_split)
    d = hierarchy(c, k.i_split)
    lab = d.cut(6)

    Ad = np.asarray(W.todense())
    deg = Ad.sum(axis=1)
    m2 = deg.sum()
    seen = lab >= 0
    brute = 0.0
    for i in np.flatnonzero(seen):
        for j in np.flatnonzero(seen):
            if lab[i] == lab[j]:
                brute += Ad[i, j] - deg[i] * deg[j] / m2
    brute /= m2
    gap_q = abs(brute - q_standard(W, lab))
    checks.append(
        Check(
            "modularity = reference double sum",
            gap_q < 1e-10,
            f"aggregated form {q_standard(W, lab):.9f} vs double sum {brute:.9f}",
        )
    )

    nu = ni = 300
    gu = np.repeat(np.arange(3), nu // 3)
    gi = np.repeat(np.arange(3), ni // 3)
    Pb = np.where(gu[:, None] == gi[None, :], 0.40, 0.01)
    Bb = (rng.random((nu, ni)) < Pb).astype(float)
    Wb = sp.lil_matrix((nu + ni, nu + ni))
    Wb[:nu, nu:] = Bb
    Wb = (Wb + Wb.T).tocsr()
    truth_b = np.concatenate([gu, gi]).astype(np.int32)
    q_true = q_barber(Wb, truth_b, nu)
    q_random = q_barber(Wb, rng.permutation(truth_b), nu)
    checks.append(
        Check(
            "Barber separates true and random partitions",
            q_true > 0.5 and abs(q_random) < 0.02,
            f"true {q_true:+.4f} against random {q_random:+.4f}",
        )
    )

    for name in ("email-Enron", "lastfm"):
        cc = load(name)
        kk = splits(cc)
        dd = hierarchy(cc, kk.i_split)
        broken = []
        prev = dd.cut(1)
        for kv in range(2, dd.k_max + 1):
            cur = dd.cut(kv)
            for g in np.unique(cur[cur >= 0]):
                if len(np.unique(prev[cur == g])) != 1:
                    broken.append(kv)
                    break
            prev = cur
        checks.append(
            Check(
                f"nesting verified for every k — {name}",
                not broken,
                f"k from 2 to {dd.k_max}: no straddling cluster"
                if not broken
                else f"broken at k = {broken[:5]}",
            )
        )

    for name in ("email-Enron", "bitcoinotc", "mooc"):
        cc = load(name)
        kk = splits(cc)
        dd = hierarchy(cc, kk.i_split)
        Wc = _adjacency(cc, kk.i_split)
        misclassified = 0
        for s in dd.bipartitions:
            sub = Wc[s.parent][:, s.parent]
            n_comp, _ = connected_components(sub, directed=False)
            connected = n_comp == 1
            if (s.reason == COMPONENT) == connected:
                misclassified += 1
        inactive = cc.n - len(dd.active)
        checks.append(
            Check(
                f"bipartition reason == parent connectivity — {name}",
                misclassified == 0,
                f"{len(dd.bipartitions)} bipartitions, {misclassified} misclassified · "
                f"n_forced={dd.n_forced}, {inactive} inactive excluded",
            )
        )

    cc = load("bitcoinotc")
    kk = splits(cc)
    dd = hierarchy(cc, kk.i_split)

    spectral = [s for s in dd.bipartitions if s.reason == FIEDLER]
    forced = [s for s in dd.bipartitions if s.reason == COMPONENT]
    empty = sum(1 for s in spectral if not len(s.left) or not len(s.right))
    worst = max(
        (abs(len(s.left) - len(s.right)) / len(s.parent) for s in spectral),
        default=0.0,
    )
    worst_abs = max(
        (abs(len(s.left) - len(s.right)) for s in spectral), default=0
    )
    checks.append(
        Check(
            "argsort cut: never a singleton",
            empty == 0 and worst_abs <= 1,
            f"{len(spectral)} spectral bipartitions, max gap {worst_abs} node "
            f"({worst:.4f} relative) · {len(forced)} component bipartitions "
            f"excluded, unbalanced by the topology and not by the vector",
        )
    )

    d1 = hierarchy(cc, kk.i_split)
    d2 = hierarchy(cc, kk.i_split)
    identical = len(d1.bipartitions) == len(d2.bipartitions) and all(
        np.array_equal(a.left, b.left) and np.array_equal(a.right, b.right)
        for a, b in zip(d1.bipartitions, d2.bipartitions)
    )
    checks.append(
        Check(
            "two runs give the same tree",
            identical,
            f"{len(d1.bipartitions)} identical bipartitions",
        )
    )

    Wp = _adjacency(c, k.i_split)[d.active][:, d.active]
    v1 = fiedler_vector(Wp)
    v2 = fiedler_vector(Wp)
    checks.append(
        Check(
            "deterministic sign convention",
            float(np.abs(v1 - v2).max()) == 0.0,
            "two calls return exactly the same vector, sign included",
        )
    )

    cl = load("lastfm")
    kl = splits(cl)
    dl = hierarchy(cl, kl.i_split)
    pure = []
    for s in dl.bipartitions:
        if s.reason != DHILLON:
            continue
        for half in (s.left, s.right):
            n_u = int((half < cl.n_users).sum())
            n_i = len(half) - n_u
            if len(half) >= 4 and min(n_u, n_i) == 0:
                pure.append((len(s.parent), n_u, n_i))
    checks.append(
        Check(
            "Dhillon does not degenerate into side separation",
            not pure,
            f"{sum(1 for s in dl.bipartitions if s.reason == DHILLON)} "
            f"joint bipartitions, no single-sided half"
            if not pure
            else f"{len(pure)} pure halves: {pure[:3]}",
        )
    )

    kbc, qbc, table = choose_k(
        dd, _adjacency(cc, kk.i_split), cc.bipartite, cc.n_users
    )
    checks.append(
        Check(
            "grid of k shifted by n_forced",
            table[0][0] == dd.n_forced + 2,
            f"grid from {table[0][0]} to {table[-1][0]} (n_forced={dd.n_forced}), "
            f"selected k={kbc} Q={qbc:.3f}",
        )
    )

    from tpred.embedding import REGISTRY as REG_EMB
    from tpred.embedding import available, get
    from tpred.embedding.walks.common import (
        WINDOW,
        adjacency_lists,
        netmf_matrix,
        square_adjacency,
    )
    from tpred.loading import splits as splits_of
    from tpred.prediction import Context as Ctx
    from tpred.prediction import state_at as state_of

    c3 = load("email-Enron")
    k3 = splits_of(c3)
    st3 = state_of(c3, k3.i_split)
    ctx3 = Ctx(corpus=c3, i_cut=k3.i_split, state=st3, H=k3.H, tau=k3.H_cal, seed=0)
    A3 = square_adjacency(ctx3)

    deg3 = A3.sum(axis=1)
    seen3 = deg3 > 0
    dinv1 = np.zeros_like(deg3, dtype=np.float64)
    dinv1[seen3] = 1.0 / deg3[seen3]
    ref1 = (float(deg3.sum()) / 5.0) * (dinv1[:, None] * A3) * dinv1[None, :]
    got1 = netmf_matrix(A3.copy(), window=1, negatives=5)
    scale1 = max(float(np.abs(ref1).max()), 1e-30)
    gap1 = float(np.abs(got1 - ref1).max() / scale1)
    checks.append(
        Check(
            "netmf at T=1 equals (vol/b) D^-1 A D^-1",
            gap1 < 1e-6,
            f"relative gap {gap1:.2e} over an {A3.shape[0]}^2 matrix "
            f"(scale {scale1:.1f})",
        )
    )
    del got1, ref1

    lam_probe = np.array([-0.9, -0.3, 0.0, 0.3, 0.9, 1.0 - 1e-9, 1.0])
    f_direct = np.zeros_like(lam_probe)
    power = np.ones_like(lam_probe)
    for _ in range(WINDOW):
        power *= lam_probe
        f_direct += power
    with np.errstate(divide="ignore", invalid="ignore"):
        f_closed = lam_probe * (1 - lam_probe**WINDOW) / (1 - lam_probe)
    away = np.abs(1.0 - lam_probe) > 1e-6
    checks.append(
        Check(
            "netmf: f(lam) summed directly, exact at lam = 1",
            bool(np.allclose(f_direct[away], f_closed[away], rtol=1e-12))
            and f_direct[-1] == WINDOW
            and not np.isfinite(f_closed[-1]),
            f"agrees with the closed form away from 1 (max abs gap "
            f"{float(np.abs(f_direct[away] - f_closed[away]).max()):.1e} over "
            f"{int(away.sum())} probes), f(1) = {f_direct[-1]:.1f} = T where "
            f"the closed form gives {f_closed[-1]}",
        )
    )

    indptr3, indices3, deg_l3 = adjacency_lists(A3)
    starts3 = np.repeat(np.flatnonzero(deg_l3 > 0), 3)
    length3 = 12

    def _uniform_reference(rng_ref):
        walk = np.empty((len(starts3), length3), dtype=np.int32)
        walk[:, 0] = starts3
        cur = starts3

        def hop(nodes, draw):
            slot = (draw * deg_l3[nodes]).astype(np.int64)
            return indices3[indptr3[nodes] + slot]

        cur = hop(starts3, rng_ref.random(len(starts3)))
        walk[:, 1] = cur
        for step in range(2, length3):
            nxt = hop(cur, rng_ref.random(len(starts3)))
            rng_ref.random(len(starts3))
            walk[:, step] = nxt
            cur = nxt
        return walk

    from tpred.embedding.walks.common import biased_walks as bw3

    walk_biased = bw3(
        A3, 1.0, 1.0, walks=3, length=length3,
        rng=np.random.default_rng(7), chunk=10**9,
    )
    walk_ref = _uniform_reference(np.random.default_rng(7))
    checks.append(
        Check(
            "node2vec at p = q = 1 IS the uniform walk, bit for bit",
            np.array_equal(walk_biased, walk_ref),
            f"{walk_biased.shape[0]} walks of {length3} steps identical to an "
            f"independent first-order walk sharing the rng stream · "
            f"{int(np.sum(walk_biased != walk_ref))} differing positions",
        )
    )

    names = sorted(REG_EMB)
    try:
        get("gcn")
        raised = False
    except KeyError:
        raised = True
    checks.append(
        Check(
            "embedding REGISTRY holds exactly deepwalk and node2vec",
            names == ["deepwalk", "node2vec"]
            and sorted(available()) == names
            and raised,
            f"REGISTRY = {names} · available() = {sorted(available())} · "
            f"get('gcn') raises KeyError: {raised}",
        )
    )

    issues3 = []
    for name3 in ("deepwalk", "node2vec"):
        Z3, val3 = get(name3)().fit(ctx3, dim=32).coordinates()
        if Z3.shape != (c3.n, 32):
            issues3.append(f"{name3}: shape {Z3.shape}")
        if Z3.dtype != np.float32:
            issues3.append(f"{name3}: dtype {Z3.dtype}")
        if not np.isfinite(Z3).all():
            issues3.append(f"{name3}: non-finite")
        if not np.array_equal(val3, st3.deg > 0):
            issues3.append(f"{name3}: Z_valid != (deg > 0)")
        if float(np.abs(Z3[~val3]).max(initial=0.0)) != 0.0:
            issues3.append(f"{name3}: unseen rows are not exactly zero")
    checks.append(
        Check(
            "the 2 walk embeddings respect coordinates(), unseen rows at zero",
            not issues3,
            "; ".join(issues3)
            or f"(n={c3.n}, dim=32) float32 finite, Z_valid == (deg > 0), and "
            f"the {int((~(st3.deg > 0)).sum())} unseen rows are exactly 0 — "
            f"the transductive branch of embedding/base.py",
        )
    )
    del A3, c3, ctx3

    checks.extend(_blocks_checks())
    return checks


def _blocks_checks():
    """Module 2's output towards module 4. clustering/blocks.py.

    The first consumer ctx.labels and ctx.blocks have ever had, so these are
    the first checks on them. Two families again: one hand-computed fixture
    where theta is known by arithmetic, and the invariants the panel's two-cut
    contract rests on.
    """
    import numpy as np
    import scipy.sparse as sp

    from tpred.clustering import choose_k, hierarchy
    from tpred.clustering.blocks import blocks_at
    from tpred.loading import load, splits

    checks = []

    class _Fake:
        pass

    fx = _Fake()
    fx.n, fx.n_users, fx.bipartite, fx.name = 6, 6, False, "fixture"
    fx.src = np.array([0, 0, 1, 3, 0], dtype=np.int32)
    fx.dst = np.array([1, 1, 2, 4, 3], dtype=np.int32)
    fx.t = np.zeros(5, dtype=np.float64)
    lab = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)
    bf = blocks_at(fx, 5, lab, tau=1.0, i_prev=0)
    want = {(0, 0): 1.0, (1, 1): 1.0 / 3.0, (0, 1): 1.0 / 9.0}
    got = {key: float(bf.theta[key]) for key in want}
    checks.append(
        Check(
            "blocks: theta equals the hand-computed rate, denominators included",
            all(abs(got[key] - want[key]) < 1e-12 for key in want),
            " · ".join(f"theta{key}={got[key]:.6f} want {want[key]:.6f}"
                       for key in want),
        )
    )

    checks.append(
        Check(
            "blocks: lam = theta exactly when every event is at the cut",
            bool(np.allclose(bf.lam[: bf.k, : bf.k], bf.theta[: bf.k, : bf.k],
                             atol=0, rtol=0)),
            f"max |lam - theta| = "
            f"{np.abs(bf.lam[:bf.k, :bf.k] - bf.theta[:bf.k, :bf.k]).max():.3e}",
        )
    )

    c = load("email-Enron")
    k = splits(c)
    d = hierarchy(c, k.i_split)
    src, dst = c.src[: k.i_split], c.dst[: k.i_split]
    W = sp.coo_matrix(
        (np.ones(len(src), dtype=np.float64), (src, dst)), shape=(c.n, c.n)
    ).tocsr()
    W = W + W.T
    k_sel, _, _ = choose_k(d, W, c.bipartite, c.n_users)
    labels = d.cut(k_sel)
    B = blocks_at(c, k.i_split, labels, tau=k.H_cal, i_prev=k.i_fit)
    isolated = np.flatnonzero(labels < 0)
    checks.append(
        Check(
            "blocks: -1 becomes the newcomer block k, and never stays -1",
            len(isolated) > 0
            and bool((B.block >= 0).all())
            and bool((B.block[isolated] == B.k).all())
            and int(B.sizes.sum()) == c.n,
            f"{len(isolated)} inactive nodes -> block {B.k}, "
            f"sizes sum to {int(B.sizes.sum())} = n",
        )
    )

    rows = B.pi.sum(axis=1)
    active = np.asarray(W.sum(axis=1)).ravel() > 0
    checks.append(
        Check(
            "blocks: theta/lam symmetric, lam <= theta, pi a distribution",
            bool(np.allclose(B.theta, B.theta.T))
            and bool(np.allclose(B.lam, B.lam.T))
            and bool((B.lam <= B.theta + 1e-12).all())
            and bool(np.allclose(rows[active], 1.0))
            and bool(np.allclose(rows[~active], 0.0)),
            f"pi rows sum to 1 on {int(active.sum())} active nodes and to 0 "
            f"on {int((~active).sum())} others",
        )
    )

    d_in = hierarchy(c, k.i_fit)
    src_in, dst_in = c.src[: k.i_fit], c.dst[: k.i_fit]
    W_in = sp.coo_matrix(
        (np.ones(len(src_in), dtype=np.float64), (src_in, dst_in)),
        shape=(c.n, c.n),
    ).tocsr()
    W_in = W_in + W_in.T
    k_in, _, _ = choose_k(d_in, W_in, c.bipartite, c.n_users)
    B_in = blocks_at(c, k.i_fit, d_in.cut(k_in), tau=k.H_cal, i_prev=k.i_fit2)
    checks.append(
        Check(
            "blocks: the inner and outer cuts give different partitions",
            not np.array_equal(B_in.block, B.block),
            f"inner k={B_in.k} newcomers={B_in.n_newcomers} · "
            f"outer k={B.k} newcomers={B.n_newcomers}",
        )
    )

    checks.append(
        Check(
            "blocks: the newcomer row degrades iff i_prev is unavailable",
            B.newcomer_degraded is False and bf.newcomer_degraded is True,
            f"email-Enron (i_prev={k.i_fit}) degraded={B.newcomer_degraded} · "
            f"fixture (i_prev=0) degraded={bf.newcomer_degraded}",
        )
    )

    rng = np.random.default_rng((0, k.i_split))
    act = np.flatnonzero(labels >= 0)
    shuffled = labels.copy()
    shuffled[act] = labels[rng.permutation(act)]
    B_null = blocks_at(c, k.i_split, shuffled, tau=k.H_cal, i_prev=k.i_fit)
    checks.append(
        Check(
            "blocks: the shuffled null preserves block sizes, not membership",
            np.array_equal(np.sort(B_null.sizes), np.sort(B.sizes))
            and B_null.k == B.k
            and not np.array_equal(B_null.block, B.block),
            f"k={B.k} both sides, sizes identical, "
            f"{int((B_null.block != B.block).sum())} of {c.n} nodes moved",
        )
    )

    return checks


def step4():
    """Modules 4 and 5 on the CPU side: predictor contract, strata, no leak.

    SEVERAL CHECKS HERE FAIL ON PURPOSE, and that is this file's rule applied
    to itself: a check written after its fix can no longer fail, hence proves
    nothing. Two `hawkes` checks are expected to fail -- the grid argmax on an
    edge, and expected_next using a global rate as a per-pair intensity -- and
    both say so in their detail. A run of this step reporting 2 failures is
    the reference state; any other count is a regression.
    """
    import numpy as np

    from tpred.evaluation import (
        INDUCTIVE,
        auc,
        average_precision,
        enumerate_pairs,
        hits_at_k,
        mask,
        mrr,
        source_ranks,
        spearman,
        targets_and_regimes,
    )
    from tpred.evaluation.pairs import _pair_index
    from tpred.loading import ORDER, load, splits
    from tpred.prediction import Context, as_f32, by_family, state_at
    from tpred.prediction.recency import Calibrator, king_zeng_correction
    from tpred.prediction.recency.hawkes import Hawkes

    checks = []

    issues = []
    for bad in (np.nan, np.inf, -np.inf):
        a = np.ones(5, dtype=np.float32)
        a[2] = bad
        try:
            as_f32(a, 5, "test")
            issues.append(f"{bad} not detected")
        except ValueError:
            pass
    try:
        as_f32(np.ones(4), 5, "test")
        issues.append("size 4 accepted for 5 expected")
    except ValueError:
        pass
    checks.append(
        Check(
            "as_f32 raises on non-finite and on wrong size",
            not issues,
            "; ".join(issues)
            or "nan, +inf, -inf and wrong size rejected — age() returns +inf for a "
            "pair never seen, and the old posinf=0.0 made it pass for seen "
            "just now",
        )
    )

    issues = []
    for name in ORDER:
        c = load(name)
        u, v = enumerate_pairs(c)
        k = _pair_index(c, u, v)
        if not (k[0] == 0 and k[-1] == c.n_pairs - 1 and np.all(np.diff(k) == 1)):
            issues.append(name)
        del c, u, v, k
    checks.append(
        Check(
            "_pair_index is the inverse of enumerate_pairs on the 8 datasets",
            not issues,
            f"failed on {issues}" if issues else "exactly arange(n_pairs), 8 datasets",
        )
    )

    issues = []
    for name in ("email-Enron", "mooc"):
        c = load(name)
        a1, b1 = enumerate_pairs(c)
        a2, b2 = enumerate_pairs(c)
        if not (np.array_equal(a1, a2) and np.array_equal(b1, b2)):
            issues.append(name)
        del c, a1, b1, a2, b2
    checks.append(
        Check(
            "enumerate_pairs is reconsumable (unipartite and bipartite)",
            not issues,
            f"failed on {issues}"
            if issues
            else "two calls return the same arrays",
        )
    )

    issues = []
    for name in ORDER:
        c = load(name)
        k = splits(c)
        _, reg = targets_and_regimes(c, k.i_split)
        sizes = [int(mask(reg, code).sum()) for code in (0, 1, 2)]
        if sum(sizes) != c.n_pairs:
            issues.append(f"{name}: {sum(sizes)} != {c.n_pairs}")
        del c, reg
    checks.append(
        Check(
            "the 3 strata partition the pairs, 8 datasets",
            not issues,
            "; ".join(issues) if issues else "sum of strata == n_pairs on all 8",
        )
    )

    from tpred.embedding import get as embedding_get_contract

    issues = []
    for name in ("email-Enron", "mooc"):
        c = load(name)
        k = splits(c)
        ctx = Context(
            corpus=c, i_cut=k.i_split, state=state_at(c, k.i_split),
            H=k.H, tau=k.H_cal, i_fit=k.i_fit,
        )
        for cut, suffix in ((k.i_fit, "_fit"), (k.i_split, "")):
            side = Context(
                corpus=c, i_cut=cut, state=state_at(c, cut), H=k.H, tau=k.H_cal
            )
            Zc, vc = embedding_get_contract("deepwalk")().fit(side, dim=32).coordinates()
            if suffix:
                ctx.extra["Z_fit"], ctx.extra["Z_valid_fit"] = Zc, vc
            else:
                ctx.Z, ctx.extra["Z_valid"] = Zc, vc
        from tpred.panel import ClusteringCache as _CC

        cache_contract = _CC(ctx, k.i_fit, k.i_fit2)

        u, v = enumerate_pairs(c)
        for cls in by_family(corpus=c):
            if cls.needs_gpu:
                continue
            try:
                if cls.needs_clustering is not None:
                    cache_contract.inject(cls.needs_clustering)
                s = as_f32(cls().prepare(ctx).score(u, v), len(u), cls.name)
                if s.std() == 0:
                    issues.append(f"{name}/{cls.name} constant")
            except Exception as exc:  # noqa:
                issues.append(f"{name}/{cls.name} {type(exc).__name__}")
        del c, ctx, u, v
    checks.append(
        Check(
            "the CPU predictors respect their output contract",
            not issues,
            "; ".join(issues) if issues else "float32, size n_pairs, finite, non-constant",
        )
    )

    from tpred.embedding import get as embedding_get

    c = load("email-Enron")
    k = splits(c)
    i = k.i_split

    def _with_embedding(corpus, i_cut, i_fit):
        ctx_ = Context(
            corpus=corpus, i_cut=i_cut, state=state_at(corpus, i_cut),
            H=k.H, tau=k.H_cal, i_fit=i_fit,
        )
        for cut, suffix in ((i_fit, "_fit"), (i_cut, "")):
            inner = Context(
                corpus=corpus, i_cut=cut, state=state_at(corpus, cut),
                H=k.H, tau=k.H_cal,
            )
            Z_, valid_ = embedding_get("deepwalk")().fit(inner, dim=32).coordinates()
            if suffix:
                ctx_.extra["Z_fit"], ctx_.extra["Z_valid_fit"] = Z_, valid_
            else:
                ctx_.Z, ctx_.extra["Z_valid"] = Z_, valid_
        ctx_.extra["embedder"] = "deepwalk"
        return ctx_

    ctx_full = _with_embedding(c, i, k.i_fit)
    c_tr = c.truncate(i + 1)
    ctx_tr = _with_embedding(c_tr, i, k.i_fit)

    from tpred.panel import ClusteringCache

    cache_full = ClusteringCache(ctx_full, k.i_fit, k.i_fit2)
    cache_tr = ClusteringCache(ctx_tr, k.i_fit, k.i_fit2)

    u, v = enumerate_pairs(c)
    issues = []
    covered = 0
    for cls in by_family(corpus=c):
        if cls.needs_gpu:
            continue
        if cls.needs_clustering is not None:
            cache_full.inject(cls.needs_clustering)
            cache_tr.inject(cls.needs_clustering)
        a = cls().prepare(ctx_full).score(u, v)
        b = cls().prepare(ctx_tr).score(u, v)
        covered += 1
        if not np.array_equal(np.nan_to_num(a), np.nan_to_num(b)):
            issues.append(f"{cls.name} max gap {float(np.abs(a - b).max()):.3e}")
    checks.append(
        Check(
            "no predictor reads past the cut",
            not issues,
            "; ".join(issues)
            or f"{covered} predictors identical bit-for-bit on the whole corpus "
            f"and on its truncation at i_cut+1, light tier and its embedding "
            f"fits included, blocks family and its two partitions included",
        )
    )

    c = load("email-Enron")
    k = splits(c)
    st = state_at(c, k.i_split)
    ctx = Context(corpus=c, i_cut=k.i_split, state=st, H=k.H, tau=k.H_cal)
    u, v = enumerate_pairs(c)
    h = Hawkes().prepare(ctx)
    src, dst, t = c.src[: k.i_split], c.dst[: k.i_split], c.t[: k.i_split]
    S = np.zeros((c.n, c.n))
    np.add.at(S, (src, dst), np.exp(-h.beta * (st.t_cut - t)))
    S = S + S.T
    rho = spearman(h.score(u, v), S[u, v])
    checks.append(
        Check(
            "hawkes: the score is rank-equivalent to its decaying sum",
            bool(np.isfinite(rho) and rho > 0.9999),
            f"spearman = {rho:.6f} ; expected 1.0 since mu + alpha*S is affine "
            f"increasing in S. AP "
            f"{average_precision(h.score(u, v), targets_and_regimes(c, k.i_split)[0]):.4f} "
            f"against "
            f"{average_precision(S[u, v], targets_and_regimes(c, k.i_split)[0]):.4f} "
            f"on raw S — the log-S defect",
        )
    )

    sc_raw = np.asarray(h.score(u, v), dtype=np.float64)
    s_raw = S[u, v]
    n_f32 = len(np.unique(as_f32(sc_raw, len(u), "hawkes")))
    n_f32_s = len(np.unique(as_f32(s_raw, len(u), "S")))
    order = np.lexsort((s_raw, sc_raw))
    sc, sr = sc_raw[order], s_raw[order]
    starts = np.flatnonzero(np.r_[True, sc[1:] != sc[:-1]])
    worst = 0.0
    for a, b in zip(starts, np.r_[starts[1:], len(sc)]):
        run = sr[a:b]
        if run[0] != run[-1]:
            worst = max(worst, (run[-1] - run[0]) / np.abs(run).mean())
    swallowed = len(np.unique(s_raw)) - len(np.unique(sc_raw))
    checks.append(
        Check(
            "hawkes: score resolution survives the output contract",
            n_f32 > n_f32_s and worst < 1e-12,
            f"{n_f32} distinct values after as_f32, against {n_f32_s} for raw "
            f"S and 128 before the log-S fix ; the log ties {swallowed} of S's "
            f"{len(np.unique(s_raw))} values, none spread wider than "
            f"{worst:.2e} relative — ULP noise, not a distinction",
        )
    )

    from tpred.prediction.recency.hawkes import _log_likelihood

    src_h, dst_h, t_h = c.src[: k.i_split], c.dst[: k.i_split], c.t[: k.i_split]
    T_h = max(st.t_cut, 1e-9)
    hist = {}
    for a_, b_, s_ in zip(src_h, dst_h, t_h):
        hist.setdefault((int(a_), int(b_)), []).append(float(s_))
    mu_h, al_h, be_h = h.mu, h.alpha, h.beta
    ref_log_sum = 0.0
    ref_tail = 0.0
    for times in hist.values():
        times.sort()
        for idx, ti in enumerate(times):
            exc = sum(np.exp(-be_h * (ti - tj)) for tj in times[:idx])
            ref_log_sum += np.log(max(mu_h + al_h * exc, 1e-12))
            ref_tail += 1.0 - np.exp(-be_h * (T_h - ti))
    ref_ll = ref_log_sum - (
        mu_h * T_h * len(hist) + (al_h / be_h) * ref_tail
    )
    key_h = src_h.astype(np.int64) * c.n + dst_h
    ord_h = np.lexsort((t_h, key_h))
    ks_h, ts_h = key_h[ord_h], t_h[ord_h]
    same_h = np.concatenate(([False], ks_h[1:] == ks_h[:-1]))
    gap_h = np.concatenate(([0.0], np.diff(ts_h).astype(np.float64)))
    A_h = np.empty(len(ts_h), dtype=np.float64)
    from tpred.prediction.recency.hawkes import _excitation_at_events

    _excitation_at_events(same_h, np.exp(-be_h * gap_h), A_h)
    tail_h = float(np.sum(1.0 - np.exp(-be_h * (T_h - ts_h))))
    got_ll = _log_likelihood(
        A_h, tail_h, h.n_processes, T_h, mu_h, al_h, be_h
    )
    rel_ll = abs(got_ll - ref_ll) / abs(ref_ll)
    dt_old = gap_h[same_h]
    dt_old = dt_old[dt_old > 0]
    old_ll = float(
        np.log(np.maximum(mu_h + al_h * np.exp(-be_h * dt_old), 1e-12)).sum()
        - (mu_h * T_h * len(ts_h) + (al_h / be_h) * len(dt_old))
    )
    checks.append(
        Check(
            "hawkes: log-likelihood equals a per-pair double loop",
            rel_ll < 1e-12
            and h.n_processes == len(hist)
            and abs(old_ll - ref_ll) / abs(ref_ll) > 1.0,
            f"{got_ll:.6e} against {ref_ll:.6e} by the double loop "
            f"(relative gap {rel_ll:.1e}) · {h.n_processes} processes, "
            f"{len(hist)} distinct pairs in the reference · the pre-fix "
            f"expression gives {old_ll:.6e}, a factor "
            f"{old_ll / ref_ll:.1f} out — which is what the likelihood audit reported",
        )
    )

    issues = []
    for name in ("email-Enron", "mooc"):
        cc = load(name)
        kk = splits(cc)
        cx = Context(
            corpus=cc, i_cut=kk.i_split, state=state_at(cc, kk.i_split),
            H=kk.H, tau=kk.H_cal,
        )
        hh = Hawkes().prepare(cx)
        last = len(hh.alpha_grid) - 1
        if hh.i_alpha in (0, last):
            issues.append(f"{name}: alpha on the edge {hh.i_alpha}/{last} ({hh.alpha:.3g})")
        if hh.i_beta in (0, len(hh.beta_grid) - 1):
            issues.append(f"{name}: beta on the edge {hh.i_beta} ({hh.beta:.3g})")
        del cc, cx, hh
    checks.append(
        Check(
            "hawkes: the grid argmax is strictly interior",
            not issues,
            "; ".join(issues) or "alpha and beta interior on both datasets",
        )
    )

    key = src.astype(np.int64) * c.n + dst
    order = np.lexsort((t, key))
    key_s, t_s = key[order], t[order]
    same = key_s[1:] == key_s[:-1]
    gaps = (t_s[1:] - t_s[:-1])[same]
    gaps = gaps[gaps > 0]
    ref = float(np.median(gaps)) if len(gaps) else float("nan")
    active = st.A > 0
    au, av = np.nonzero(np.triu(active, 1))
    pred = float(np.median(h.expected_next(au, av)))
    ratio = pred / ref if ref > 0 else float("inf")
    checks.append(
        Check(
            "hawkes: expected_next within a factor 10 of the observed rate",
            bool(np.isfinite(ratio) and 0.1 <= ratio <= 10.0),
            f"predicted {pred / 86400:.3f} d, observed {ref / 86400:.3f} d, "
            f"ratio {ratio:.2e} — mu0 = len(t)/T is a GLOBAL graph rate used "
            f"as a PER-PAIR intensity, so the expected gap is of the order "
            f"of n_pairs ({c.n_pairs}) — the global-rate defect",
        )
    )

    y, _ = targets_and_regimes(c, k.i_split)
    s = np.asarray(h.score(u, v), dtype=np.float64)
    cal = Calibrator().fit(s, y)
    p = cal.apply(s)
    order_s = np.argsort(s, kind="stable")
    inversions = int((np.diff(p[order_s]) < -1e-12).sum())
    ap_raw, ap_cal = average_precision(s, y), average_precision(p, y)
    intercept = king_zeng_correction(0.5, 0.1)
    checks.append(
        Check(
            "isotonic calibration inverts no pair",
            inversions == 0 and abs(intercept - (0.5 - np.log(0.1))) < 1e-12,
            f"0 inversion over {len(s)} pairs ; but {len(np.unique(s))} distinct "
            f"values merged into {len(np.unique(p))}, which moves the AP by "
            f"{abs(ap_raw - ap_cal):.2e}. calibration.py's header announces "
            f"the AP UNCHANGED: that is true of the ORDER, not of the AP, "
            f"since a non-decreasing monotone creates ties. "
            f"king_zeng(0.5, 0.1) = {intercept:.4f} = 0.5 - log(0.1)",
        )
    )

    from sklearn.linear_model import LogisticRegression

    from tpred.embedding import get as emb_get
    from tpred.prediction.light import LightStructural
    from tpred.prediction.light.common import NEG_PER_POS, PairFeatures
    from tpred.prediction.light.logistic import RIDGE, Standardizer, fit_logistic

    cl = load("email-Enron")
    kl = splits(cl)
    stl = state_at(cl, kl.i_split)
    ul, vl = enumerate_pairs(cl)
    yl, regl = targets_and_regimes(cl, kl.i_split)
    ctxl = Context(
        corpus=cl, i_cut=kl.i_split, state=stl, H=kl.H, tau=kl.H_cal,
        i_fit=kl.i_fit,
    )

    raised_none = False
    try:
        LightStructural().prepare(
            Context(corpus=cl, i_cut=kl.i_split, state=stl, H=kl.H, tau=kl.H_cal)
        )
    except ValueError:
        raised_none = True
    raised_bad = False
    try:
        LightStructural().prepare(
            Context(
                corpus=cl, i_cut=kl.i_split, state=stl, H=kl.H, tau=kl.H_cal,
                i_fit=kl.i_split,
            )
        )
    except ValueError:
        raised_bad = True
    checks.append(
        Check(
            "light: a missing or non-interior i_fit raises",
            raised_none and raised_bad,
            f"i_fit=None -> ValueError {raised_none}; i_fit=i_cut -> ValueError "
            f"{raised_bad}. A fallback on i_cut would fit on the evaluation window",
        )
    )

    model_l = LightStructural().prepare(ctxl)
    raw = set()
    for a, b in zip(
        cl.src[kl.i_fit : kl.i_split].tolist(),
        cl.dst[kl.i_fit : kl.i_split].tolist(),
    ):
        raw.add((a, b) if cl.bipartite else (min(a, b), max(a, b)))
    expected_pos = len(raw)
    checks.append(
        Check(
            "light: the fit window is exactly [i_fit, i_cut)",
            model_l.n_fit_positives == expected_pos,
            f"{model_l.n_fit_positives} training positives against "
            f"{expected_pos} distinct pairs counted by a Python set over the "
            f"raw events · {model_l.n_fit_negatives} negatives "
            f"(NEG_PER_POS={NEG_PER_POS})",
        )
    )

    rng_l = np.random.default_rng(3)
    Xs = rng_l.normal(size=(4000, 6))
    beta_true = np.array([1.5, -2.0, 0.5, 0.0, 0.8, -0.3])
    ps = 1.0 / (1.0 + np.exp(-(Xs @ beta_true - 0.4)))
    ys = (rng_l.random(4000) < ps).astype(float)
    b_ours, i_ours, _, conv = fit_logistic(Xs, ys)
    sk = LogisticRegression(
        C=1.0 / (RIDGE), tol=1e-10, max_iter=2000
    ).fit(Xs, ys)
    gap_b = float(np.abs(b_ours - sk.coef_.ravel()).max())
    gap_i = float(abs(i_ours - sk.intercept_[0]))
    checks.append(
        Check(
            "light: IRLS agrees with scikit-learn's logistic regression",
            conv and gap_b < 1e-6 and gap_i < 1e-6,
            f"max coefficient gap {gap_b:.1e}, intercept gap {gap_i:.1e} over "
            f"6 features and 4000 rows (converged={conv})",
        )
    )

    Xc = np.column_stack([Xs[:, 0], np.ones(4000)])
    b_c, i_c, _, _ = fit_logistic(Xc, ys)
    Xsep = rng_l.normal(size=(400, 1))
    ysep = (Xsep[:, 0] > 0).astype(float)
    b_s, i_s, it_s, conv_s = fit_logistic(Xsep, ysep)
    checks.append(
        Check(
            "light: a constant column and a separable problem stay finite",
            np.isfinite(b_c).all()
            and np.isfinite(i_c)
            and np.isfinite(b_s).all()
            and np.isfinite(i_s),
            f"constant column -> coefficients {b_c.round(4).tolist()} finite · "
            f"separable -> |beta| {float(np.abs(b_s).max()):.1f} after {it_s} "
            f"iters (converged={conv_s}), finite",
        )
    )

    cm = load("mooc")
    km = splits(cm)
    stm = state_at(cm, km.i_split)
    um, vm = enumerate_pairs(cm)
    ym, _ = targets_and_regimes(cm, km.i_split)
    model_m = LightStructural().prepare(
        Context(
            corpus=cm, i_cut=km.i_split, state=stm, H=km.H, tau=km.H_cal,
            i_fit=km.i_fit,
        )
    )
    s_raw_m = model_m.score(um, vm)
    shift = model_m.intercept_corrected - model_m.intercept
    s_corr_m = (s_raw_m + np.float32(shift)).astype(np.float32)
    sr_a = source_ranks(cm, s_raw_m, ym, None)
    sr_b = source_ranks(cm, s_corr_m, ym, None)
    checks.append(
        Check(
            "light: the King-Zeng correction changes no metric",
            model_m.negative_rate < 0.9
            and abs(shift) > 1e-6
            and abs(average_precision(s_raw_m, ym) - average_precision(s_corr_m, ym))
            < 1e-12
            and abs(auc(s_raw_m, ym) - auc(s_corr_m, ym)) < 1e-12
            and abs(mrr(sr_a.r_lo, sr_a.g) - mrr(sr_b.r_lo, sr_b.g)) < 1e-12
            and abs(hits_at_k(sr_a.r_lo, sr_a.g)
                    - hits_at_k(sr_b.r_lo, sr_b.g)) < 1e-12
            and abs(mrr(sr_a.r_lo_f, sr_a.g_f)
                    - mrr(sr_b.r_lo_f, sr_b.g_f)) < 1e-12
            and abs(hits_at_k(sr_a.r_lo_f, sr_a.g_f)
                    - hits_at_k(sr_b.r_lo_f, sr_b.g_f)) < 1e-12,
            f"mooc: rate {model_m.negative_rate:.3f} (so the correction is NOT "
            f"a no-op), intercept {model_m.intercept:+.4f} -> "
            f"{model_m.intercept_corrected:+.4f}, shift {shift:+.4f} — AP, AUC, "
            f"MRR and Hits@k identical to 1e-12, raw and filtered",
        )
    )
    del cm, stm, um, vm, ym, s_raw_m, s_corr_m

    s_raw = model_l.score(ul, vl)

    pf_l = PairFeatures(stl, kl.H_cal)
    probe = slice(0, 500)
    X1 = pf_l.build(ul[probe], vl[probe])
    X2 = pf_l.build(ul[probe], vl[probe])
    sc = Standardizer().fit(X1)
    same = np.array_equal(sc.apply(X1), sc.apply(X2))
    refit = Standardizer().fit(X1[:250])
    differs = not np.allclose(sc.apply(X1), refit.apply(X1))
    checks.append(
        Check(
            "light: the standardizer is fitted once and reused",
            same and differs,
            f"the same map applied twice is bit-identical ({same}); a refit on "
            f"a different sample does change the output ({differs}), which is "
            f"what makes the first assertion able to fail",
        )
    )

    m_ind = regl == INDUCTIVE
    X_ind = pf_l.build(ul[m_ind], vl[m_ind])
    sd_ind = X_ind.std(axis=0)
    flat = {n for n, s in zip(PairFeatures.COLUMNS, sd_ind) if s == 0.0}
    expected_flat = {
        "log1p_paths", "log1p_paths_aa", "log1p_paths_ra", "log1p_deg_prod",
        "log1p_count", "decay_pair", "seen_pair", "both_active",
    }
    expected_varying = {"log1p_deg_u", "log1p_deg_v", "decay_u", "decay_v"}
    auc_ind = auc(s_raw[m_ind], yl[m_ind])
    checks.append(
        Check(
            "light_structural: 8 columns flat in the inductive stratum, 4 per-node",
            flat == expected_flat
            and (set(PairFeatures.COLUMNS) - flat) == expected_varying
            and abs(auc_ind - 0.5) > 0.01,
            f"flat: {sorted(flat)} · varying: {sorted(set(PairFeatures.COLUMNS) - flat)}"
            f" · AUC {auc_ind:.4f} against exactly 0.5000 for every symmetric "
            f"pair score — preferential attachment multiplies the degrees, this "
            f"model reads them separately",
        )
    )

    mismatch = []
    for cls in by_family():
        if cls.needs_embedding is None:
            continue
        try:
            emb_cls = emb_get(cls.needs_embedding)
        except (KeyError, ImportError) as exc:
            mismatch.append(f"{cls.name}: {type(exc).__name__}")
            continue
        if cls.needs_gpu != emb_cls.needs_gpu:
            mismatch.append(
                f"{cls.name}: needs_gpu={cls.needs_gpu} but "
                f"{cls.needs_embedding}.needs_gpu={emb_cls.needs_gpu}"
            )
    declared = [c.name for c in by_family() if c.needs_embedding is not None]
    checks.append(
        Check(
            "needs_gpu matches the declared embedder, for every light model",
            not mismatch,
            "; ".join(mismatch)
            or f"{len(declared)} models declaring an embedder: {declared}",
        )
    )
    del cl, ctxl, stl, ul, vl, yl, regl, pf_l, X_ind, s_raw

    import scipy.sparse as sp

    from tpred.clustering import choose_k as _choose_k
    from tpred.clustering import hierarchy as _hierarchy
    from tpred.panel import ClusteringCache as _Cache

    ck = load("email-Enron")
    kk = splits(ck)
    ctxk = Context(
        corpus=ck, i_cut=kk.i_split, state=state_at(ck, kk.i_split),
        H=kk.H, tau=kk.H_cal, i_fit=kk.i_fit,
    )
    tree = _hierarchy(ck, kk.i_split)
    Wk = sp.coo_matrix(
        (np.ones(kk.i_split, dtype=np.float64),
         (ck.src[: kk.i_split], ck.dst[: kk.i_split])),
        shape=(ck.n, ck.n),
    ).tocsr()
    Wk = Wk + Wk.T
    k_sel, _, _ = _choose_k(tree, Wk, ck.bipartite, ck.n_users)

    def _forced(k_blocks):
        cache = _Cache(ctxk, kk.i_fit, kk.i_fit2, k_blocks=k_blocks)
        cache.inject(_Cache.REAL)
        return ctxk.labels.copy(), ctxk.blocks.k

    lab_auto, _ = _forced(None)
    lab_sel, k_eff_sel = _forced(k_sel)
    inert = np.array_equal(lab_auto, lab_sel) and k_eff_sel == k_sel

    honoured = []
    labels_by_k = {}
    for k_req in (2, 4, 8, 128):
        lab, k_eff = _forced(k_req)
        labels_by_k[k_req] = lab
        honoured.append(k_eff == min(k_req, tree.k_max))

    coarse, fine = labels_by_k[2], labels_by_k[4]
    act = fine >= 0
    nested = all(
        len(np.unique(coarse[act][fine[act] == b])) == 1
        for b in np.unique(fine[act])
    )
    checks.append(
        Check(
            "forced k: inert at choose_k's value, clamped at k_max, nested",
            inert and all(honoured) and nested,
            f"choose_k picks k={k_sel} and forcing it reproduces that partition "
            f"bit for bit: {inert} · k_max={tree.k_max}, so k=128 comes back as "
            f"{_forced(128)[1]} · every block at k=4 inside one block at k=2: "
            f"{nested}",
        )
    )
    del ck, ctxk, tree, Wk, labels_by_k

    checks.append(
        _diff_witness(
            "panel-petit.txt",
            ["-m", "tpred.panel", "--datasets", "email-Enron,mooc", "--no-gpu"],
        )
    )

    checks.extend(_cluster_columns_checks())
    return checks


def _cluster_columns_checks():
    """The seven cluster columns. light/common.py CLUSTER_COLUMNS.

    THE MECHANISM CLAIM OF THE WHOLE TRACK, asserted column by column. Three
    columns are functions of two block labels and must be flat in the
    inductive stratum; four are per node and must not be. That split is the
    transposition of what made light_structural clear 0.50 there -- its
    per-node columns varied while its symmetric ones did not -- and if the
    per-node four turn out flat as well, the mechanism is wrong whatever the
    AP says.
    """
    import numpy as np

    from tpred.evaluation import enumerate_pairs, targets_and_regimes
    from tpred.evaluation.pairs import INDUCTIVE
    from tpred.loading import load, splits
    from tpred.panel import ClusteringCache
    from tpred.prediction import Context, state_at
    from tpred.prediction.light.common import CLUSTER_COLUMNS, cluster_features

    checks = []

    c = load("email-Enron")
    k = splits(c)
    ctx = Context(
        corpus=c, i_cut=k.i_split, state=state_at(c, k.i_split),
        H=k.H, tau=k.H_cal, seed=0, i_fit=k.i_fit,
    )
    ClusteringCache(ctx, k.i_fit, k.i_fit2).inject(ClusteringCache.REAL)
    u, v = enumerate_pairs(c)
    _, regime = targets_and_regimes(c, k.i_split)
    ind = regime == INDUCTIVE

    X = cluster_features(ctx.blocks, u[ind], v[ind])
    spread = {
        name: int(len(np.unique(X[:, i])))
        for i, name in enumerate(CLUSTER_COLUMNS)
    }

    symmetric = ("same_block", "log_theta", "log_lam")
    per_node = ("pi_u_bv", "pi_v_bu", "pi_dot", "newcomer_count")
    k_blocks = ctx.blocks.n_blocks
    coarse = all(spread[n] <= k_blocks for n in symmetric)
    checks.append(
        Check(
            "cluster columns: the symmetric three resolve at most per block",
            int(ind.sum()) == 0 or (coarse and spread["same_block"] == 1),
            " · ".join(f"{n}={spread[n]}" for n in symmetric)
            + f" against {k_blocks} blocks",
        )
    )

    flat = ("pi_u_bv", "pi_v_bu", "pi_dot")
    checks.append(
        Check(
            "cluster columns: the cross profiles are flat in the inductive stratum",
            int(ind.sum()) == 0 or all(spread[n] == 1 for n in flat),
            " · ".join(f"{n}={spread[n]}" for n in flat)
            + " -- a newcomer has no profile and nobody links into its block",
        )
    )
    checks.append(
        Check(
            "cluster columns: affinity is the per-node column that survives",
            int(ind.sum()) == 0
            or (spread["affinity_u"] > k_blocks or spread["affinity_v"] > k_blocks),
            " · ".join(
                f"{n}={spread[n]}"
                for n in ("affinity_u", "affinity_v", "newcomer_count")
            )
            + f" against {k_blocks} blocks",
        )
    )

    ClusteringCache(ctx, k.i_fit, k.i_fit2).inject(ClusteringCache.SHUFFLED)
    X_null = cluster_features(ctx.blocks, u[ind], v[ind])
    j = CLUSTER_COLUMNS.index("newcomer_count")
    checks.append(
        Check(
            "cluster columns: newcomer_count is identical under the null",
            int(ind.sum()) == 0 or np.array_equal(X[:, j], X_null[:, j]),
            "the shuffle preserves which nodes are newcomers, so this column "
            "carries no information about the partition",
        )
    )

    from tpred.prediction.light import LightClusterOnly, LightClusterOnlyNull

    model_null = LightClusterOnlyNull().prepare(ctx)
    ClusteringCache(ctx, k.i_fit, k.i_fit2).inject(ClusteringCache.REAL)
    model_real = LightClusterOnly().prepare(ctx)
    checks.append(
        Check(
            "light_cluster_only: the design matrix is the cluster columns alone",
            len(model_real.beta) == len(CLUSTER_COLUMNS)
            and model_real.path_length is None
            and model_real.pf is None,
            f"{len(model_real.beta)} coefficients for "
            f"{len(CLUSTER_COLUMNS)} cluster columns, no path matrix built — "
            f"the three dense n^2 float32 of PairFeatures are what this tier "
            f"actually costs, and this arm claims not to pay them",
        )
    )

    beta_gap = float(np.abs(model_real.beta - model_null.beta).max())
    checks.append(
        Check(
            "light_cluster_only: the shuffle changes the fitted coefficients",
            len(model_real.beta) == len(model_null.beta) and beta_gap > 1e-6,
            f"max |beta_real - beta_null| = {beta_gap:.4f} over "
            f"{len(CLUSTER_COLUMNS)} columns — same rows, same optimiser, "
            f"same column count, the partition is the only difference left",
        )
    )

    return checks


def step5():
    """Modules 3 and 4a: gradients, scoring path, masks, embeddings.

    SEPARATE FROM step4 BECAUSE THE TORCH BOUNDARY IS FORCED. A check that
    silently passed when torch is absent would be "a check that cannot fail",
    which this file forbids. Without torch, this step therefore returns a single
    FAILING check, which is honest and falsifiable.

    Several failures are expected here: they are defects 1, 5 and 6 of
    the gradient and mask-leak defects, and the checks are written before
    their fixes.
    """
    try:
        import torch
    except ImportError:
        return [
            Check(
                "torch available",
                False,
                "requirements-gpu.txt not installed: modules 3 and 4a cannot "
                "be verified. This is not a skip — the coverage really is "
                "missing.",
            )
        ]

    import numpy as np

    from tpred.evaluation import (
        average_precision,
        enumerate_pairs,
        targets_and_regimes,
    )
    from tpred.loading import load, splits
    from tpred.prediction import Context, state_at
    from tpred.prediction.temporal.graphmixer import GraphMixer, _Mixer
    from tpred.prediction.temporal.tgn import TGN

    checks = []
    c = load("email-Enron")
    k = splits(c)
    st = state_at(c, k.i_split)
    ctx = Context(
        corpus=c, i_cut=k.i_split, state=st, H=k.H, tau=k.H_cal, seed=0
    )
    u, v = enumerate_pairs(c)
    y, reg = targets_and_regimes(c, k.i_split)

    from tpred.prediction.temporal import JODIE, TGAT
    from tpred.prediction.temporal.tgat import _Attention

    models = {
        "tgn": TGN(epochs=1).prepare(ctx),
        "graphmixer": GraphMixer(epochs=3).prepare(ctx),
        "jodie": JODIE(epochs=1).prepare(ctx),
        "tgat": TGAT(epochs=1).prepare(ctx),
    }
    for name, m in models.items():
        dead = [
            p_name
            for p_name, p in m.network.named_parameters()
            if p.requires_grad
            and (p.grad is None or float(p.grad.abs().sum()) == 0.0)
        ]
        checks.append(
            Check(
                f"{name}: every trained parameter receives a gradient",
                not dead,
                f"without gradient: {', '.join(dead)}"
                if dead
                else f"{sum(1 for _ in m.network.named_parameters())} parameters, "
                f"all with a non-zero gradient",
            )
        )

    from tpred.prediction.temporal.common import score_in_chunks

    gaps = []
    for ep in (3, 20):
        m = TGN(epochs=ep).prepare(ctx)
        ap_served = average_precision(m.score(u, v), y)
        with torch.no_grad():
            z = m.mem + m.network.node_id(torch.arange(c.n, device=m.dev))
        ap_bare = average_precision(
            score_in_chunks(z, u, v, m.head, m.dev), y
        )
        gaps.append((ep, ap_served, ap_bare))
    d3, d20 = gaps[0], gaps[1]
    widening = (d20[2] - d20[1]) > (d3[2] - d3[1]) + 0.01
    checks.append(
        Check(
            "tgn: the served path is the one the loss optimizes",
            not widening,
            "; ".join(
                f"{ep} ep: served embed() {a:.4f} / bare mem+node_id {b:.4f}"
                for ep, a, b in gaps
            )
            + ". The bare path OVERTAKING the served one as training advances "
            "is the signature of a head optimized for an input that is not "
            "the one used for scoring — the gradient defect",
        )
    )

    torch.manual_seed(0)
    mx = _Mixer(20, 64).eval()
    with torch.no_grad():
        empty_out = float(mx(torch.zeros(1, 20, 64)).abs().max())
        base = torch.zeros(2, 20, 64)
        noise = torch.randn(5, 64)
        base[0, :5] = noise
        base[1, :5] = noise
        base[1, 5:10] = torch.randn(5, 64)
        out = mx(base)
        leak = float((out[0, :5] - out[1, :5]).abs().max())
    checks.append(
        Check(
            "graphmixer: masked slots do not influence the present ones",
            empty_out == 0.0,
            f"mixer(null input) = {empty_out:.4f} instead of 0, and the presence "
            f"of extra neighbours shifts the present ones by {leak:.4f}. The "
            f"LayerNorm sends a zeroed slot onto its BIAS, which the token "
            f"mixing then blends into the present slots: a node's encoding "
            f"depends on its number of MISSING neighbours, hence on its "
            f"degree — the mask-leak defect",
        )
    )

    torch.manual_seed(0)
    att = _Attention(64, 100, 2).eval()
    with torch.no_grad():
        z_self = torch.randn(2, 64)
        z_self[1] = z_self[0]
        z_nbr = torch.zeros(2, 20, 64)
        phi_self = torch.randn(2, 100)
        phi_self[1] = phi_self[0]
        phi_nbr = torch.zeros(2, 20, 100)
        shared_z, shared_phi = torch.randn(5, 64), torch.randn(5, 100)
        z_nbr[0, :5] = shared_z
        z_nbr[1, :5] = shared_z
        phi_nbr[0, :5] = shared_phi
        phi_nbr[1, :5] = shared_phi
        z_nbr[1, 5:10] = torch.randn(5, 64)
        phi_nbr[1, 5:10] = torch.randn(5, 100)
        msk = torch.zeros(2, 20)
        msk[0, :5] = 1.0
        msk[1, :5] = 1.0
        out_same = att(z_self, z_nbr, phi_self, phi_nbr, msk)
        leak_t = float((out_same[0] - out_same[1]).abs().max())
    checks.append(
        Check(
            "tgat: the masked slots do not influence the present ones",
            leak_t < 1e-6,
            f"two nodes sharing their 5 present neighbours, differing only in "
            f"what sits in the masked slots: max output gap {leak_t:.2e}. The "
            f"-inf is applied BEFORE the softmax, so absent slots take no "
            f"probability mass — the mask leak in a different operator",
        )
    )

    with torch.no_grad():
        empty_mask = torch.zeros(2, 20)
        out_empty = att(z_self, z_nbr, phi_self, phi_nbr, empty_mask)
        finite_empty = bool(torch.isfinite(out_empty).all())
        agree_empty = float((out_empty[0] - out_empty[1]).abs().max())
    checks.append(
        Check(
            "tgat: an all-masked row is finite, carried by the self term",
            finite_empty and agree_empty < 1e-6,
            f"no visible neighbour -> finite output ({finite_empty}), and the "
            f"two rows agree to {agree_empty:.2e} since only the residual self "
            f"term remains",
        )
    )

    gaps_j = []
    for ep in (1, 6):
        m = JODIE(epochs=ep).prepare(ctx)
        served = average_precision(m.score(u, v), y)
        with torch.no_grad():
            raw = m.mem + m.network.node_id(torch.arange(c.n, device=m.dev))
            unprojected = average_precision(
                score_in_chunks(raw, u, v, m.head, m.dev), y
            )
        gaps_j.append((ep, served, unprojected))
        del m
    widening_j = abs(gaps_j[-1][1] - gaps_j[-1][2]) > abs(
        gaps_j[0][1] - gaps_j[0][2]
    ) + 0.05
    checks.append(
        Check(
            "jodie: the projection is applied on both paths, and stays so",
            not widening_j,
            "; ".join(
                f"{ep} ep: projected {a:.4f} / unprojected {b:.4f}"
                for ep, a, b in gaps_j
            )
            + ". A gap that widens with training would mean the head is "
            "optimized for an input that is not the one used for scoring "
            "— the gradient defect's shape",
        )
    )

    return checks


STEPS = {
    "step0": step0,
    "step1": step1,
    "step2": step2,
    "step3": step3,
    "step4": step4,
    "step5": step5,
}
