import argparse
import sys

from ..loading import ORDER
from ..prediction.base import FAMILY_ORDER
from ..report import Report, run_path
from . import ERROR, MEMORY, panel, requested_families, torch_state
from .render import render_latex, render_markdown, render_summary, render_text


def _split_list(s):
    return [x.strip() for x in s.split(",") if x.strip()]


def main():
    p = argparse.ArgumentParser(description=(
        "Run the panel: 8 datasets, 19 predictors, 4 strata, one row per "
        "cell. With no argument, the full grid as text. Every run also "
        "writes a timestamped file under runs/ carrying its own "
        "provenance header."
        ))
    p.add_argument("--datasets", type=_split_list, default=None,
                   help=f"default: the {len(ORDER)} in the registry")
    p.add_argument("--families", type=_split_list, default=None,
                   help=", ".join(FAMILY_ORDER))
    p.add_argument("--models", type=_split_list, default=None,
                   help="fine selection, takes precedence over --families")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-gpu", action="store_true",
                   help="skip the needs_gpu models")
    p.add_argument("--chrono", action="store_true",
                   help="t_prepare and t_score columns")
    p.add_argument("--memory", action="store_true",
                   help="peak_mb column ; mutually exclusive with --chrono")
    p.add_argument("--filtered", action="store_true",
                   help="mrr_f and hits_f columns, TGB's filtered convention")
    p.add_argument("--markdown", action="store_true",
                   help="tables as markdown instead of plain text")
    p.add_argument("--latex", action="store_true",
                   help="tabular body, one dataset, for a LaTeX table")
    p.add_argument("--latex-dataset", default="email-Enron",
                   help="dataset of the --latex recap table")
    args = p.parse_args()

    if args.chrono and args.memory:
        p.error(
            "--chrono and --memory are mutually exclusive: tracemalloc costs "
            "~2x in wall time, so both together make the stopwatch wrong. "
            "Do two passes."
        )

    quiet = args.markdown or args.latex
    datasets = args.datasets or list(ORDER)
    all_rows = []
    seen = 0

    try:
        families = requested_families(args.families, args.models)
    except ValueError as exc:
        p.error(str(exc))

    _, cuda = torch_state()
    report = Report(
        run_path("panel", [
            "-".join(datasets) if args.datasets else f"all{len(ORDER)}",
            "filtered" if args.filtered else "",
            "chrono" if args.chrono else "",
            "memory" if args.memory else "",
            "markdown" if args.markdown else "",
            "latex" if args.latex else "",
            "-".join(args.models or args.families or []),
        ]),
        extra={"seed": args.seed, "cuda": cuda, "datasets": ", ".join(datasets)},
    )

    with report:
        try:
            stream = panel(
                datasets,
                args.data_dir,
                families=args.families,
                models=args.models,
                seed=args.seed,
                no_gpu=args.no_gpu,
                chrono=args.chrono,
                memory=args.memory,
            )
            for header, rows in stream:
                seen += 1
                all_rows.extend(rows)
                block = render_text(header, rows, chrono=args.chrono,
                                    memory=args.memory,
                                    filtered=args.filtered)
                report.write(block)
                if not quiet:
                    print(block)
        except (ValueError, KeyError) as exc:
            p.error(str(exc))

        if args.markdown:
            block = render_markdown(all_rows, seen, chrono=args.chrono,
                                    families=families)
            report.write(block)
            print(block)
        if args.latex:
            block = render_latex(all_rows, args.latex_dataset)
            report.write(block)
            print(block)
        summary = render_summary(all_rows, seen, families)
        report.write(summary)
        if not quiet:
            print(summary)

        broken = {r.model for r in all_rows if r.status in (MEMORY, ERROR)}
        if broken:
            line = f"{len(broken)} model(s) failed: {', '.join(sorted(broken))}"
            report.write(line)
            if not quiet:
                print(line)

    if broken:
        sys.exit(1)


if __name__ == "__main__":
    main()
