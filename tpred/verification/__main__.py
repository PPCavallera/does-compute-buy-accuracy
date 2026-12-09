import argparse
import sys

from ..report import Report, run_path
from .steps import STEPS


def main():
    parser = argparse.ArgumentParser(description=(
        "Run the verification harness: falsifiable numeric checks, step0 "
        "to step5. Prints a PASS/FAIL table and exits non-zero on the "
        "first failure. Three failures are expected and named in their "
        "own detail lines."
        ))
    parser.add_argument(
        "step",
        nargs="?",
        choices=sorted(STEPS) + ["all"],
        default="all",
        help="step to verify",
    )
    args = parser.parse_args()

    names = sorted(STEPS) if args.step == "all" else [args.step]
    failures = 0

    report = Report(run_path("verification", [args.step]),
                    extra={"step": args.step})

    with report:
        def emit(line):
            print(line)
            report.write(line)

        for name in names:
            fn = STEPS[name]
            title = (fn.__doc__ or "").strip().splitlines()[0]
            emit(f"\n=== {name} — {title}")
            for c in fn():
                mark = "PASS" if c.ok else "FAIL"
                emit(f"  [{mark}] {c.name}")
                if c.detail:
                    for line in c.detail.splitlines():
                        emit(f"           {line}")
                failures += not c.ok

        emit("")
        emit(f"{failures} check(s) failed" if failures else "all checks pass")

    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
