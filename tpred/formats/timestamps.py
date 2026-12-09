import datetime as dt

UNIX_RANGE = (6e8, 2e9)


def guess_timescale(t_min, t_max):
    """Divisor bringing timestamps back to seconds: 1.0 or 1000.0.

    Two signatures betray milliseconds: a bound too large for a Unix epoch in
    seconds, or an absurd duration once read as seconds (none of these datasets
    spans more than a century). The second is indispensable for zero-normalized
    datasets, where absolute magnitude says nothing.

    To be used for cross-checking only: the pipeline goes through an explicit
    per-dataset divisor, and keeps this function solely as a counter-check. A
    silent heuristic is what made contact-high-school report 0.0042 days
    instead of 4.2079.
    """
    span_as_seconds_years = (t_max - t_min) / 86400 / 365.25
    return 1000.0 if abs(t_max) > 1e12 or span_as_seconds_years > 100 else 1.0


def fmt_span(t_min, t_max):
    """Render the span readably, guessing both unit and epoch.

    We only date in absolute terms when the bounds fall within a plausible Unix
    range; otherwise we limit ourselves to the relative duration.
    """
    scale = guess_timescale(t_min, t_max)
    t_min, t_max = t_min / scale, t_max / scale

    days = (t_max - t_min) / 86400
    span = f"{days:.1f} d" if days < 400 else f"{days / 365.25:.1f} y"

    if not (UNIX_RANGE[0] < t_min <= t_max < UNIX_RANGE[1]):
        return f"{span} (relative origin)"

    start = dt.datetime.fromtimestamp(t_min, dt.UTC).date()
    end = dt.datetime.fromtimestamp(t_max, dt.UTC).date()
    return f"{span} ({start} -> {end})"
