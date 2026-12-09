def fmt_int(n):
    """Integer with spaces as the thousands separator."""
    return f"{n:,}".replace(",", " ")


def fmt_bytes(n):
    """On-disk size in B / KB / MB / GB."""
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
