from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Splits:
    i_fit: int
    i_split: int
    t_fit: float
    t_split: float
    H: float
    H_cal: float
    clamped: bool

    @property
    def imbalance(self):
        """Calibration mass / test mass. 1.0 would be ideal."""
        return (self.i_split - self.i_fit) / max(1, self.m_test)

    m_test: int = 0

    i_fit2: int = 0

    def describe(self):
        mark = " (clamped)" if self.clamped else ""
        return (
            f"i_fit={self.i_fit} i_split={self.i_split} "
            f"H={self.H / 86400:.2f} d H_cal={self.H_cal / 86400:.2f} d{mark} "
            f"imbalance={self.imbalance:.2f}x"
        )


def splits(corpus, q=0.80):
    """Place both cuts. `q` is the event quantile of t_split."""
    t = corpus.t
    m = len(t)
    if m < 10:
        raise ValueError(f"{corpus.name}: {m} events, too few to cut")

    i_split = int(q * m)
    t_split = float(t[i_split])
    H = float(t[-1]) - t_split
    if H <= 0:
        raise ValueError(
            f"{corpus.name}: test window of zero duration — "
            f"{m - i_split} events share the final timestamp"
        )

    H_cal = min(H, t_split / 2)
    clamped = H_cal < H
    t_fit = t_split - H_cal

    i_fit = int(np.searchsorted(t, t_fit, side="left"))
    if i_fit < 2:
        raise ValueError(
            f"{corpus.name}: empty fitting window (i_fit={i_fit}) despite "
            f"the clamping — the stream is too concentrated for this split"
        )

    i_fit2 = int(np.searchsorted(t, max(t_fit - H_cal, 0.0), side="left"))
    if i_fit2 < 2 or i_fit2 >= i_fit:
        i_fit2 = 0

    return Splits(
        i_fit=i_fit,
        i_split=i_split,
        t_fit=t_fit,
        t_split=t_split,
        H=H,
        H_cal=H_cal,
        clamped=clamped,
        m_test=m - i_split,
        i_fit2=i_fit2,
    )
