import numpy as np


def king_zeng_correction(intercept, negative_rate):
    """Remove the subsampling effect from the intercept bias.

    `negative_rate` is the fraction of negatives actually kept. At 1.0 the
    correction is zero, which is the right property.
    """
    if not 0 < negative_rate <= 1:
        raise ValueError(f"rate outside ]0, 1]: {negative_rate}")
    return intercept - np.log(negative_rate)


def isotonic_regression(x, y):
    """Isotonic regression by pool adjacent violators, in O(n log n).

    Returns the sorted abscissae and the fitted values, to be interpolated
    afterwards.
    """
    order = np.argsort(x, kind="stable")
    xs, ys = np.asarray(x, float)[order], np.asarray(y, float)[order]

    sums, weights = [], []
    for v in ys:
        sums.append(v)
        weights.append(1.0)
        while len(sums) > 1 and sums[-2] / weights[-2] > sums[-1] / weights[-1]:
            s, p = sums.pop(), weights.pop()
            sums[-1] += s
            weights[-1] += p

    values = np.empty(len(ys))
    i = 0
    for s, p in zip(sums, weights):
        values[i : i + int(p)] = s / p
        i += int(p)
    return xs, values


class Calibrator:
    """Fitted on a validation window, applied afterwards.

    Deliberately separate from the Predictor interface: this is not a model but
    a transformation applied to a model's output.
    """

    def __init__(self):
        self.xs = None
        self.ys = None

    def fit(self, scores, y, negative_rate=1.0):
        self.negative_rate = negative_rate
        self.xs, self.ys = isotonic_regression(scores, np.asarray(y, float))
        return self

    def apply(self, scores):
        if self.xs is None:
            raise RuntimeError("calibrator not fitted")
        p = np.interp(scores, self.xs, self.ys)
        if self.negative_rate < 1.0:
            odds = p / np.maximum(1.0 - p, 1e-12)
            odds = odds * self.negative_rate
            p = odds / (1.0 + odds)
        return p.astype(np.float32)
