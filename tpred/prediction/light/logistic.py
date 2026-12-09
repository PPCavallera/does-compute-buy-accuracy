import numpy as np

RIDGE = 1e-6
MAX_ITER = 25
TOL = 1e-8


def fit_logistic(X, y, weights=None, ridge=RIDGE, max_iter=MAX_ITER, tol=TOL):
    """Newton-Raphson / IRLS. Returns (beta, intercept, iters, converged).

    The intercept is fitted as an explicit extra column of ones rather than
    centred away, because the light tier needs it: King-Zeng corrects exactly
    that coefficient, and a centred fit would have nowhere to apply the
    correction.

    `converged` is returned rather than raised on. An exactly separable
    problem -- which the inductive stratum can produce once the embedding
    columns are in -- drives the coefficients to infinity, and stopping on
    MAX_ITER with a finite answer is better than either diverging or refusing.
    step 4 holds both cases.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).ravel()
    n, f = X.shape
    if len(y) != n:
        raise ValueError(f"incompatible sizes: {X.shape} and {y.shape}")
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64)

    design = np.empty((n, f + 1))
    design[:, :f] = X
    design[:, f] = 1.0

    beta = np.zeros(f + 1)
    converged = False
    iters = 0
    for iters in range(1, max_iter + 1):
        eta = design @ beta
        p = 1.0 / (1.0 + np.exp(-np.clip(eta, -30.0, 30.0)))
        s = np.maximum(p * (1.0 - p), 1e-10) * w
        grad = design.T @ (w * (y - p)) - ridge * beta
        hess = design.T @ (design * s[:, None]) + ridge * np.eye(f + 1)
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            break
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            converged = True
            break

    return beta[:f], float(beta[f]), iters, converged


class Standardizer:
    """Per-column mu and sd, fitted ONCE and reused.

    THE FEATURE MAP MUST BE THE SAME FUNCTION AT BOTH CUTS. The light tier
    fits its coefficients on features built at the inner cut and applies them
    to features built at the outer cut; refitting mu and sd on the second
    would make those two different functions, and a coefficient learned
    against one scale would be applied to another. step 4 asserts the
    bit-identity of the two paths on identical input, which is what catches a
    refit.
    """

    def __init__(self):
        self.mu = None
        self.sd = None

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.mu = X.mean(axis=0)
        sd = X.std(axis=0)
        sd[sd == 0] = 1.0
        self.sd = sd
        return self

    def apply(self, X):
        if self.mu is None:
            raise RuntimeError("standardizer not fitted")
        return (np.asarray(X, dtype=np.float64) - self.mu) / self.sd
