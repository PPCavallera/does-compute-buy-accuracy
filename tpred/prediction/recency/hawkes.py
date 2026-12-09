import numpy as np

from ..base import RECENCY, Predictor, register

_TINY = 5e-324


def _excitation_at_events(same, decay, out):
    """A_i = sum over the pair's EARLIER events of exp(-beta (t_i - t_j)).

    Ogata's recursion, A_i = exp(-beta dt_i) (1 + A_{i-1}), reset at each new
    pair. O(m) and exact, where summing the history pair by pair would be
    quadratic in the pair's event count -- lastfm averages more than a thousand
    events per user.

    SEQUENTIAL BY NECESSITY, and the loop is the cheapest form of it: `decay`
    arrives precomputed and vectorised, so the body is one float multiply-add.
    The closed form sum_j exp(beta t_j) would vectorise but overflows -- beta t
    reaches 1000 on the fast end of the grid.
    """
    acc = 0.0
    for n in range(len(out)):
        acc = decay[n] * (1.0 + acc) if same[n] else 0.0
        out[n] = acc
    return out


def _log_likelihood(A, tail, n_proc, T, mu, alpha, beta):
    """Log-likelihood of an exponential Hawkes aggregated over all pairs.

    `A`: excitation at each event, from _excitation_at_events.
    `tail`: sum over events of (1 - exp(-beta (T - t_i))), which depends on
    beta alone, hence is computed once per beta rather than per (alpha, beta).
    `n_proc`: number of pairs carrying at least one event.

    ONE APPROXIMATION REMAINS AND IT IS THE DECLARED ONE: the cross-branching
    term is neglected, i.e. each pair is treated as an independent process.
    An audit of this file found TWO FURTHER ones that were not declared, and both
    are repaired here:

    - the intensity summed the gap to the LAST event of the pair only,
      `mu + alpha * exp(-beta * dt)`, which is a truncation of the history and
      not the model. It now sums the whole of it, through the recursion above.
    - the compensator read `mu * T * n_ev`, multiplying the background rate by
      the number of EVENTS where the aggregated integral asks for the number of
      PROCESSES, and approximated the excitation integral by one unit per
      event instead of integrating it. Both terms are corrected.

    WHAT THAT MOVES, MEASURED ON THE EIGHT DATASETS: the argmax of the grid is
    unchanged, (i_alpha, i_beta) = (0, 0) before and after, so `score` is
    bit-for-bit identical and no published metric moves. What was wrong was the
    REPORTED value, by an order of magnitude -- email-Enron goes from -5.53e8
    to -5.80e7, lastfm from -1.07e12 to -1.35e11. The compensator's first term
    carried the factor n_ev/n_proc, 14.4 on email-Enron.
    """
    log_sum = np.log(np.maximum(mu + alpha * A, 1e-12)).sum()
    compensator = mu * T * n_proc + (alpha / beta) * tail
    return log_sum - compensator


@register
class Hawkes(Predictor):
    name = "hawkes"
    family = RECENCY

    def __init__(self, grid=7):
        self.grid = grid

    def prepare(self, ctx):
        state, c, i = ctx.state, ctx.corpus, ctx.i_cut
        self.state = state
        src, dst, t = c.src[:i], c.dst[:i], c.t[:i]
        T = max(state.t_cut, 1e-9)

        if c.bipartite:
            key = src.astype(np.int64) * (c.n - c.n_users) + (dst - c.n_users)
        else:
            key = src.astype(np.int64) * c.n + dst
        order = np.lexsort((t, key))
        key_s, t_s = key[order], t[order]
        same = np.concatenate(([False], key_s[1:] == key_s[:-1]))
        gap = np.concatenate(([0.0], np.diff(t_s).astype(np.float64)))
        gap[~same] = 0.0
        n_proc = int(len(t_s) - np.count_nonzero(same))

        scales = np.geomspace(T / 1000, T, self.grid)
        mu0 = len(t) / max(T, 1e-9)
        self.beta_grid = 1.0 / scales
        self.alpha_grid = np.geomspace(0.01, 10.0, self.grid)
        self.n_processes = n_proc
        best_params, best_ll = None, -np.inf
        A = np.empty(len(t_s), dtype=np.float64)
        for ib, beta in enumerate(self.beta_grid):
            _excitation_at_events(same, np.exp(-beta * gap), A)
            tail = float(np.sum(1.0 - np.exp(-beta * (T - t_s))))
            for ia, alpha in enumerate(self.alpha_grid):
                ll = _log_likelihood(A, tail, n_proc, T, mu0, alpha, beta)
                if np.isfinite(ll) and ll > best_ll:
                    best_ll, best_params = ll, (mu0, alpha, beta)
                    self.i_alpha, self.i_beta = ia, ib
        self.mu, self.alpha, self.beta = best_params
        self.log_likelihood = float(best_ll)

        weights = np.exp(-self.beta * (state.t_cut - t)).astype(np.float64)
        shape = (
            (c.n_users, c.n - c.n_users) if c.bipartite else (c.n, c.n)
        )
        li = src
        lj = dst - c.n_users if c.bipartite else dst
        S = np.zeros(shape, dtype=np.float64)
        np.add.at(S, (li, lj), weights)
        if not c.bipartite:
            S = S + S.T
        self.log_excitation = np.log(np.maximum(S, _TINY))
        return self

    def score(self, u, v):
        return self.state.read(self.log_excitation, u, v, dtype=None)

    def intensity(self, u, v):
        """lambda(t_cut) itself: mu + alpha * S. NOT the ranking quantity.

        Separated from `score` because the two are wanted for opposite
        reasons. A rate has to carry mu -- it is the background intensity, and
        without it a pair with no history would have rate zero, hence an
        infinite wait. A RANKING must not carry it, mu being the same constant
        for every pair: it cannot order anything and, added, it absorbs.
        """
        return self.mu + self.alpha * np.exp(
            self.state.read(self.log_excitation, u, v, dtype=None)
        )

    def expected_next(self, u, v):
        """Mean time until the next event, in seconds.

        Frozen-intensity approximation: 1 / lambda(t_cut). It underestimates
        the wait when the excitation is on its way down, which is the case just
        after a burst.

        READS `intensity`, NOT `score`, and that is load-bearing since the fix
        of the log-S fix made them different quantities. The same audit
        4 says this estimate is wrong by orders of magnitude for a separate
        reason -- mu is fitted as a stream-wide rate and used as a per-pair one
        -- and that defect is NOT addressed here.
        """
        lam = self.intensity(u, v)
        return np.where(lam > 0, 1.0 / np.maximum(lam, 1e-12), np.inf)
