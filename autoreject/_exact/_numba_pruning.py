"""Exact threshold selection for many epochs, with numba.

Computing the loss of all the candidate thresholds takes a time that grows with
the square of the number of epochs. Here, most candidates are first ruled out
with bounds of their loss, for a time proportional to the number of epochs, and
the exact loss is computed for the remaining ones only.

Fix one channel, one time point, and a set of ``g`` kept epochs with mean ``mu``
and variance ``S2``. Let ``M`` be the median of the test epochs, ``K`` the number
of kept train epochs, and ``Y`` their mean. Given ``K``, the kept train epochs
are a uniform subset of the kept epochs, hence the expected squared error::

    E[(Y - M) ** 2] = (mu - E[M]) ** 2 + S2 * (E[1 / K] - 1 / g)
                      + Var[M] - 2 * Cov[Y, M]

Only the covariance depends on more than the moments of the kept epochs. It is
the sum over the kept epochs of ``(x - mu) * E[(M - E[M]) * in_train / K]``.
Replacing ``1 / K`` by its mean gives an approximation that is updated in constant
time when an epoch is added, and the Cauchy-Schwarz inequality bounds the error.
A candidate whose lower bound is above the upper bound of another one cannot be
the minimum.

For the remaining candidates, the covariance is a sum over the median ranks. It
needs the expectation of ``1 / K`` and of products with it, for two independent
hypergeometric counts. If ``K`` is concentrated around its mean, they are
computed from a series in the centered moments of the counts, and otherwise from
the sum over both counts.

The loss of one remaining candidate takes longer than the loss of one candidate
of a channel whose candidates are all computed, which share most of their work.
A channel that keeps too many candidates, or costly ones, therefore has the
loss of all its candidates computed, see ``_whole_channels``.
"""
# License: BSD-3-Clause

import numba as nb
import numpy as np

from ._common import median_rank_law
from ._numba import _njit, all_losses
from ._pruning_constants import (BINOMIAL, CONVERGED, MARGIN, MAX_REL_VAR,
                                 MIN_MEAN, NEGLIGIBLE, ORDER)

# What the exact loss of one remaining candidate costs, in candidates of a
# channel whose candidates are all computed: with its sums tabulated, from the
# series, and from the sum over both counts, for size ** 2 / SUM_COST. Measured
# on an Apple M4 Max; they only decide which of two exact computations is run.
TABULATED_COST = 1.5
SERIES_COST = 11.
SUM_COST = 10.

# The sums for fewer kept epochs than this are tabulated, and shared by all the
# channels and time points.
N_TABULATED = 36


@_njit()
def _probability(pop, kept, h, a, lf):  # pragma: no cover
    """Get P(a kept epochs among h drawn from pop)."""
    if a > kept or h - a > pop - kept:
        return 0.
    return np.exp(lf[kept] - lf[a] - lf[kept - a] + lf[pop - kept] -
                  lf[h - a] - lf[pop - kept - h + a] -
                  lf[pop] + lf[h] + lf[pop - h])


@_njit()
def _train_size_law(n, m, lf):  # pragma: no cover
    """Get what the bounds need about K, for each number g of kept epochs.

    Returns
    -------
    inverse : array, shape (n,)
        The mean of 1 / K, given that K is not zero.
    spread : array, shape (n,)
        The mean of K * (1 - K / g) * (1 / K - inverse) ** 2.
    empty : array, shape (n,)
        The probability that K is zero.
    """
    inverse, spread, empty = np.zeros(n), np.zeros(n), np.zeros(n)
    prob = np.empty(m + 1)
    for g in range(1, n + 1):
        lo, hi = max(0, m - (n - g)), min(m, g)
        total = 0.
        for a in range(lo, hi + 1):
            prob[a] = _probability(n, g, m, a, lf)
            if a == g:
                empty[g - 1] = prob[a]
            else:
                total += prob[a]
                inverse[g - 1] += prob[a] / (g - a)
        if total == 0.:
            continue
        inverse[g - 1] /= total
        for a in range(lo, min(hi, g - 1) + 1):
            k = g - a
            spread[g - 1] += (prob[a] / total * k * (1. - k / g) *
                              (1. / k - inverse[g - 1]) ** 2)
    return inverse, spread, empty


@_njit()
def _weighted_mean(xs, ranks, w):  # pragma: no cover
    """Get the mean of the test median, from the sorted values."""
    mean = total = 0.
    for i in range(len(ranks)):
        mean += w[i] * xs[ranks[i]]
        total += w[i]
    return mean / total


@_njit(parallel=True)
def _bounds(xg, n_ch, h, ranks, w, inverse, spread, empty):  # pragma: no cover
    """Rank the epochs, and bound the loss of each channel and candidate.

    The columns of xg, shape (n_ch * n_times, n), are the epochs sorted by
    peak-to-peak, so each candidate adds one epoch to the kept ones.
    """
    n_coord, n = xg.shape
    n_t = n_coord // n_ch
    rank = np.empty((n_coord, n), np.int32)
    lower, upper = np.zeros((n_ch, n)), np.zeros((n_ch, n))
    for ch in nb.prange(n_ch):
        # covariance of the median with each epoch being a train epoch, by rank
        cov = np.empty(n)
        for d in range(ch * n_t, (ch + 1) * n_t):
            by_value = np.argsort(xg[d], kind='mergesort')
            xs = xg[d][by_value]
            for r in range(n):
                rank[d, by_value[r]] = r
            # around the median value: a large offset would cost precision
            center = xs[n // 2]
            xs -= center
            mean = _weighted_mean(xs, ranks, w)
            var = 0.
            for i in range(len(ranks)):
                var += w[i] * (xs[ranks[i]] - mean) ** 2
            i, acc = len(ranks) - 1, 0.
            for r in range(n - 1, -1, -1):  # medians above the epoch
                cov[r] = acc
                if i >= 0 and ranks[i] == r:
                    inside = 1. - h / r if r else 1.
                    acc += w[i] * (xs[r] - mean) * inside
                    i -= 1
            i, acc = 0, 0.
            for r in range(n):  # medians below the epoch
                cov[r] += acc
                if i < len(ranks) and ranks[i] == r:
                    inside = 1. - h / (n - 1 - r) if r < n - 1 else 1.
                    acc += w[i] * (xs[r] - mean) * inside
                    i += 1

            mu = square = mean_cov = cross = 0.  # running moments
            for g in range(n):
                v, c = xg[d, g] - center - mean, cov[rank[d, g]]
                e = v - mu
                mu += e / (g + 1)
                square += e * (v - mu)
                mean_cov += (c - mean_cov) / (g + 1)
                cross += e * (c - mean_cov)
                s2 = square / g if g else 0.
                own = mu * mu + s2 * max(0., inverse[g] - 1. / (g + 1))
                if empty[g] > NEGLIGIBLE:
                    low = (np.sqrt(own) -
                           np.sqrt(var / max(1e-300, 1. - empty[g])))
                    lower[ch, g] += max(0., low) ** 2 / n_t
                    upper[ch, g] = np.inf
                else:
                    middle = own + var - 2. * inverse[g] * cross
                    error = 2. * np.sqrt(var * s2 * spread[g])
                    lower[ch, g] += (middle - error) / n_t
                    upper[ch, g] += (middle + error) / n_t
    return rank, lower, upper


@_njit(parallel=True)
def _centered_moments(pops, n, h, lf):  # pragma: no cover
    """Get E[(a - E[a]) ** j], as [pop, kept, j], for a kept among h drawn.

    The probabilities are computed by ratios, outwards from the mode.
    """
    out = np.zeros((len(pops), n + 1, ORDER + 2))
    for i in nb.prange(len(pops)):
        pop = pops[i]
        for kept in range(pop + 1):
            rest = pop - kept
            lo, hi = max(0, h - rest), min(h, kept)
            mean = h * kept / pop if pop else 0.
            mode = min(hi, max(lo, int(mean)))
            top = _probability(pop, kept, h, mode, lf)
            moments = out[i, kept]
            a, q = mode, top
            while a >= lo and q > 1e-32:
                power = q
                for j in range(ORDER + 2):
                    moments[j] += power
                    power *= a - mean
                q *= a * (rest - h + a) / ((kept - a + 1.) * (h - a + 1.))
                a -= 1
            a, q = mode, top
            while a < hi and q > 1e-32:
                q *= (kept - a) * (h - a) / ((a + 1.) * (rest - h + a + 1.))
                a += 1
                power = q
                for j in range(ORDER + 2):
                    moments[j] += power
                    power *= a - mean
            total = moments[0]
            for j in range(ORDER + 2):
                moments[j] /= total
    return out


@_njit()
def _shares_by_sum(below, above, p, u, h, lf):  # pragma: no cover
    """Get P(K > 0), and the mean shares of K on both sides of the median.

    There are p kept epochs among the ones below the median, and u above. The
    shares are the fractions of the kept train epochs, or 0 if there is none.
    """
    some = share_p = share_u = 0.
    for a in range(min(h, p) + 1):
        prob_a = _probability(below, p, h, a, lf)
        if prob_a == 0.:
            continue
        for b in range(min(h, u) + 1):
            k = p + u - a - b
            if k == 0:
                continue
            q = prob_a * _probability(above, u, h, b, lf)
            some += q
            share_p += q * (p - a) / k
            share_u += q * (u - b) / k
    return some, share_p, share_u


@_njit()
def _shares_by_series(mean_p, mean_k, moments_p, moments_u,
                      binomial):  # pragma: no cover
    """Get the same as _shares_by_sum, if K is close enough to its mean."""
    share_p, scale, small = 0., 1. / mean_k, 0
    for j in range(ORDER + 1):
        term = 0.
        for i in range(j + 1):
            term += (binomial[j, i] * moments_u[j - i] *
                     (mean_p * moments_p[i] - moments_p[i + 1]))
        term *= scale
        share_p += term
        scale /= mean_k
        small = small + 1 if abs(term) <= CONVERGED * abs(share_p) else 0
        if small == 2:
            break
    return 1., share_p, 1. - share_p


@_njit(parallel=True)
def _tabulate_shares(n, h, ranks, lf):  # pragma: no cover
    """Tabulate _shares_by_sum for few kept epochs, as [rank, p, u]."""
    out = np.zeros((len(ranks), N_TABULATED, N_TABULATED, 3))
    for i in nb.prange(len(ranks)):
        below, above = ranks[i], n - 1 - ranks[i]
        for p in range(min(N_TABULATED - 1, below) + 1):
            for u in range(min(N_TABULATED - 1 - p, above) + 1):
                out[i, p, u] = _shares_by_sum(below, above, p, u, h, lf)
    return out


@_njit()
def _drawn_variance(pop, kept, h):  # pragma: no cover
    """Get the variance of the number of kept epochs among h drawn."""
    if kept == 0:
        return 0.
    return (kept * h / pop * (1. - h / pop) * (pop - kept) / max(1, pop - 1))


@_njit(parallel=True)
def _losses(xg, rank, n_ch, channels, sizes, h, ranks, w, inverse, moments,
            table, binomial, lf):  # pragma: no cover
    """Get the exact loss of some candidates, given as (channel, size)."""
    n_coord, n = xg.shape
    n_t = n_coord // n_ch
    out = np.empty((len(sizes), n_t))
    first_pop = ranks[0]
    for job in nb.prange(len(sizes) * n_t):
        i, t = job // n_t, job % n_t
        d, size = channels[i] * n_t + t, sizes[i]
        xs, keep = np.empty(n), np.zeros(n, np.bool_)
        for g in range(n):
            xs[rank[d, g]] = xg[d, g]
            keep[rank[d, g]] = g < size
        xs -= xs[n // 2]
        xs -= _weighted_mean(xs, ranks, w)
        mu = square = 0.
        k = 0
        for r in range(n):
            if keep[r]:
                k += 1
                e = xs[r] - mu
                mu += e / k
                square += e * (xs[r] - mu)
        s2 = square / (size - 1) if size > 1 else 0.

        p, sum_p, nxt = 0, 0., 0  # kept epochs below the median rank
        some = var = cross = 0.
        for r in range(n):
            if nxt < len(ranks) and ranks[nxt] == r:
                x, above = xs[r], n - 1 - r
                u, sum_u = size - p, size * mu - sum_p
                if keep[r]:
                    u, sum_u = u - 1, sum_u - x
                if size < N_TABULATED:
                    z, share_p, share_u = table[nxt, p, u]
                else:
                    mean_p = p - h * p / r if p else 0.
                    mean_k = mean_p + (u - h * u / above if u else 0.)
                    var_k = (_drawn_variance(r, p, h) +
                             _drawn_variance(above, u, h))
                    if mean_k >= MIN_MEAN or (
                            mean_k > 0.5 and
                            var_k <= MAX_REL_VAR * mean_k * mean_k):
                        z, share_p, share_u = _shares_by_series(
                            mean_p, mean_k, moments[r - first_pop, p],
                            moments[above - first_pop, u], binomial)
                    else:
                        z, share_p, share_u = _shares_by_sum(
                            r, above, p, u, h, lf)
                some += w[nxt] * z
                var += w[nxt] * z * x * x
                if p:
                    cross += w[nxt] * x * share_p * sum_p / p
                if u:
                    cross += w[nxt] * x * share_u * sum_u / u
                nxt += 1
            if keep[r]:
                p += 1
                sum_p += xs[r]
        out[i, t] = (mu * mu + s2 * (inverse[size - 1] - 1. / size) +
                     (var - 2. * cross) / some)
    return out


def candidate_losses(xg, rank, n_ch, channels, sizes, h, ranks, w, inverse,
                     moments, lf):
    """Get the exact loss of some candidates, given as (channel, size)."""
    if len(sizes) and sizes.min() < N_TABULATED:
        table = _tabulate_shares(xg.shape[1], h, ranks, lf)
    else:
        table = np.zeros((1, 1, 1, 3))
    return _losses(xg, rank, n_ch, channels, sizes, h, ranks, w, inverse,
                   moments, table, BINOMIAL, lf).mean(axis=1)


def _whole_channels(channels, sizes, n_ch, n, m):
    """Get the channels whose candidates are all computed.

    Some channels keep many candidates after the bounds, or candidates with
    few kept epochs, the costly ones. The exact loss of those that remain then
    takes longer than the loss of all the candidates of the channel, which
    share most of their work.
    """
    cost = np.where(sizes * (1. - m / n) >= MIN_MEAN, SERIES_COST,
                    sizes * sizes / SUM_COST)
    cost[sizes < N_TABULATED] = TABULATED_COST
    return np.nonzero(np.bincount(channels, cost, minlength=n_ch) > n)[0]


def pruned_loss(xg, last, m, lf):
    """Get the exact loss of the candidates that can be the best ones.

    Parameters
    ----------
    xg : array, shape (n_channels * n_times, n_epochs)
        The data, with the epochs of each channel sorted by peak-to-peak.
    last : array, shape (n_channels, n_epochs)
        The last epoch kept by each candidate, see sort_epochs.
    m : int
        The (odd) number of test epochs.
    lf : array, shape (n_epochs + 1,)
        The logarithms of the factorials.

    Returns
    -------
    loss : array, shape (n_channels, n_epochs)
        The loss of each candidate, or infinity where another candidate is
        certain to have a lower loss. A channel has the loss of all its
        candidates when that is faster to compute.
    """
    n_ch, n = last.shape
    h = m // 2
    ranks, w = median_rank_law(n, m, lf)
    inverse, spread, empty = _train_size_law(n, m, lf)
    rank, lower, upper = _bounds(
        xg, n_ch, h, ranks, w, inverse, spread, empty)
    lower = np.take_along_axis(lower, last, axis=1)
    upper = np.take_along_axis(upper, last, axis=1)
    possible = lower <= upper.min(axis=1, keepdims=True) * (1. + MARGIN)
    # equal candidates keep the same epochs, and are computed once
    channels, positions = np.nonzero(possible & (last == np.arange(n)))
    whole = _whole_channels(channels, positions + 1, n_ch, n, m)
    few = ~np.isin(channels, whole)
    pops = np.arange(ranks[0], n - ranks[0])
    moments = _centered_moments(pops, n, h, lf)
    loss = np.full((n_ch, n), np.inf)
    loss[channels[few], positions[few]] = candidate_losses(
        xg, rank, n_ch, channels[few], positions[few] + 1, h, ranks, w,
        inverse, moments, lf)
    if len(whole):
        n_t = len(xg) // n_ch
        rows = (whole[:, None] * n_t + np.arange(n_t)).ravel()
        centered, row_rank = xg[rows], rank[rows]
        # around the median value: a large offset would cost precision
        centered -= centered[row_rank == n // 2][:, None]
        loss[whole] = all_losses(
            centered, row_rank, len(whole), m, ranks, w, lf)
    return np.take_along_axis(loss, last, axis=1)
