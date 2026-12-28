"""Constants of the exact loss of sets of kept epochs, with numba.

Fix the rank of the test median. Among the ``p`` kept epochs below it, ``a`` are
test epochs and ``d = p - a`` are train epochs. Among the ``u`` kept epochs above
it, these numbers are ``b`` and ``k = u - b``. With ``K = d + k``, the expected
squared error is a combination of the squared means and of the variances of the
kept epochs on both sides, whose constants are::

    E[d ** 2 / K ** 2], E[d * k / K ** 2], E[k ** 2 / K ** 2],
    E[a * d / K ** 2] / p, E[b * k / K ** 2] / u

The sum over all the values of ``a`` and ``b`` takes most of the time if there are
many epochs. If ``K`` is concentrated around its mean, the constants are computed
from the series of ``1 / K ** 2`` in the centered moments of ``a`` and ``b``, as in
_numba_pruning, and otherwise from the sum over both counts.
"""
# License: BSD-3-Clause

import numba as nb
import numpy as np

from ._numba import _N_CONST, _njit, hypergeometric
from ._numba_pruning import _centered_moments, _drawn_variance
from ._pruning_constants import (BINOMIAL, CONVERGED, MAX_REL_VAR, MIN_MEAN,
                                 ORDER)

# From this number of epochs on, the series is faster, moments included.
_MIN_SERIES = 200


@_njit(fastmath={'reassoc', 'contract', 'nsz'})
def _by_sum(below, above, p, u, h, inv2, pa, pb, lf, out):  # pragma: no cover
    """Set the constants, from the sum over both numbers of test epochs.

    The additions can be reordered, for the innermost loop to be vectorized.
    """
    a0, a1 = hypergeometric(below, p, h, lf, pa)
    b0, b1 = hypergeometric(above, u, h, lf, pb)
    for a in range(a0, a1 + 1):
        d = p - a
        s0 = s1 = s2 = s3 = 0.
        for b in range(b0, b1 + 1):
            k = u - b
            i2 = pb[b] * inv2[d + k]
            s0 += i2
            s1 += k * i2
            s2 += k * k * i2
            s3 += b * k * i2
        out[0] += pa[a] * d * d * s0
        out[1] += pa[a] * d * s1
        out[2] += pa[a] * s2
        if p > 0:
            out[3] += pa[a] * a * d / p * s0
        if u > 0:
            out[4] += pa[a] * s3 / u


@_njit(fastmath={'reassoc', 'contract', 'nsz'})
def _by_series(p, u, mean_a, mean_b, moments_a, moments_b, binomial,
               out):  # pragma: no cover
    """Set the same constants, if K is close enough to its mean."""
    mean_d, mean_k = p - mean_a, u - mean_b
    inverse = 1. / (mean_d + mean_k)
    scale, small = inverse * inverse, 0
    # E[x ** i * y ** j * (x + y) ** order], with x = a - E[a], y = b - E[b]
    for order in range(ORDER):  # the moments stop at ORDER + 1
        e00 = e10 = e01 = e20 = e11 = e02 = 0.
        for i in range(order + 1):
            j = order - i
            x0 = binomial[order, i] * moments_a[i]
            x1 = binomial[order, i] * moments_a[i + 1]
            x2 = binomial[order, i] * moments_a[i + 2]
            y0, y1, y2 = moments_b[j], moments_b[j + 1], moments_b[j + 2]
            e00 += x0 * y0
            e10 += x1 * y0
            e01 += x0 * y1
            e20 += x2 * y0
            e11 += x1 * y1
            e02 += x0 * y2
        weight = (order + 1) * scale
        t0 = weight * (mean_d * mean_d * e00 - 2. * mean_d * e10 + e20)
        t1 = weight * (mean_d * mean_k * e00 - mean_k * e10 - mean_d * e01 +
                       e11)
        t2 = weight * (mean_k * mean_k * e00 - 2. * mean_k * e01 + e02)
        out[0] += t0
        out[1] += t1
        out[2] += t2
        t3 = t4 = 0.
        if p > 0:
            t3 = weight / p * (mean_a * mean_d * e00 +
                               (mean_d - mean_a) * e10 - e20)
            out[3] += t3
        if u > 0:
            t4 = weight / u * (mean_b * mean_k * e00 +
                               (mean_k - mean_b) * e01 - e02)
            out[4] += t4
        scale *= inverse
        if (abs(t0) <= CONVERGED * abs(out[0]) and
                abs(t1) <= CONVERGED * abs(out[1]) and
                abs(t2) <= CONVERGED * abs(out[2]) and
                abs(t3) <= CONVERGED * abs(out[3]) and
                abs(t4) <= CONVERGED * abs(out[4])):
            small += 1
            if small == 2:
                break
        else:
            small = 0


@_njit(parallel=True)
def _tables(n, h, ranks, w, totals, moments, binomial, lf):  # pragma: no cover
    """Compute the tables, with the series if there are moments."""
    out = np.zeros((len(ranks), len(totals), n + 1, _N_CONST))
    inv2 = np.zeros(n + 1)  # splits without any kept train epoch are left out
    for size in range(1, n + 1):
        inv2[size] = 1. / size / size
    for i in nb.prange(len(ranks)):
        below, above = ranks[i], n - 1 - ranks[i]
        pa, pb = np.empty(h + 1), np.empty(h + 1)
        for j in range(len(totals)):
            total = totals[j]
            for p in range(max(0, total - above), min(below, total) + 1):
                u = total - p
                mean_a = h * p / below if p else 0.
                mean_b = h * u / above if u else 0.
                mean = total - mean_a - mean_b
                var = (_drawn_variance(below, p, h) +
                       _drawn_variance(above, u, h))
                this = out[i, j, p]
                if len(moments) and (mean >= MIN_MEAN or (
                        mean > 0.5 and var <= MAX_REL_VAR * mean * mean)):
                    _by_series(p, u, mean_a, mean_b,
                               moments[below - ranks[0], p],
                               moments[above - ranks[0], u], binomial, this)
                else:
                    _by_sum(below, above, p, u, h, inv2, pa, pb, lf, this)
                for c in range(_N_CONST):
                    this[c] *= w[i]
    return out


def tables(n, h, ranks, w, totals, lf):
    """Get the constants of the loss for some numbers of kept epochs.

    Parameters
    ----------
    n : int
        The number of epochs.
    h : int
        The number of test epochs on each side of their median.
    ranks, w : array, shape (n_ranks,)
        The law of the rank of the test median.
    totals : array of int, shape (n_totals,)
        The numbers p + u of kept epochs, except for the median.
    lf : array, shape (n + 1,)
        The logarithms of the factorials.

    Returns
    -------
    constants : array, shape (n_ranks, n_totals, n + 1, 5)
        The constants for each p, times w.
    """
    if n >= _MIN_SERIES:
        pops = np.arange(ranks[0], n - ranks[0])
        moments = _centered_moments(pops, n, h, lf)
    else:
        moments = np.zeros((0, 1, 1))
    return _tables(n, h, ranks, w, totals, moments, BINOMIAL, lf)
