"""Exact cross-validated loss: the expectation over every train/test split.

autoreject scores a candidate (a peak-to-peak threshold, or a pair of
``consensus`` and ``n_interpolate``) by comparing the median of the test epochs
with the mean of the kept train epochs, averaged over a few splits. This module
averages the squared error over all possible splits instead. The average is
computed exactly, so there is nothing to draw and no ``random_state``.

Fix one channel and one time point, and ``n`` epochs with values ``x`` (they
enter the median) and ``z`` (they enter the mean; the interpolated data when
selecting ``n_interpolate``, ``x`` itself otherwise). Let the test set be
uniform among the subsets of odd size ``m = 2 * h + 1``, and sort the epochs by
``x``:

- The median is the epoch of rank ``r`` with probability
  ``C(r, h) * C(n - 1 - r, h) / C(n, m)``.
- Given ``r``, the ``h`` lower and the ``h`` upper test epochs are independent
  uniform subsets of the ranks below and above ``r``.
- Let ``p`` and ``u`` be the number of kept epochs below and above ``r``. The
  numbers ``a`` and ``b`` of them that are in the test set are hypergeometric.
  The median epoch is itself in the test set, so the train mean is taken over
  ``p + u - a - b`` epochs.
- Given ``r``, ``a`` and ``b``, the train sum is the sum of two samples drawn
  without replacement, whose mean and variance are known.

The expected squared error is therefore a finite sum. Expanding the square
leaves a few constants for each ``(r, p, u)``, which depend on counts only and
are shared by all channels and time points. Computing them takes a time
proportional to ``n ** 4``.

Splits that leave no kept train epoch are excluded, i.e., the expectation is
conditional on a non-empty train set.

See Celisse & Robin (2008), https://doi.org/10.1016/j.csda.2007.10.002, for
exact leave-p-out cross-validation in another setting.
"""
# License: BSD-3-Clause

from contextlib import contextmanager
from math import ceil, lgamma
from threading import Lock

import numba as nb
import numpy as np

from joblib import effective_n_jobs

# The test size used for the thresholds, and for the other parameters with cv=5
_TEST_SIZE = 0.2
# Terms with a smaller log-probability are dropped. This has to be compared with
# the square of the ratio between the largest artifact and the clean signal:
# exp(-70) keeps the error negligible for ratios up to about 1e12.
_LOG_NEGLIGIBLE = -70.
# Losses closer than this (relative) are tied, and the first candidate wins.
# Rounding errors, about 1e-15, depend on the order of the epochs, and would
# otherwise decide between candidates whose losses are mathematically equal.
_TIE_RTOL = 1e-10
_N_CONST = 6
_lock = Lock()


def _njit(**kwargs):
    """Compile with numba, and cache the result if a directory is writable."""
    def decorator(func):
        try:
            return nb.njit(cache=True, **kwargs)(func)
        except RuntimeError:  # e.g., a read-only installation and home
            return nb.njit(**kwargs)(func)
    return decorator


@contextmanager
def _numba_threads(n_jobs):
    """Limit the number of threads (the results do not depend on it).

    One thread at a time can enter: numba's default threading layer aborts the
    process if two of them run parallel code concurrently.
    """
    with _lock:
        before = nb.get_num_threads()
        nb.set_num_threads(max(1, min(effective_n_jobs(n_jobs), before)))
        try:
            yield
        finally:
            nb.set_num_threads(before)


def _odd_test_size(n):
    """Get the largest odd integer not above a fifth of n, rounded up."""
    m = ceil(round(_TEST_SIZE * n, 9))
    return max(1, m if m % 2 else m - 1)


def _first_minimum(loss, ch_type=None):
    """Get the flat index of the first loss that is tied with the minimum."""
    flat = np.ravel(loss)
    low = flat.min()
    if not np.isfinite(low):
        where = '' if ch_type is None else ' for the %s channels' % ch_type
        raise ValueError('No candidate has a finite loss%s: each of them '
                         'rejects all the epochs, or has a consensus that is '
                         'not above n_interpolate.' % where)
    return int(np.argmax(flat <= low * (1. + _TIE_RTOL)))


def _check_input(n, m, *arrays):
    # a NaN sorts as the largest value and would yield a finite, wrong loss
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError('The data must be finite.')
    if n < 2:
        raise ValueError('The exact cross-validation needs at least 2 epochs, '
                         'got %d.' % n)
    if m % 2 == 0 or not 1 <= m < n:
        raise ValueError('The test size must be odd and between 1 and %d, '
                         'got %d.' % (n - 1, m))


def _log_factorials(n):
    return np.array([lgamma(i + 1) for i in range(n + 1)])


def _median_rank_law(n, m, lf):
    """Get the ranks the test median can take, and their probabilities."""
    h = m // 2
    r = np.arange(h, n - h)

    def log_comb(a, b):
        return lf[a] - lf[b] - lf[a - b]

    log_w = log_comb(r, h) + log_comb(n - 1 - r, h) - log_comb(n, m)
    keep = log_w > _LOG_NEGLIGIBLE
    return r[keep].astype(np.int64), np.exp(log_w[keep])


@_njit()
def _hypergeometric(pop, kept, h, lf, out):  # pragma: no cover
    """Set out[a] = P(a kept epochs among h drawn from pop), get the range."""
    lo = max(0, h - (pop - kept))
    hi = min(h, kept)
    base = lf[pop] - lf[h] - lf[pop - h]
    first, last = -1, -1
    for a in range(lo, hi + 1):
        lp = (lf[kept] - lf[a] - lf[kept - a] + lf[pop - kept] - lf[h - a] -
              lf[pop - kept - h + a] - base)
        if lp > _LOG_NEGLIGIBLE:
            out[a] = np.exp(lp)
            if first < 0:
                first = a
            last = a
    return first, last


@_njit()
def _constants(n, h, r, w, lf):  # pragma: no cover
    """Get the constants for every (p, u) at median rank r, times w.

    The sum over b depends on a through d = p - a only, so it is computed once
    for each (d, u) and reused by every p. The innermost loops run over
    contiguous memory, to be vectorized.
    """
    below, above = r, n - 1 - r
    F = np.zeros((below + 1, 5, above + 1))
    acc = np.empty((5, below + 1))
    pr = np.empty(h + 1)
    for u in range(above + 1):
        b0, b1 = _hypergeometric(above, u, h, lf, pr)
        acc[:] = 0.
        for b in range(b0, b1 + 1):
            k = u - b
            q = pr[b]
            v = b * k / u if u else 0.
            for d in range(1 if k == 0 else 0, below + 1):
                i2 = q / (d + k) / (d + k)
                acc[0, d] += q
                acc[1, d] += i2
                acc[2, d] += k * i2
                acc[3, d] += k * k * i2
                acc[4, d] += v * i2
        for c in range(5):
            for d in range(below + 1):
                F[d, c, u] = acc[c, d]
    out = np.empty((below + 1, above + 1, _N_CONST))
    row = np.empty((_N_CONST, above + 1))
    for p in range(below + 1):
        a0, a1 = _hypergeometric(below, p, h, lf, pr)
        row[:] = 0.
        for a in range(a0, a1 + 1):
            d = p - a
            q = pr[a] * w
            v = q * a * d / p if p else 0.
            f = F[d]
            for u in range(above + 1):
                row[0, u] += q * f[0, u]  # P(non-empty train set)
                row[1, u] += q * d * d * f[1, u]
                row[2, u] += q * d * f[2, u]
                row[3, u] += q * f[3, u]
                row[4, u] += v * f[1, u]
                row[5, u] += q * f[4, u]
        for u in range(above + 1):
            for c in range(_N_CONST):
                out[p, u, c] = row[c, u]
    return out


@nb.njit(inline='always')
def _quadratic(c, x, mp, sp, p, mu, su, u):  # pragma: no cover
    """Get the expected squared error from the constants and the moments."""
    vp = sp / (p - 1) if p > 1 else 0.
    vu = su / (u - 1) if u > 1 else 0.
    # with means relative to the median, the terms in x vanish
    mp -= x
    mu -= x
    return (c[1] * mp * mp + 2. * c[2] * mp * mu + c[3] * mu * mu +
            c[4] * vp + c[5] * vu)


@_njit(parallel=True)
def _thresh_kernel(xg, rank, n_ch, h, ranks, w, lf):  # pragma: no cover
    """Get the loss for each median rank, channel and candidate threshold.

    The columns of xg and rank, both (n_ch * n_times, n), are the epochs sorted
    by peak-to-peak, so each candidate adds one epoch to the kept ones.
    """
    n_coord, n = xg.shape
    n_t = n_coord // n_ch
    part = np.zeros((len(ranks), n_ch, n))
    mass = np.zeros((len(ranks), n))
    for i in nb.prange(len(ranks)):
        r = ranks[i]
        table = _constants(n, h, r, w[i], lf)
        for ch in range(n_ch):
            for t in range(n_t):
                d = ch * n_t + t
                x = 0.
                for g in range(n):
                    if rank[d, g] == r:
                        x = xg[d, g]
                        break
                p = u = 0
                mp = sp = mu = su = 0.  # running means and sums of squares
                for g in range(n):
                    v = xg[d, g]
                    if rank[d, g] < r:
                        p += 1
                        e = v - mp
                        mp += e / p
                        sp += e * (v - mp)
                    elif rank[d, g] > r:
                        u += 1
                        e = v - mu
                        mu += e / u
                        su += e * (v - mu)
                    part[i, ch, g] += _quadratic(
                        table[p, u], x, mp, sp, p, mu, su, u)
                    if d == 0:
                        mass[i, g] = table[p, u, 0]
    return part, mass


def _exact_thresh_loss(X, m=None):
    """Get the exact expected squared error of the channel-level thresholds.

    Parameters
    ----------
    X : array, shape (n_epochs, n_channels, n_times)
        The data, including the interpolated copies of the epochs, if any.
    m : int | None
        The (odd) number of test epochs. If None, about a fifth of the epochs.

    Returns
    -------
    threshes : array, shape (n_channels, n_epochs)
        The candidate thresholds: the sorted peak-to-peaks of each channel.
    loss : array, shape (n_channels, n_epochs)
        The loss of each candidate, in squared units of the data.
    """
    X = np.asarray(X, dtype=np.float64)
    n, n_ch, n_t = X.shape
    m = _odd_test_size(n) if m is None else m
    _check_input(n, m, X)
    lf = _log_factorials(n)
    ranks, w = _median_rank_law(n, m, lf)
    ptp = np.ptp(X, axis=2)
    order = np.argsort(ptp, axis=0, kind='stable')
    threshes = np.take_along_axis(ptp, order, axis=0).T
    xg = np.take_along_axis(X, order[:, :, None], axis=0)
    xg = np.ascontiguousarray(xg.transpose(1, 2, 0).reshape(n_ch * n_t, n))
    rank = np.argsort(np.argsort(xg, axis=1, kind='stable'), axis=1,
                      kind='stable')
    part, mass = _thresh_kernel(xg, rank.astype(np.int32), n_ch, m // 2, ranks,
                                w, lf)
    # summed here, in a fixed order, not to depend on the number of threads
    with np.errstate(divide='ignore', invalid='ignore'):
        loss = part.sum(axis=0) / n_t / mass.sum(axis=0)
    loss[~np.isfinite(loss)] = np.inf
    for ch in range(n_ch):  # equal candidates keep the same epochs
        last = np.searchsorted(threshes[ch], threshes[ch], side='right') - 1
        loss[ch] = loss[ch, last]
    return threshes, loss


def _exact_threshes(X, n_jobs=1):
    """Get the channel-level thresholds with the lowest exact loss."""
    with _numba_threads(n_jobs):
        threshes, loss = _exact_thresh_loss(X)
    return [thresh[_first_minimum(this_loss)]
            for thresh, this_loss in zip(threshes, loss)]


@_njit(parallel=True)
def _tables(n, h, ranks, w, totals, lf):  # pragma: no cover
    """Get the constants for p + u in totals, as [rank, total, p]."""
    out = np.zeros((len(ranks), len(totals), n + 1, _N_CONST))
    for i in nb.prange(len(ranks)):
        r = ranks[i]
        full = _constants(n, h, r, w[i], lf)
        for j in range(len(totals)):
            for p in range(max(0, totals[j] - (n - 1 - r)),
                           min(r, totals[j]) + 1):
                out[i, j, p] = full[p, totals[j] - p]
    return out


@_njit(parallel=True)
def _consensus_kernel(xs, zs, keep, col, ranks, tab):  # pragma: no cover
    """Get the loss of each channel and time point for one set of kept epochs."""
    n_coord, n = xs.shape
    out = np.zeros(n_coord)
    for d in nb.prange(n_coord):
        cp = np.zeros(n + 1, np.int64)
        m1 = np.zeros((2, n + 1))
        ss = np.zeros((2, n + 1))
        cu = np.zeros(n + 1, np.int64)
        for i in range(n):  # moments of the kept epochs below each rank
            cp[i + 1], m1[0, i + 1], ss[0, i + 1] = cp[i], m1[0, i], ss[0, i]
            if keep[d, i]:
                cp[i + 1] += 1
                e = zs[d, i] - m1[0, i]
                m1[0, i + 1] += e / cp[i + 1]
                ss[0, i + 1] += e * (zs[d, i] - m1[0, i + 1])
        for i in range(n - 1, -1, -1):  # and of the ones from each rank on
            cu[i], m1[1, i], ss[1, i] = cu[i + 1], m1[1, i + 1], ss[1, i + 1]
            if keep[d, i]:
                cu[i] += 1
                e = zs[d, i] - m1[1, i + 1]
                m1[1, i] += e / cu[i]
                ss[1, i] += e * (zs[d, i] - m1[1, i])
        acc = 0.
        for i in range(len(ranks)):
            r = ranks[i]
            p, u = cp[r], cu[r + 1]
            acc += _quadratic(
                tab[i, col[1] if keep[d, r] else col[0], p], xs[d, r],
                m1[0, r], ss[0, r], p, m1[1, r + 1], ss[1, r + 1], u)
        out[d] = acc
    return out


class _ExactConsensusLoss:
    """Exact expected squared error of sets of kept epochs.

    Parameters
    ----------
    X : array, shape (n_epochs, n_channels, n_times)
        The data before interpolation, whose test median is the target.
    keep : array of bool, shape (n_consensus, n_epochs)
        The epochs kept with each consensus value.
    m : int | None
        The (odd) number of test epochs. If None, about a fifth of the epochs.
    n_jobs : int
        The number of threads.
    """

    def __init__(self, X, keep, m=None, n_jobs=1):
        X = np.asarray(X, dtype=np.float64)
        self.keep = np.asarray(keep, dtype=bool)
        self.n_jobs = n_jobs
        self.n = n = len(X)
        self.m = _odd_test_size(n) if m is None else m
        _check_input(n, self.m, X)
        self.lf = _log_factorials(n)
        self.ranks, w = _median_rank_law(n, self.m, self.lf)
        X = X.reshape(n, -1)
        self.order = np.argsort(X, axis=0, kind='stable')
        self.xs = self._sort(X)
        self.sizes = self.keep.sum(axis=1)
        # The median epoch is never in the train set: p + u is the number of
        # kept epochs if it is rejected, and one less if it is kept.
        self.totals = np.unique(np.concatenate(
            [self.sizes, np.maximum(self.sizes - 1, 0)])).astype(np.int64)
        with _numba_threads(n_jobs):
            self.tab = _tables(
                n, self.m // 2, self.ranks, w, self.totals, self.lf)

    def _sort(self, X):
        return np.ascontiguousarray(
            np.take_along_axis(X, self.order, axis=0).T)

    def _p_empty(self, size):
        """Get the probability that all the kept epochs are test epochs."""
        lf, m, n = self.lf, self.m, self.n
        if size == 0:
            return 1.
        if size > m:
            return 0.
        return float(np.exp(lf[n - size] - lf[m - size] - lf[n] + lf[m]))

    def __call__(self, X_interp):
        """Get the loss, shape (n_consensus,), for the interpolated data.

        It is infinite where no epoch is kept.
        """
        X_interp = np.asarray(X_interp, dtype=np.float64)
        _check_input(self.n, self.m, X_interp)
        zs = self._sort(X_interp.reshape(self.n, -1))
        loss = np.full(len(self.keep), np.inf)
        done = dict()  # consensus values keeping the same epochs
        for idx, (keep, size) in enumerate(zip(self.keep, self.sizes)):
            p_empty = self._p_empty(int(size))
            if p_empty >= 1.:
                continue
            first = done.setdefault(keep.tobytes(), idx)
            if first != idx:
                loss[idx] = loss[first]
                continue
            col = np.searchsorted(self.totals, [size, max(size - 1, 0)])
            flags = np.ascontiguousarray(keep[self.order].T)
            with _numba_threads(self.n_jobs):
                per_coord = _consensus_kernel(
                    self.xs, zs, flags, col, self.ranks, self.tab)
            loss[idx] = per_coord.mean() / (1. - p_empty)
        return loss
