"""Exact cross-validated loss with numba, on the CPU."""
# License: BSD-3-Clause

from contextlib import contextmanager
from threading import RLock

import numba as nb
import numpy as np

from joblib import effective_n_jobs

from ._common import (LOG_NEGLIGIBLE, BaseConsensusLoss, check_data,
                      log_factorials, median_rank_law, sort_epochs, used_mass)

_N_CONST = 5
# From this number of epochs on, including the interpolated copies, ruling out
# most thresholds before computing their loss is faster than computing them all.
_MIN_PRUNED = 200
_lock = RLock()


def check_device():
    """Check nothing: any computer has a CPU."""


def _njit(**kwargs):
    """Compile with numba, and cache the result if a directory is writable."""
    def decorator(func):
        try:
            return nb.njit(cache=True, **kwargs)(func)
        except RuntimeError:  # e.g., a read-only installation and home
            return nb.njit(**kwargs)(func)
    return decorator


@contextmanager
def numba_threads(n_jobs):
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


@_njit()
def hypergeometric(pop, kept, h, lf, out):  # pragma: no cover
    """Set out[a] = P(a kept epochs among h drawn from pop), get the range."""
    lo = max(0, h - (pop - kept))
    hi = min(h, kept)
    base = lf[pop] - lf[h] - lf[pop - h]
    first, last = -1, -1
    for a in range(lo, hi + 1):
        lp = (lf[kept] - lf[a] - lf[kept - a] + lf[pop - kept] - lf[h - a] -
              lf[pop - kept - h + a] - base)
        if lp > LOG_NEGLIGIBLE:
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
    F = np.zeros((below + 1, 4, above + 1))
    acc = np.empty((4, below + 1))
    pr = np.empty(h + 1)
    for u in range(above + 1):
        b0, b1 = hypergeometric(above, u, h, lf, pr)
        acc[:] = 0.
        for b in range(b0, b1 + 1):
            k = u - b
            q = pr[b]
            v = b * k / u if u else 0.
            for d in range(1 if k == 0 else 0, below + 1):
                i2 = q / (d + k) / (d + k)
                acc[0, d] += i2
                acc[1, d] += k * i2
                acc[2, d] += k * k * i2
                acc[3, d] += v * i2
        for c in range(4):
            for d in range(below + 1):
                F[d, c, u] = acc[c, d]
    out = np.empty((below + 1, above + 1, _N_CONST))
    row = np.empty((_N_CONST, above + 1))
    for p in range(below + 1):
        a0, a1 = hypergeometric(below, p, h, lf, pr)
        row[:] = 0.
        for a in range(a0, a1 + 1):
            d = p - a
            q = pr[a] * w
            v = q * a * d / p if p else 0.
            f = F[d]
            for u in range(above + 1):
                row[0, u] += q * d * d * f[0, u]
                row[1, u] += q * d * f[1, u]
                row[2, u] += q * f[2, u]
                row[3, u] += v * f[0, u]
                row[4, u] += q * f[3, u]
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
    return (c[0] * mp * mp + 2. * c[1] * mp * mu + c[2] * mu * mu +
            c[3] * vp + c[4] * vu)


@_njit(parallel=True)
def _thresh_kernel(xg, rank, n_ch, h, ranks, w, lf):  # pragma: no cover
    """Get the loss for each median rank, channel and candidate threshold.

    The columns of xg and rank, both (n_ch * n_times, n), are the epochs sorted
    by peak-to-peak, so each candidate adds one epoch to the kept ones.
    """
    n_coord, n = xg.shape
    n_t = n_coord // n_ch
    part = np.zeros((len(ranks), n_ch, n))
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
    return part


def thresh_loss(X, m=None, n_jobs=1):
    """Get the exact expected squared error of the channel-level thresholds.

    Parameters
    ----------
    X : array, shape (n_epochs, n_channels, n_times)
        The data, including the interpolated copies of the epochs, if any.
    m : int | None
        The (odd) number of test epochs. If None, about a fifth of the epochs.
    n_jobs : int
        The number of threads.

    Returns
    -------
    threshes : array, shape (n_channels, n_epochs)
        The candidate thresholds: the sorted peak-to-peaks of each channel.
    loss : array, shape (n_channels, n_epochs)
        The loss of each candidate, in squared units of the data. With many
        epochs, it is infinite for the candidates that are certain not to have
        the lowest loss.
    """
    X, m = check_data(X, m)
    n, n_ch, n_t = X.shape
    lf = log_factorials(n)
    ranks, w = median_rank_law(n, m, lf)
    order, threshes, last = sort_epochs(X)
    xg = np.take_along_axis(X, order[:, :, None], axis=0)
    xg = np.ascontiguousarray(xg.transpose(1, 2, 0).reshape(n_ch * n_t, n))
    if n >= _MIN_PRUNED:
        from ._numba_pruning import pruned_loss
        with numba_threads(n_jobs):
            return threshes, pruned_loss(xg, last, m, lf)
    by_value = np.argsort(xg, axis=1, kind='stable')
    rank = np.argsort(by_value, axis=1, kind='stable')
    # around the median value: a large offset would cost precision
    xg -= np.take_along_axis(xg, by_value[:, n // 2:n // 2 + 1], axis=1)
    with numba_threads(n_jobs):
        part = _thresh_kernel(
            xg, rank.astype(np.int32), n_ch, m // 2, ranks, w, lf)
    # summed here, in a fixed order, not to depend on the number of threads
    loss = (part.sum(axis=0) / n_t /
            used_mass(n, m, np.arange(1, n + 1), lf))
    return threshes, np.take_along_axis(loss, last, axis=1)


@_njit(parallel=True, fastmath={'reassoc', 'contract', 'nsz'})
def tables(n, h, ranks, w, totals, lf):  # pragma: no cover
    """Get the constants for p + u in totals only, as [rank, total, p].

    The additions can be reordered, for the innermost loop to be vectorized.
    """
    out = np.zeros((len(ranks), len(totals), n + 1, _N_CONST))
    inv2 = np.zeros(n + 1)  # splits without any kept train epoch are left out
    for size in range(1, n + 1):
        inv2[size] = 1. / size / size
    for i in nb.prange(len(ranks)):
        r = ranks[i]
        above = n - 1 - r
        pa, pb = np.empty(h + 1), np.empty(h + 1)
        for j in range(len(totals)):
            for p in range(max(0, totals[j] - above), min(r, totals[j]) + 1):
                u = totals[j] - p
                a0, a1 = hypergeometric(r, p, h, lf, pa)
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
                    q = pa[a] * w[i]
                    out[i, j, p, 0] += q * d * d * s0
                    out[i, j, p, 1] += q * d * s1
                    out[i, j, p, 2] += q * s2
                    if p > 0:
                        out[i, j, p, 3] += q * a * d / p * s0
                    if u > 0:
                        out[i, j, p, 4] += q * s3 / u
    return out


@_njit(parallel=True)
def consensus_kernel(xs, zs, keep, col, ranks, tab):  # pragma: no cover
    """Get the loss of each channel and time point for one set of kept epochs.

    The columns of xs, zs and keep, all (n_coord, n), are the epochs sorted by
    the value of xs.
    """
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


class ConsensusLoss(BaseConsensusLoss):
    """Exact loss of sets of kept epochs, with numba."""

    def _prepare(self, X):
        X = X.reshape(self.n, -1)
        self.order = np.argsort(X, axis=0, kind='stable')
        self.xs = self._sort(X)
        # around the median value: a large offset would cost precision
        self.center = self.xs[:, self.n // 2:self.n // 2 + 1].copy()
        self.xs -= self.center
        with numba_threads(self.n_jobs):
            self.tab = tables(self.n, self.m // 2, self.ranks, self.weights,
                              self.totals, self.lf)

    def _sort(self, X):
        return np.ascontiguousarray(
            np.take_along_axis(X, self.order, axis=0).T)

    def _mean_squares(self, X_interp):
        zs = self._sort(X_interp.reshape(self.n, -1)) - self.center
        out = np.empty(len(self.sets))
        for idx, keep in enumerate(self.sets):
            flags = np.ascontiguousarray(keep[self.order].T)
            with numba_threads(self.n_jobs):
                out[idx] = consensus_kernel(
                    self.xs, zs, flags, self._columns(idx), self.ranks,
                    self.tab).mean()
        return out
