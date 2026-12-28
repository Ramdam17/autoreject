"""Exact threshold selection for many epochs, on a GPU.

The method is the one of _numba_pruning. The GPU sorts the epochs, computes the bounds,
and computes the loss of the candidates that are left. The host computes again,
in double precision, the candidates that the series does not cover, and the ones
that are too close to the minimum for the precision of the GPU.
"""
# License: BSD-3-Clause

import struct

import numpy as np

from . import _numba_pruning, _pruning_constants as _constants
from ._common import median_rank_law

KERNELS = r"""
struct PruneParams { uint n, N, first, R, h, T, jobs, unused; };

// Bounds of the loss of every candidate at one (channel, time).
KERNEL void bounds(
    IN(REAL) x BUF(0),              // (n, N), epochs by peak-to-peak
    IN(ushort) order BUF(1),        // (n, N), position in x of every rank
    IN(REAL) sorted BUF(2),         // (n, N), by value
    PARAM(PruneParams) q BUF(3),
    IN(REAL) w BUF(4),              // (R), law of the median rank
    IN(REAL) law BUF(5),            // (4, n), see _law
    OUT(REAL) cov BUF(6),           // (n, N), scratch
    OUT(REAL) lower BUF(7),         // (n, N)
    OUT(REAL) upper BUF(8) GRID)    // (n, N)
{
    const LONG c = THREAD;
    if (c >= q.N) return;
    const uint n = q.n, stop = q.first + q.R;
    const REAL h = q.h;
    REAL mean = 0, var = 0;
    for (uint r = q.first; r < stop; ++r)
        mean += w[r - q.first] * sorted[(LONG)r * q.N + c];
    for (uint r = q.first; r < stop; ++r) {
        const REAL v = sorted[(LONG)r * q.N + c] - mean;
        var += w[r - q.first] * v * v;
    }
    // covariance of the median with each epoch being a train epoch: medians above
    // the epoch, then below
    REAL acc = 0;
    for (uint r = n; r-- > 0;) {
        cov[(LONG)order[(LONG)r * q.N + c] * q.N + c] = acc;
        if (r >= q.first && r < stop)
            acc += w[r - q.first] * (sorted[(LONG)r * q.N + c] - mean)
                   * (r ? 1 - h / (REAL)r : (REAL)1);
    }
    acc = 0;
    for (uint r = 0; r < n; ++r) {
        cov[(LONG)order[(LONG)r * q.N + c] * q.N + c] += acc;
        if (r >= q.first && r < stop)
            acc += w[r - q.first] * (sorted[(LONG)r * q.N + c] - mean)
                   * (r < n - 1 ? 1 - h / (REAL)(n - 1 - r) : (REAL)1);
    }
    REAL mu = 0, square = 0, mean_cov = 0, cross = 0;
    for (uint g = 0; g < n; ++g) {
        const LONG at = (LONG)g * q.N + c;
        const REAL v = x[at] - mean, e = v - mu, size = g + 1;
        mu += e / size;
        square += e * (v - mu);
        mean_cov += (cov[at] - mean_cov) / size;
        cross += e * (cov[at] - mean_cov);
        const REAL s2 = g ? square / (REAL)g : (REAL)0;
        const REAL own = mu * mu + s2 * law[n + g], slack = SLACK * (own + var);
        const REAL rest = law[3 * n + g];
        if (rest > 0) {  // the train set can be empty: there is no upper bound
            const REAL low = sqrt(own) - sqrt(var * rest);
            lower[at] = low > 0 ? low * low - slack : (REAL)0;
            upper[at] = 0;
        } else {
            const REAL middle = own + var - 2 * law[g] * cross;
            const REAL error = 2 * sqrt(var * s2 * law[2 * n + g]) + slack;
            lower[at] = middle - error;
            upper[at] = middle + error;
        }
    }
}

// Loss of one candidate at one time point, or FAILED if the series cannot be used.
KERNEL void candidates(
    IN(ushort) order BUF(0),
    IN(REAL) sorted BUF(1),
    PARAM(PruneParams) q BUF(2),
    IN(REAL) w BUF(3),
    IN(REAL) law BUF(4),
    IN(REAL) moments BUF(5),        // (n - 2 first, n + 1, ORDER + 2)
    IN(REAL) binomial BUF(6),       // (ORDER + 2, ORDER + 2)
    PARAM(REAL) unit BUF(7),        // of the moments
    IN(uint) jobs BUF(8),           // (2, jobs), channel and number of kept epochs
    OUT(REAL) out BUF(9) GRID)      // (jobs, T)
{
    const LONG id = THREAD;
    if (id >= (LONG)q.jobs * q.T) return;
    const uint job = id / q.T, size = jobs[q.jobs + job], stop = q.first + q.R;
    const LONG c = (LONG)jobs[job] * q.T + id % q.T;
    const REAL h = q.h;
    REAL mean = 0;
    for (uint r = q.first; r < stop; ++r)
        mean += w[r - q.first] * sorted[(LONG)r * q.N + c];
    REAL mu = 0, square = 0;
    uint k = 0;
    for (uint r = 0; r < q.n; ++r) {
        if (order[(LONG)r * q.N + c] >= size) continue;
        const REAL v = sorted[(LONG)r * q.N + c] - mean, e = v - mu;
        k += 1;
        mu += e / (REAL)k;
        square += e * (v - mu);
    }
    REAL var = 0, cross = 0, below = 0;  // below: mean of the p lowest kept epochs
    uint p = 0;
    for (uint r = 0; r < stop; ++r) {
        const REAL x = sorted[(LONG)r * q.N + c] - mean;
        const bool kept = order[(LONG)r * q.N + c] < size;
        if (r >= q.first) {
            const uint above = q.n - 1 - r, u = size - p - (kept ? 1 : 0);
            const REAL fp = p, fu = u, fr = r, fa = above;
            const REAL mean_p = p ? fp - h * fp / fr : (REAL)0;
            const REAL mean_k = mean_p + (u ? fu - h * fu / fa : (REAL)0);
            REAL var_k = 0;
            if (p && r > 1)
                var_k += fp * h / fr * (1 - h / fr) * (fr - fp) / (fr - 1);
            if (u && above > 1)
                var_k += fu * h / fa * (1 - h / fa) * (fa - fu) / (fa - 1);
            if (!(mean_k >= MIN_MEAN || (mean_k > (REAL)0.5 &&
                                         var_k <= MAX_REL_VAR * mean_k * mean_k))) {
                out[id] = FAILED;
                return;
            }
            IN(REAL) a = moments + ((LONG)(r - q.first) * (q.n + 1) + p) * (ORDER + 2);
            IN(REAL) b = moments
                         + ((LONG)(above - q.first) * (q.n + 1) + u) * (ORDER + 2);
            REAL share = 0, scale = 1 / mean_k;
            uint small = 0;
            for (uint j = 0; j <= ORDER && small < 2; ++j) {
                REAL term = 0;
                for (uint i = 0; i <= j; ++i)
                    term += binomial[j * (ORDER + 2) + i] * b[j - i]
                            * (mean_p * a[i] - unit * a[i + 1]);
                term *= scale;
                share += term;
                scale *= unit / mean_k;
                small = fabs(term) <= CONVERGED * fabs(share) ? small + 1 : 0;
            }
            const REAL weight = w[r - q.first] * x;
            var += weight * x;
            if (p) cross += weight * share * below;
            if (u) {
                const REAL rest = (REAL)size * mu - fp * below - (kept ? x : (REAL)0);
                cross += weight * (1 - share) * (rest / fu);
            }
        }
        if (kept) {
            p += 1;
            below += (x - below) / (REAL)p;
        }
    }
    const REAL s2 = size > 1 ? square / (REAL)(size - 1) : (REAL)0;
    out[id] = mu * mu + s2 * law[q.n + size - 1] + var - 2 * cross;
}
"""

FAILED = -1e30


def macros(dtype):
    """Get the constants of the kernels, for a precision."""
    single = np.dtype(dtype).itemsize < 8
    return {
        'ORDER': _constants.ORDER,
        'MIN_MEAN': '((REAL)%r)' % _constants.MIN_MEAN,
        'MAX_REL_VAR': '((REAL)%r)' % _constants.MAX_REL_VAR,
        'FAILED': '((REAL)%r)' % FAILED,
        # above the rounding errors of the bounds, relative to their terms
        'SLACK': '((REAL)%r)' % (1e-4 if single else _constants.MARGIN),
        'CONVERGED': '((REAL)%r)' % (1e-8 if single else _constants.CONVERGED)}


def fixed_memory(n, itemsize):
    """Get the size of what does not depend on the number of channels.

    It is twice the size of the moments, for the copy of the host.
    """
    return n * (n + 1) * (_constants.ORDER + 2) * (itemsize + 8)


class PrunedLoss:
    """Loss of the thresholds that can be the best ones.

    Parameters
    ----------
    n : int
        The number of epochs.
    m : int
        The (odd) number of test epochs.
    lf : array, shape (n + 1,)
        The logarithms of the factorials.
    device : module
        What holds the arrays and runs the kernels: _metal or _cuda.
    """

    def __init__(self, n, m, lf, device):
        self.n, self.h, self.lf, self.device = n, m // 2, lf, device
        self.ranks, self.w = median_rank_law(n, m, lf)
        self.inverse, spread, empty = _numba_pruning._train_size_law(n, m, lf)
        self.unbounded = empty > _constants.NEGLIGIBLE
        extra = np.maximum(self.inverse - 1. / np.arange(1, n + 1), 0.)
        rest = np.zeros(n)  # 1 / P(some kept train epoch), if it is not one
        rest[self.unbounded] = 1. / np.maximum(
            1. - empty[self.unbounded], 1e-30)
        self.law = np.stack([self.inverse, extra, spread, rest])
        pops = np.arange(self.ranks[0], n - self.ranks[0])
        self.moments = _numba_pruning._centered_moments(pops, n, self.h, lf)
        # in single precision, the powers would overflow
        self.unit = 1. + self.h ** 0.5 / 2.
        self.scaled = None

    def _load(self):
        """Send what the channels share to the device."""
        send = self.device.send
        powers = self.unit ** np.arange(self.moments.shape[2])
        self.scaled = [send(self.w / self.w.sum()), send(self.law),
                       send(self.moments / powers), send(_constants.BINOMIAL)]

    def __call__(self, x, last):
        """Get the loss of a block of channels.

        Parameters
        ----------
        x : object
            The data on the device, shape (n_epochs, n_channels, n_times),
            centered, scaled, and sorted by peak-to-peak for each channel.
        last : array, shape (n_channels, n_epochs)
            The last epoch kept by each candidate.

        Returns
        -------
        loss : array, shape (n_channels, n_epochs)
            The loss of the last of equal candidates. It is infinite for the
            candidates that are ruled out, and NaN for those left to the host.
        """
        device, n = self.device, self.n
        shape = (n, len(last), device.size(x) // (n * len(last)))
        n_coord = shape[1] * shape[2]
        if self.scaled is None:
            self._load()
        w, law, moments, binomial = self.scaled

        def params(n_jobs=0):
            return struct.pack('8I', n, n_coord, self.ranks[0], len(self.w),
                               self.h, shape[2], n_jobs, 0)

        order = device.empty((n, n_coord), np.uint16)
        by_value, cov, lower, upper = (
            device.empty((n, n_coord), device.dtype) for _ in range(4))
        device.run('order_epochs', n_coord * -(-n // device.RANK_BLOCK),
                   x, order, by_value, params())
        device.run('bounds', n_coord, x, order, by_value, params(), w, law, cov,
                   lower, upper)
        lower, upper = (device.sum_times(bound, shape).T
                        for bound in (lower, upper))
        upper[:, self.unbounded] = np.inf
        lower = np.take_along_axis(lower, last, axis=1)
        upper = np.take_along_axis(upper, last, axis=1)
        possible = lower <= upper.min(axis=1, keepdims=True)
        channels, positions = np.nonzero(possible & (last == np.arange(n)))
        loss = np.full(last.shape, np.inf)
        del cov
        # as many candidates at once as the memory of the data allows
        for start in range(0, len(channels), n * shape[1]):
            some = slice(start, start + n * shape[1])
            jobs = np.stack([channels[some], positions[some] + 1])
            n_jobs = jobs.shape[1]
            out = device.empty((n_jobs, shape[2]), device.dtype)
            device.run('candidates', n_jobs * shape[2], order, by_value,
                       params(n_jobs), w, law, moments, binomial,
                       np.asarray(self.unit, device.dtype),
                       device.send(jobs, np.uint32), out)
            total = device.sum_times(out, (n_jobs, 1, shape[2])).ravel()
            total[total < FAILED / 2] = np.nan
            loss[channels[some], positions[some]] = total / shape[2]
        return loss

    def exact(self, X, order, channels, sizes):
        """Get the loss of some candidates in double precision, on the host.

        Parameters
        ----------
        X : array, shape (n_epochs, n_channels, n_times)
            The data.
        order : array, shape (n_epochs, n_channels)
            The epochs of each channel, sorted by peak-to-peak.
        channels, sizes : array of int, shape (n_candidates,)
            The channel and the number of kept epochs of each candidate.
        """
        used, index = np.unique(channels, return_inverse=True)
        xg = np.take_along_axis(X[:, used], order[:, used, np.newaxis], axis=0)
        xg = np.ascontiguousarray(xg.transpose(1, 2, 0).reshape(-1, self.n))
        rank = np.argsort(np.argsort(xg, axis=1, kind='stable'), axis=1,
                          kind='stable').astype(np.int32)
        return _numba_pruning.candidate_losses(
            xg, rank, len(used), index.ravel(), np.asarray(sizes), self.h,
            self.ranks, self.w, self.inverse, self.moments, self.lf)
