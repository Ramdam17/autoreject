"""Exact cross-validated loss with NumPy only.

The sums over the number of test epochs are matrix products, and the loops over
the epochs are cumulative sums. It has a single thread, except for the matrix
products, whose threads are the ones of the BLAS library.
"""
# License: BSD-3-Clause

import numpy as np

from ._common import (LOG_NEGLIGIBLE, BaseConsensusLoss, check_data,
                      log_factorials, median_rank_law, sort_epochs, used_mass)
from ._numpy_pruning import pruned_loss

# Number of values (epochs times time points) processed at once, for the working
# arrays to stay in the cache of the processor. The result does not depend on it.
_BLOCK = 2 ** 16
# From this number of epochs on, including the interpolated copies, ruling out
# most thresholds before computing their loss is faster than computing them all.
_MIN_PRUNED = 800


def check_device():
    """Check nothing: any computer has a CPU."""


def _drawn(pop, h, lf):
    """Get the law of the kept epochs left for training on one side.

    Returns
    -------
    prob : array, shape (pop + 1, pop + 1)
        The probability that d of the g kept epochs are left, as [g, d], when h
        of the pop epochs are test epochs.
    drawn : array, shape (pop + 1, pop + 1)
        The number g - d of kept test epochs, or 0 where it is impossible.
    """
    g, d = np.ogrid[:pop + 1, :pop + 1]
    a = g - d
    possible = (a >= 0) & (a <= h) & (pop - h - d >= 0)
    a = np.where(possible, a, 0)
    rest = np.maximum(pop - h - d, 0)
    log_p = lf[g] - lf[a] - lf[d] + lf[pop - g] - lf[h - a] - lf[rest]
    log_p -= lf[pop] - lf[h] - lf[pop - h]
    log_p[~possible | (log_p <= LOG_NEGLIGIBLE)] = -np.inf
    return np.exp(log_p), a


def _constants(n, h, r, w, lf):
    """Get the constants for every (p, u) at median rank r, times w.

    Returns
    -------
    constants : array, shape (5, r + 1, n - r)
        The weights of the squared mean below the median, of the product of the
        two means, of the squared mean above, and of the two variances.
    """
    below, above = r, n - 1 - r
    left, a = _drawn(below, h, lf)
    right, b = _drawn(above, h, lf)
    d, k = np.ogrid[:below + 1, :above + 1]
    size = d + k
    size[0, 0] = 1  # splits without any kept train epoch are left out
    inv2 = 1. / size.astype(float) ** 2
    inv2[0, 0] = 0.
    d, k = d.ravel(), k.ravel()
    var_below = left * a * d / np.maximum(np.arange(below + 1), 1)[:, None]
    var_above = right * b * k / np.maximum(np.arange(above + 1), 1)[:, None]
    one = inv2 @ right.T
    return w * np.stack([
        (left * d ** 2) @ one,
        2. * (left * d) @ (inv2 @ (right * k).T),
        left @ (inv2 @ (right * k ** 2).T),
        var_below @ one,
        left @ (inv2 @ var_above.T)])


def _weights_of_sums(c):
    """Convert the constants, to use sums instead of means and variances."""
    p = np.arange(c.shape[1], dtype=float)[:, None]
    u = np.arange(c.shape[2], dtype=float)[None]
    p1, u1 = np.maximum(p, 1), np.maximum(u, 1)
    square_below = np.where(p > 1, c[3] / np.maximum(p - 1, 1), 0.)
    square_above = np.where(u > 1, c[4] / np.maximum(u - 1, 1), 0.)
    return np.stack([
        c[0] / p1 ** 2 - square_below / p1,
        c[1] / (p1 * u1),
        c[2] / u1 ** 2 - square_above / u1,
        square_below,
        square_above])


def _cumsum(a):
    """Compute the cumulative sum over the first axis, in place.

    Adding whole rows is several times faster than np.cumsum on this axis.
    """
    before = a[0]
    for row in a[1:]:
        np.add(row, before, out=row)
        before = row
    return a


def _slices(n, size):
    """Cut the coordinates of n epochs into blocks."""
    step = max(1, _BLOCK // n)
    return [slice(start, min(start + step, size))
            for start in range(0, size, step)]


def thresh_loss(X, m=None, n_jobs=1):
    """Get the exact loss of the thresholds, see the numba version."""
    X, m = check_data(X, m)
    n, n_ch, n_t = X.shape
    lf = log_factorials(n)
    ranks, w = median_rank_law(n, m, lf)
    order, threshes, last = sort_epochs(X)
    if n >= _MIN_PRUNED:
        return threshes, pruned_loss(X, order, last, m, lf)
    blocks = list()
    for ch in range(n_ch):
        for times in _slices(n, n_t):
            x = X[order[:, ch], ch, times]
            by_value = np.argsort(x, axis=0, kind='stable')
            rank = np.empty(x.shape, dtype=np.int32)
            np.put_along_axis(rank, by_value,
                              np.arange(n, dtype=np.int32)[:, None], axis=0)
            blocks.append(
                (ch, x, rank, np.take_along_axis(x, by_value, axis=0)))
    # Allocating the working arrays for each block would take longer than the
    # computation, so the blocks of the same size share them.
    work = {k: (np.empty((n, 4, k)), np.empty((n, k, 5)),
                np.empty((n, k)), np.empty((n, k)))
            for k in {x.shape[1] for _, x, _, _ in blocks}}
    total = np.zeros((n_ch, n))
    for r, weight in zip(ranks, w):
        c = _weights_of_sums(_constants(n, m // 2, r, weight, lf))
        c = np.ascontiguousarray(c.reshape(5, -1).T)
        for ch, x, rank, ordered in blocks:
            # the row and the column of the constants, as a flat index: one more
            # row for each kept epoch below the median, one column for each above
            cell = _cumsum((rank < r) * np.int32(n - r) + (rank > r))
            sums, weights, value, term = work[x.shape[1]]
            np.subtract(x, ordered[r], out=term)
            np.minimum(term, 0., out=sums[:, 0])
            np.maximum(term, 0., out=sums[:, 1])
            np.square(sums[:, :2], out=sums[:, 2:])
            _cumsum(sums)
            below, above = sums[:, 0], sums[:, 1]
            c.take(cell, axis=0, out=weights, mode='clip')  # 'raise' copies
            np.multiply(weights[..., 0], below, out=value)
            value += np.multiply(weights[..., 1], above, out=term)
            value *= below
            np.multiply(weights[..., 2], above, out=term)
            value += np.multiply(term, above, out=term)
            value += np.multiply(weights[..., 3], sums[:, 2], out=term)
            value += np.multiply(weights[..., 4], sums[:, 3], out=term)
            total[ch] += value.sum(axis=1)
    loss = total / n_t / used_mass(n, m, np.arange(1, n + 1), lf)
    return threshes, np.take_along_axis(loss, last, axis=1)


class ConsensusLoss(BaseConsensusLoss):
    """Exact loss of sets of kept epochs, with NumPy only."""

    def _prepare(self, X):
        n = self.n
        X = X.reshape(n, -1)
        self.order = np.argsort(X, axis=0, kind='stable')
        ordered = np.take_along_axis(X, self.order, axis=0)
        self.centre = ordered[n // 2].copy()
        self.medians = ordered[self.ranks] - self.centre
        self.tab = np.zeros((len(self.ranks), len(self.totals), n + 1, 5))
        for i, (r, weight) in enumerate(zip(self.ranks, self.weights)):
            c = _constants(n, self.m // 2, r, weight, self.lf)
            for j, size in enumerate(self.totals):
                p = np.arange(max(0, size - (n - 1 - r)), min(r, size) + 1)
                self.tab[i, j, p] = c[:, p, size - p].T

    def _mean_squares(self, X_interp):
        Z = X_interp.reshape(self.n, -1)
        total = np.zeros(len(self.sets))
        for coords in _slices(self.n, Z.shape[1]):
            order = self.order[:, coords]
            z = np.take_along_axis(Z[:, coords], order, axis=0)
            z -= self.centre[coords]
            for idx, keep in enumerate(self.sets):
                total[idx] += self._sum(
                    z, keep[order], self.medians[:, coords], idx)
        return total / Z.shape[1]

    def _sum(self, z, keep, medians, idx):
        """Get the sum of the expected squares of some coordinates."""
        n, ranks = self.n, self.ranks
        # sums over the epochs below each rank, and over the ones from it on
        count = np.zeros((n + 1, z.shape[1]), dtype=np.int64)
        up, down = np.zeros((2, n + 1, 2, z.shape[1]))
        count[1:] = keep
        np.multiply(z, keep, out=up[1:, 0])
        np.square(up[1:, 0], out=up[1:, 1])
        down[:-1] = up[1:]
        _cumsum(count)
        _cumsum(up)
        _cumsum(down[::-1])

        def moments(number, sums):
            mean = sums[:, 0] / np.maximum(number, 1)
            square = np.maximum(sums[:, 1] - sums[:, 0] * mean, 0.)
            return (mean - medians,
                    square / np.maximum(number - 1, 1) * (number > 1))

        p, u = count[ranks], self.sizes[idx] - count[ranks + 1]
        mean_p, var_p = moments(p, up[ranks])
        mean_u, var_u = moments(u, down[ranks + 1])
        rejected, kept = self._columns(idx)
        col = np.where(keep[ranks], kept, rejected)
        row = np.arange(len(ranks))[:, None]
        cell = (row * len(self.totals) + col) * (n + 1) + p
        c = self.tab.reshape(-1, 5).take(cell, axis=0)
        value = (c[..., 0] * mean_p + c[..., 1] * mean_u) * mean_p
        value += c[..., 2] * mean_u * mean_u
        value += c[..., 3] * var_p + c[..., 4] * var_u
        return value.sum()
