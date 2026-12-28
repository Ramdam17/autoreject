"""What every version of the exact cross-validation shares."""
# License: BSD-3-Clause

from math import ceil, lgamma

import numpy as np

# The test size used for the thresholds, and for the other parameters with cv=5
TEST_SIZE = 0.2
# Terms with a smaller log-probability are dropped. This has to be compared with
# the square of the ratio between the largest artifact and the clean signal:
# exp(-70) keeps the error negligible for ratios up to about 1e12.
LOG_NEGLIGIBLE = -70.
# Losses closer than this (relative) are tied, and the first candidate wins.
# Rounding errors, about 1e-15, depend on the order of the epochs, and would
# otherwise decide between candidates whose losses are mathematically equal.
TIE_RTOL = 1e-10


def odd_test_size(n):
    """Get the largest odd integer not above a fifth of n, rounded up."""
    m = ceil(round(TEST_SIZE * n, 9))
    return max(1, m if m % 2 else m - 1)


def first_minimum(loss, ch_type=None):
    """Get the flat index of the first loss that is tied with the minimum."""
    flat = np.ravel(loss)
    low = flat.min()
    if not np.isfinite(low):
        where = '' if ch_type is None else ' for the %s channels' % ch_type
        raise ValueError('No candidate has a finite loss%s: each of them '
                         'rejects all the epochs, or has a consensus that is '
                         'not above n_interpolate.' % where)
    return int(np.argmax(flat <= low * (1. + TIE_RTOL)))


def check_data(X, m=None):
    """Get the data as contiguous float64, and the number of test epochs."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    # a NaN sorts as the largest value and would yield a finite, wrong loss
    if not np.isfinite(X).all():
        raise ValueError('The data must be finite.')
    n = len(X)
    if n < 2:
        raise ValueError('The exact cross-validation needs at least 2 epochs, '
                         'got %d.' % n)
    m = odd_test_size(n) if m is None else m
    if m % 2 == 0 or not 1 <= m < n:
        raise ValueError('The test size must be odd and between 1 and %d, '
                         'got %d.' % (n - 1, m))
    return X, m


def log_factorials(n):
    """Get log(i!) for i from 0 to n."""
    return np.array([lgamma(i + 1) for i in range(n + 1)])


def log_probability(pop, kept, h, a, lf):
    """Get log P(a kept epochs among h drawn from pop), for integer arrays."""
    pop, kept, a = np.broadcast_arrays(pop, kept, a)
    possible = (a >= 0) & (a <= kept) & (a <= h) & (h - a <= pop - kept)
    pop, kept, a = pop[possible], kept[possible], a[possible]
    out = np.full(possible.shape, -np.inf)
    out[possible] = (lf[kept] - lf[a] - lf[kept - a] + lf[pop - kept] -
                     lf[h - a] - lf[pop - kept - h + a] -
                     lf[pop] + lf[h] + lf[pop - h])
    return out


def median_rank_law(n, m, lf):
    """Get the ranks the test median can take, and their probabilities."""
    h = m // 2
    r = np.arange(h, n - h)

    def log_comb(a, b):
        return lf[a] - lf[b] - lf[a - b]

    log_w = log_comb(r, h) + log_comb(n - 1 - r, h) - log_comb(n, m)
    keep = log_w > LOG_NEGLIGIBLE
    return r[keep].astype(np.int64), np.exp(log_w[keep])


def used_mass(n, m, sizes, lf):
    """Get the probability that a train set has one of the kept epochs.

    It depends on their number, given by sizes, which has to be positive.
    """
    sizes = np.asarray(sizes)
    mass = np.ones(len(sizes))
    few = sizes <= m  # the test set can contain all of them
    size = sizes[few]
    mass[few] = -np.expm1(lf[n - size] - lf[m - size] - lf[n] + lf[m])
    return mass


def sort_epochs(X):
    """Sort the epochs of each channel by peak-to-peak.

    Returns
    -------
    order : array, shape (n_epochs, n_channels)
        The epochs, by ascending peak-to-peak.
    threshes : array, shape (n_channels, n_epochs)
        The candidate thresholds: the sorted peak-to-peaks.
    last : array, shape (n_channels, n_epochs)
        The last epoch kept by each candidate, as a position in order. Equal
        candidates keep the same epochs.
    """
    ptp = np.ptp(X, axis=2)
    order = np.argsort(ptp, axis=0, kind='stable')
    threshes = np.take_along_axis(ptp, order, axis=0).T
    last = np.array([np.searchsorted(thresh, thresh, side='right') - 1
                     for thresh in threshes])
    return order, threshes, last


class BaseConsensusLoss:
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
        X, self.m = check_data(X, m)
        keep = np.asarray(keep, dtype=bool)
        self.shape, self.n, self.n_jobs = X.shape, len(X), n_jobs
        self.lf = log_factorials(self.n)
        self.ranks, self.weights = median_rank_law(self.n, self.m, self.lf)
        self.n_consensus = len(keep)
        # several consensus values often keep the same epochs
        self.not_empty = np.flatnonzero(keep.any(axis=1))
        self.sets, set_of = np.unique(
            keep[self.not_empty], axis=0, return_inverse=True)
        self.set_of = set_of.ravel()
        self.sizes = self.sets.sum(axis=1)
        self.mass = used_mass(self.n, self.m, self.sizes, self.lf)
        # The median epoch is never in the train set: the number of kept epochs
        # on both sides of it is their total number if it is rejected, and one
        # less if it is kept.
        self.totals = np.unique(np.r_[self.sizes, self.sizes - 1])
        if len(self.sets):
            self._prepare(X)

    def _columns(self, idx):
        """Get where totals has the sizes of a set, median rejected or kept."""
        size = self.sizes[idx]
        return np.searchsorted(self.totals, [size, size - 1])

    def __call__(self, X_interp):
        """Get the loss, shape (n_consensus,), for the interpolated data.

        It is infinite where no epoch is kept.
        """
        X_interp, _ = check_data(X_interp, self.m)
        if X_interp.shape != self.shape:
            raise ValueError('The data must have the same shape before and '
                             'after interpolation.')
        loss = np.full(self.n_consensus, np.inf)
        if len(self.sets):
            mean_square = self._mean_squares(X_interp) / self.mass
            loss[self.not_empty] = mean_square[self.set_of]
        return loss

    def settle(self, loss):
        """Compute again what is too close to the minimum for the precision.

        Parameters
        ----------
        loss : array, shape (n_consensus, n_interpolate)
            What the previous calls returned, one per column, or infinity for
            the pairs that are not allowed.

        Returns
        -------
        loss : array, shape (n_consensus, n_interpolate)
            The loss to choose from. It is the same in double precision.
        """
        return loss

    def _prepare(self, X):
        """Compute what does not depend on the interpolated data."""
        raise NotImplementedError

    def _mean_squares(self, X_interp):
        """Get the loss of each of the sets, times the mass."""
        raise NotImplementedError
