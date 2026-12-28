"""What the two GPU versions of the exact cross-validated loss share.

The host sorts, centers and scales the data, computes the hypergeometric laws,
and adds up the results, all in double precision. The GPU ranks the epochs of
each channel and time point, computes the constants, and sums the expected
squares. It walks through the epochs with running means and variances [1]_.

There are two guards against running out of memory, because platforms fail
differently. Before the work, the channels are split in blocks that fit in the
free memory. This is what protects a Mac, whose GPU shares the memory of the
host: an allocation that is too large does not fail there, it makes the system
swap. During the work, an allocation refused by the device halves the block,
which covers what another program takes in the meantime. The channels are
independent, so the blocks do not change the result.

References
----------
.. [1] Welford, B. P. (1962). Note on a method for calculating corrected sums
   of squares and products. Technometrics, 4(3), 419-420.
   https://doi.org/10.1080/00401706.1962.10490022
"""
# License: BSD-3-Clause

import logging
import os
import struct

import numba as nb
import numpy as np

from . import _gpu_pruning, _numba
from ._common import (BaseConsensusLoss, check_data, log_factorials,
                      median_rank_law, sort_epochs, used_mass)
from ._numba import _njit, hypergeometric, numba_threads
from ._numba_tables import tables

logger = logging.getLogger(__name__)

# Losses in single precision closer to the minimum than this (relative) are
# computed again in double precision. The choice is the one of double precision
# if the relative error is below half of it.
SETTLE_RTOL = 1e-5
# As _numba._MIN_PRUNED, for a GPU: it is faster at computing all the thresholds
MIN_PRUNED = 1000
RANK_BLOCK = 16  # epochs ranked by one thread of the GPU
_MEMORY_SHARE = 0.8  # of the free memory: the estimates leave out small arrays


def host_memory():
    """Get how many bytes can still be used, within the Slurm job if any."""
    import psutil
    free = psutil.virtual_memory().available
    limit = os.environ.get('SLURM_MEM_PER_NODE')  # in MiB
    if limit:
        used = psutil.Process().memory_info().rss
        free = min(free, int(limit) * 2 ** 20 - used)
    return usable(free)


def usable(free):
    """Get the part of the free memory that can be used."""
    return max(0, int(free * _MEMORY_SHARE))


def is_out_of_memory(error):
    """Tell if an exception of Metal or CuPy means that memory ran out."""
    return (isinstance(error, MemoryError) or
            type(error).__name__ in ('OutOfMemoryError', 'CUDARuntimeError') and
            'memory' in str(error).lower())


def fit_in_memory(n_items, per_item, fixed, available, what='channel'):
    """Get how many channels, or other items, can be processed at once."""
    fit = int((available - fixed) // per_item)
    if fit < 1:
        raise MemoryError(
            'Not enough memory for the exact cross-validation: one %s needs '
            '%0.2f GiB and %0.2f GiB can be used.'
            % (what, (per_item + fixed) / 2 ** 30, available / 2 ** 30))
    if fit < n_items:
        logger.warning('Processing %d %ss at a time, to fit in memory.',
                       fit, what)
    return min(fit, n_items)


@_njit(parallel=True)
def _center_and_scale(X):  # pragma: no cover
    """Get the median of each channel and time point, and a scale per channel.

    The criterion does not depend on what is subtracted, but single precision
    does. The mean would not do: a few huge artifacts move it, and the clean
    epochs are then too far from zero for their spread to be resolved. The units
    matter too, because the squares of teslas underflow.
    """
    n, n_ch, n_t = X.shape
    center = np.empty((n_ch, n_t))
    scale = np.ones(n_ch)
    for c in nb.prange(n_ch):
        x = np.empty((n_t, n))
        for e in range(n):
            for t in range(n_t):
                x[t, e] = X[e, c, t]
        total = 0.
        for t in range(n_t):
            center[c, t] = np.median(x[t])
            for e in range(n):
                total += (x[t, e] - center[c, t]) ** 2
        if total > 0:
            scale[c] = np.sqrt(total / n / n_t)
    return center, scale


@_njit(parallel=True)
def _scale_sorted(X, order, start, center, scale, out):  # pragma: no cover
    """Set out[channel, epoch, time], with the epochs in the given order."""
    for i in nb.prange(out.shape[0]):
        c = start + i
        for g in range(X.shape[0]):
            for t in range(X.shape[2]):
                out[i, g, t] = (X[order[g, c], c, t] - center[c, t]) / scale[c]


@_njit(parallel=True)
def _scale_by_thresh(X, order, start, center, scale, out):  # pragma: no cover
    """Set out[epoch, channel, time], with the epochs in the given order."""
    for g in nb.prange(X.shape[0]):
        for i in range(out.shape[1]):
            c = start + i
            for t in range(X.shape[2]):
                out[g, i, t] = (X[order[g, c], c, t] - center[c, t]) / scale[c]


@_njit(parallel=True)
def _scale(X, start, center, scale, out):  # pragma: no cover
    """Set out[epoch, channel, time]."""
    for e in nb.prange(X.shape[0]):
        for i in range(out.shape[1]):
            c = start + i
            for t in range(X.shape[2]):
                out[e, i, t] = (X[e, c, t] - center[c, t]) / scale[c]


@_njit(parallel=True)
def _laws(pops, h, lf, law, lim):  # pragma: no cover
    """Set the law of the kept epochs among h drawn, as [pop, kept, drawn]."""
    for i in nb.prange(len(pops)):
        tmp = np.empty(h + 1)
        for kept in range(pops[i] + 1):
            a0, a1 = hypergeometric(pops[i], kept, h, lf, tmp)
            lim[i, kept, 0] = a0
            lim[i, kept, 1] = a1
            for a in range(a0, a1 + 1):
                law[i, kept, a] = tmp[a]


class BaseThreshSums:
    """Sums of expected squares of all thresholds, for a block of channels.

    The arrays x, law, lim, and pop_of are made by the constructor and filled by
    the caller, before start is called.

    Parameters
    ----------
    shape : tuple of int
        The number of channels, epochs, and time points.
    n_pops : int
        The number of laws.
    h : int
        The number of test epochs on each side of the median.
    """

    dtype = np.float64
    ranks_per_thread = 1  # median ranks processed together by one thread
    chunk_mb = 8192  # memory for the constants held at once, at most

    def __init__(self, shape, n_pops, h):
        self.shape, self.h = shape, h
        n = shape[1]
        self.x = self._array(shape, self.dtype)  # epochs sorted by peak-to-peak
        self.law = self._array((n_pops, n, h + 1), self.dtype)
        self.lim = self._array((n_pops, n, 2), self.lim_dtype)
        self.pop_of = self._array((n,), self.pop_dtype)

    @staticmethod
    def memory():
        """Get how many bytes of the device can still be used."""
        raise NotImplementedError

    @staticmethod
    def release():
        """Give back the memory that is cached."""

    def start(self):
        """Rank the epochs of each channel and time point."""
        raise NotImplementedError

    def sums(self, ranks, weights, table_sizes, upper_sizes):
        """Get the sums, shape (n_channels, n_epochs), of some median ranks."""
        raise NotImplementedError


def _by_blocks(func, n_ch, block, release):
    """Call func(start, stop) on blocks of channels, get all the rows.

    The blocks are halved if the device runs out of memory.
    """
    rows, start = list(), 0
    while start < n_ch:
        stop, failure = min(start + block, n_ch), None
        try:
            rows.append(func(start, stop))
        except Exception as error:
            if not is_out_of_memory(error) or stop - start == 1:
                raise
            failure = str(error)
        if failure is None:
            start = stop
            continue
        # out of the handler: the exception kept the arrays alive
        block = (stop - start) // 2
        logger.warning('Out of memory, trying again with %d channels: %s',
                       block, failure)
        release()
    return np.concatenate(rows)


def pruned_thresh_loss(X, m, n_jobs, device):
    """Get the exact loss of the thresholds that can be the best ones.

    Parameters
    ----------
    X : array, shape (n_epochs, n_channels, n_times)
        The data, including the interpolated copies of the epochs, if any.
    m : int
        The (odd) number of test epochs.
    n_jobs : int
        The number of threads of the host.
    device : module
        What runs the kernels.

    Returns
    -------
    threshes, loss : array, shape (n_channels, n_epochs)
        See the numba version.
    """
    n, n_ch, n_t = X.shape
    order, threshes, last = sort_epochs(X)
    itemsize = np.dtype(device.dtype).itemsize
    data = n * n_t * itemsize
    device.release()
    block = fit_in_memory(
        n_ch,
        # the data, sorted in two ways, the covariances or the losses, the two
        # bounds, and the order
        per_item=5 * data + 2 * n * n_t,
        fixed=_gpu_pruning.fixed_memory(n, itemsize), available=device.memory())
    block = fit_in_memory(block, data, 0, host_memory())
    with numba_threads(n_jobs):
        pruned = _gpu_pruning.PrunedLoss(n, m, log_factorials(n), device)
        center, scale = _center_and_scale(X)

        def compute(start, stop):
            x, fill = device.shared((n, stop - start, n_t))
            _scale_by_thresh(X, order, start, center, scale, fill)
            return pruned(device.filled(x), last[start:stop])

        loss = _by_blocks(compute, n_ch, block, device.release)
        loss *= scale[:, np.newaxis] ** 2
        # what the series does not cover, then what is close to the minimum
        channels, positions = np.nonzero(np.isnan(loss))
        if len(channels):
            loss[channels, positions] = pruned.exact(
                X, order, channels, positions + 1)
        if itemsize < 8:
            again = np.zeros(loss.shape, dtype=bool)
            again[channels, positions] = True
            close = (loss <= loss.min(axis=1, keepdims=True) *
                     (1. + SETTLE_RTOL))
            close &= (close.sum(axis=1, keepdims=True) > 1) & ~again
            channels, positions = np.nonzero(close)
            if len(channels):
                loss[channels, positions] = pruned.exact(
                    X, order, channels, positions + 1)
    return threshes, np.take_along_axis(loss, last, axis=1)


def thresh_loss(X, m, n_jobs, device):
    """Get the exact loss of the thresholds, see the numba version.

    Parameters
    ----------
    X : array, shape (n_epochs, n_channels, n_times)
        The data, including the interpolated copies of the epochs, if any.
    m : int | None
        The (odd) number of test epochs. If None, about a fifth of the epochs.
    n_jobs : int
        The number of threads of the host.
    device : subclass of BaseThreshSums
        What computes on the GPU.
    """
    X, m = check_data(X, m)
    n, n_ch, n_t = X.shape
    h, lf = m // 2, log_factorials(n)
    ranks, w = median_rank_law(n, m, lf)
    order, threshes, last = sort_epochs(X)
    pops = np.unique(np.r_[ranks, n - 1 - ranks])
    itemsize = np.dtype(device.dtype).itemsize
    # number of values of the constants of each rank, and of their first step
    table_sizes = 5 * n * (np.minimum(ranks, n - 1 - ranks) + 1)
    upper_sizes = 4 * (ranks + 1) * (n - ranks)
    nbytes = (table_sizes + upper_sizes) * itemsize

    device.release()
    available = device.memory()
    chunk = min(device.chunk_mb * 2 ** 20, available // 2)
    data = n * n_t * itemsize
    block = fit_in_memory(
        n_ch,
        # the data, sorted in two ways, the ranks, and the sums of the threads
        per_item=2 * data + 2 * n * n_t + itemsize * n * n * (n_t // 32 + 1),
        fixed=(len(pops) * n * (h + 1) * itemsize +
               max(min(nbytes.sum(), chunk),
                   device.ranks_per_thread * nbytes.max())),
        available=available)
    block = fit_in_memory(block, data, 0, host_memory())

    def sums(start, stop):
        step = device((stop - start, n, n_t), len(pops), h)
        _scale_sorted(X, order, start, center, scale, step.x)
        _laws(pops, h, lf, step.law, step.lim)
        step.pop_of[pops] = np.arange(len(pops))
        step.start()
        total = np.zeros((stop - start, n))
        first = 0
        while first < len(ranks):
            fit = np.searchsorted(np.cumsum(nbytes[first:]), chunk, 'right')
            fit = max(1, fit // device.ranks_per_thread)
            some = slice(first, first + fit * device.ranks_per_thread)
            total += step.sums(ranks[some], w[some] / w.max(),
                               table_sizes[some], upper_sizes[some])
            first = some.stop
        return total

    with numba_threads(n_jobs):
        center, scale = _center_and_scale(X)
        total = _by_blocks(sums, n_ch, block, device.release)
        if not np.isfinite(total).all():
            raise FloatingPointError('The loss of some thresholds is not finite.')
        loss = (total * (w.max() * scale ** 2 / n_t)[:, np.newaxis] /
                used_mass(n, m, np.arange(1, n + 1), lf))
        loss = np.take_along_axis(loss, last, axis=1)
        if itemsize < 8:
            loss = _settle_threshes(X, m, order, last, loss)
    return threshes, loss


def _settle_threshes(X, m, order, last, loss):
    """Compute again, in double precision, the losses close to the minimum.

    One threshold needs a sum over the median ranks for a single set of kept
    epochs, instead of all the sets that the GPU went through.
    """
    n, lf = len(X), log_factorials(len(X))
    close = loss <= loss.min(axis=1, keepdims=True) * (1. + SETTLE_RTOL)
    # equal candidates keep the same epochs, and are computed once
    todo = {ch: np.unique(last[ch, close[ch]]) for ch in range(len(loss))}
    todo = {ch: positions for ch, positions in todo.items()
            if len(positions) > 1}
    if not todo:
        return loss
    loss = loss.copy()
    ranks, w = median_rank_law(n, m, lf)
    positions = np.unique(np.concatenate(list(todo.values())))
    block = fit_in_memory(
        len(positions),
        per_item=2 * len(ranks) * (n + 1) * 5 * 8,  # two of the tables
        fixed=0, available=host_memory(), what='threshold')
    for start in range(0, len(positions), block):
        some = positions[start:start + block]
        sizes = np.unique(np.r_[some, some + 1])
        tab = tables(n, m // 2, ranks, w, sizes, lf)
        mass = used_mass(n, m, some + 1, lf)
        for ch, mine in todo.items():
            by_value = np.argsort(X[:, ch], axis=0, kind='stable')
            xs = np.ascontiguousarray(
                np.take_along_axis(X[:, ch], by_value, axis=0).T)
            for idx in np.flatnonzero(np.isin(some, mine)):
                keep = np.zeros(n, dtype=bool)
                keep[order[:some[idx] + 1, ch]] = True
                square = _numba.consensus_kernel(
                    xs, xs, np.ascontiguousarray(keep[by_value].T),
                    np.searchsorted(sizes, [some[idx] + 1, some[idx]]),
                    ranks, tab)
                loss[ch, last[ch] == some[idx]] = square.mean() / mass[idx]
    return loss


class GpuConsensusLoss(BaseConsensusLoss):
    """What the exact loss of sets of kept epochs needs on any GPU."""

    dtype = np.float64
    chunk_mb = 8192  # memory for the working arrays of a block, at most
    memory = release = None  # as in BaseThreshSums

    def _prepare(self, X):
        self.X = X
        n, self.n_ch, n_t = X.shape
        itemsize = np.dtype(self.dtype).itemsize
        with numba_threads(self.n_jobs):
            tab = tables(n, self.m // 2, self.ranks, self.weights,
                         self.totals, self.lf)
            self.center, self.scale = _center_and_scale(X)
        self.unit = tab.max() or 1.  # zero if a test set has all that is kept
        self.tab = tab / self.unit
        self.interps = list()
        self.release()
        available = self.memory()
        data = n * n_t * itemsize
        working = 4 * data  # the data, two moments, and the output
        retained = data + 2 * n * n_t  # the sorted data and the order
        # What does not depend on the interpolation stays on the device if it
        # takes less than half of the memory, and is computed again otherwise.
        self.hold = self.n_ch * retained <= available // 2
        block = fit_in_memory(
            self.n_ch,
            per_item=working + (0 if self.hold else retained),
            fixed=(tab.size * itemsize +
                   (self.n_ch * retained if self.hold else 0)),
            available=available)
        block = fit_in_memory(block, data, 0, host_memory())
        self.block = min(block, max(1, self.chunk_mb * 2 ** 20 // working))
        self._guard(self._start)

    def _start(self):
        """Cut the channels in blocks, and sort the epochs if they are held."""
        self.blocks = [slice(start, min(start + self.block, self.n_ch))
                       for start in range(0, self.n_ch, self.block)]
        self.sorted = list()
        self._load()
        if self.hold:
            self.sorted = [self._sort(channels) for channels in self.blocks]

    def _guard(self, func):
        """Call func, with smaller blocks if the device runs out of memory."""
        restart = False
        while True:
            try:
                with numba_threads(self.n_jobs):
                    if restart:  # it can run out of memory too
                        self._start()
                    return func()
            except Exception as error:
                if (not is_out_of_memory(error) or
                        self.block == 1 and not self.hold):
                    raise
                failure = str(error)
            # out of the handler: the exception kept the arrays alive
            self.block, self.hold = max(1, self.block // 2), False
            logger.warning('Out of memory, trying again with %d channels: %s',
                           self.block, failure)
            self.sorted = list()
            self.release()
            restart = func != self._start

    def _mean_squares(self, X_interp):
        single = np.dtype(self.dtype).itemsize < 8
        if single:
            self.interps.append(X_interp)  # for settle

        def compute():
            out = np.zeros((len(self.sets), self.n_ch))
            for idx, channels in enumerate(self.blocks):
                epochs = (self.sorted[idx] if self.hold else
                          self._sort(channels))
                out[:, channels] = self._sums(epochs, channels, X_interp)
            return out

        out = self._guard(compute) / self.shape[2]
        if np.isfinite(out).all():
            return (out * self.unit * self.scale ** 2).mean(axis=1)
        if not single:
            raise FloatingPointError('The loss of some pairs is not finite.')
        # The interpolated data are divided by the scale of the raw ones, which
        # can be tiny if a channel is almost flat.
        logger.warning('Single precision overflow, using double precision.')
        return self._exact(self.sets, X_interp) * self.mass

    def _exact(self, keep, X_interp):
        """Get the loss in double precision."""
        return _numba.ConsensusLoss(
            self.X, keep, self.m, self.n_jobs)(X_interp)

    def settle(self, loss):
        """Compute again what is too close to the minimum for the precision.

        See BaseConsensusLoss.
        """
        if not np.isfinite(loss).any() or not self.interps:
            return loss
        close = loss <= loss.min() * (1. + SETTLE_RTOL)
        rows, cols = np.nonzero(close)
        # pairs that keep the same epochs are equal, and need no computation
        set_of = np.full(len(loss), -1)
        set_of[self.not_empty] = self.set_of
        if len(set(zip(set_of[rows], cols))) > 1:
            loss, rows = loss.copy(), np.unique(rows)
            exact = _numba.ConsensusLoss(
                self.X, self.sets[set_of[rows]], self.m, self.n_jobs)
            for col in np.unique(cols):
                loss[rows, col] = np.where(
                    close[rows, col], exact(self.interps[col]), loss[rows, col])
        self.interps = list()
        return loss

    def _scaled(self, X, channels, out):
        """Set out to the centered and scaled data of some channels."""
        _scale(X, channels.start, self.center, self.scale, out)

    def _params(self, n_coord, idx=None):
        """Get the parameters of the kernels, for one of the sets."""
        choice = ([0, 0, 0] if idx is None else
                  [self.sizes[idx], *self._columns(idx)])
        return struct.pack('8I', self.n, n_coord, self.ranks[0],
                           len(self.ranks), len(self.totals), *choice)

    def _load(self):
        """Send the constants to the device."""
        raise NotImplementedError

    def _sort(self, channels):
        """Get the order and the sorted values of the raw epochs."""
        raise NotImplementedError

    def _sums(self, epochs, channels, X_interp):
        """Get the sum over time points for each set and channel."""
        raise NotImplementedError


# The kernels of ConsensusLoss, written once: macros hide what differs between
# Metal and CUDA.
CONSENSUS_KERNELS = r"""
struct Params { uint n, N, first, R, totals, kept, rejected, accepted; };

// Epoch at every rank of every (channel, time), by counting. Ties go to the first one.
// Grid: N coordinates (channel, time) x blocks of RANK_BLOCK epochs.
KERNEL void order_epochs(
    IN(REAL) x BUF(0),              // (n, N)
    OUT(ushort) order BUF(1),       // (n, N)
    OUT(REAL) sorted BUF(2),        // (n, N)
    PARAM(Params) q BUF(3) GRID)
{
    const LONG id = THREAD;
    if (id >= (LONG)q.N * ((q.n + RANK_BLOCK - 1) / RANK_BLOCK)) return;
    const uint c = id % q.N, first = id / q.N * RANK_BLOCK;
    const uint count = min((uint)RANK_BLOCK, q.n - first);
    REAL v[RANK_BLOCK];
    uint k[RANK_BLOCK];
    for (uint i = 0; i < count; ++i) {
        v[i] = x[(LONG)(first + i) * q.N + c];
        k[i] = 0;
    }
    for (uint j = 0; j < q.n; ++j) {
        const REAL w = x[(LONG)j * q.N + c];
        for (uint i = 0; i < count; ++i)
            k[i] += (w < v[i] || (w == v[i] && j < first + i));
    }
    for (uint i = 0; i < count; ++i) {
        order[(LONG)k[i] * q.N + c] = first + i;
        sorted[(LONG)k[i] * q.N + c] = v[i];
    }
}

// Expected square of one set of kept epochs at one (channel, time). The moments of the
// kept epochs above each possible median are stored on the way down, then the moments
// below are updated on the way up (Welford) while the median ranks are summed.
KERNEL void consensus(
    IN(REAL) z BUF(0),              // (n, N), repaired epochs
    IN(ushort) order BUF(1),
    IN(REAL) sorted BUF(2),
    PARAM(Params) q BUF(3),
    IN(uchar) keep BUF(4),          // (n)
    IN(REAL) tab BUF(5),            // (R, totals, n + 1, 5)
    OUT(REAL) above BUF(6),         // (2, R, N), scratch
    OUT(REAL) out BUF(7) GRID)      // (N)
{
    const LONG c = THREAD;
    if (c >= q.N) return;
    const uint stop = q.first + q.R;
    REAL m = 0, s = 0;
    uint u = 0;
    for (uint i = q.n; i-- > q.first;) {
        if (i < stop) {
            const LONG at = (LONG)(i - q.first) * q.N + c;
            above[at] = m;
            above[at + (LONG)q.R * q.N] = s;
        }
        const uint e = order[(LONG)i * q.N + c];
        if (keep[e]) {
            const REAL v = z[(LONG)e * q.N + c], d = v - m;
            u += 1;
            m += d / (REAL)u;
            s += d * (v - m);
        }
    }
    m = 0;
    s = 0;
    uint p = 0;
    REAL sum = 0;
    for (uint i = 0; i < stop; ++i) {
        const uint e = order[(LONG)i * q.N + c];
        const bool kept = keep[e] != 0;
        if (i >= q.first) {
            const uint a = i - q.first;
            const LONG at = (LONG)a * q.N + c;
            const REAL median = sorted[(LONG)i * q.N + c];
            const REAL su = above[at + (LONG)q.R * q.N];
            u = q.kept - p - (kept ? 1 : 0);
            const uint col = kept ? q.accepted : q.rejected;
            IN(REAL) t = tab + ((LONG)(a * q.totals + col) * (q.n + 1) + p) * 5;
            const REAL mp = p ? m - median : (REAL)0;
            const REAL mu = u ? above[at] - median : (REAL)0;
            sum += t[0] * mp * mp + 2 * t[1] * mp * mu + t[2] * mu * mu;
            if (p > 1) sum += t[3] * s / (REAL)(p - 1);
            if (u > 1) sum += t[4] * su / (REAL)(u - 1);
        }
        if (kept) {
            const REAL v = z[(LONG)e * q.N + c], d = v - m;
            p += 1;
            m += d / (REAL)p;
            s += d * (v - m);
        }
    }
    out[c] = sum;
}
"""
