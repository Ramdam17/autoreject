"""Exact threshold selection for many epochs, with NumPy only.

The method and the constants are the ones of _numba_pruning, which explains them.
"""
# License: BSD-3-Clause

import numpy as np
from joblib import Parallel, delayed, effective_n_jobs

from ._common import log_probability, median_rank_law
from ._pruning_constants import (BINOMIAL, CONVERGED, MARGIN, MAX_REL_VAR,
                                 MIN_MEAN, NEGLIGIBLE, ORDER)

# The exact loss of one remaining candidate takes the time of this number of
# values, epochs times time points, of a channel whose candidates are all
# computed. Measured on an Apple M4 Max; it only decides which of two exact
# computations is run.
CANDIDATE_COST = 10000

# From this number of epochs, the candidates that remain are always the ones
# computed, and threads share them. All the candidates of a channel were
# measured to take longer there, and threads to be as fast as processes.
# With 360 epochs, six threads were measured to take as long as one.
MAX_WHOLE = 800


def threads(n_jobs):
    """Get what runs delayed calls in n_jobs threads, and keeps their order.

    NumPy lets several threads run at the same time on arrays of this size.
    """
    return Parallel(n_jobs=n_jobs, prefer='threads')


def _train_size_law(n, m, lf):
    """Get what the bounds need about the number of kept train epochs."""
    g, a = np.arange(1, n + 1)[:, None], np.arange(m + 1)[None]
    prob = np.exp(log_probability(n, g, m, a, lf))
    k = np.maximum(g - a, 0)
    empty = np.where(k == 0, prob, 0.).sum(axis=1)
    prob[k == 0] = 0.
    total = prob.sum(axis=1, keepdims=True)
    prob /= np.where(total > 0, total, 1.)
    inv = 1. / np.maximum(k, 1)
    inverse = (prob * inv).sum(axis=1, keepdims=True)
    spread = (prob * k * (1. - k / g) * (inv - inverse) ** 2).sum(axis=1)
    return inverse.ravel(), spread, empty


def _centered_moments(pop, n, h, lf):
    """Get E[(a - E[a]) ** j], as [kept, j], for a kept among h of pop."""
    out = np.zeros((n + 1, ORDER + 2))
    a = np.arange(h + 1)[None]
    kept = np.arange(pop + 1)[:, None]
    power = np.exp(log_probability(pop, kept, h, a, lf))
    power /= power.sum(axis=1, keepdims=True)
    dev = a - h * kept / max(pop, 1)
    for j in range(ORDER + 2):
        out[:pop + 1, j] = power.sum(axis=1)
        power *= dev
    return out


class _Channel:
    """One channel, centered on the mean of the test median.

    Parameters
    ----------
    x : array, shape (n_epochs, n_times)
        The data, sorted by peak-to-peak.
    ranks, w : array, shape (n_ranks,)
        The law of the rank of the test median.
    """

    def __init__(self, x, ranks, w):
        self.at = np.argsort(x, axis=0, kind='stable')  # position of each rank
        self.xs = np.take_along_axis(x, self.at, axis=0)
        # around the median value first: a large offset would cost precision
        center = self.xs[len(x) // 2].copy()
        self.xs -= center
        mean = w @ self.xs[ranks] / w.sum()
        self.xs -= mean
        self.x = x - center - mean
        self.medians = self.xs[ranks]
        self.var = w @ self.medians ** 2


def _bounds(channel, h, ranks, w, inverse, spread, empty):
    """Get a lower and an upper bound of the loss, shape (n_epochs,)."""
    x, n = channel.x, len(channel.x)
    # covariance of the median with each epoch being a train epoch, by rank
    cov = np.zeros((n + 1, x.shape[1]))
    above = n - 1 - ranks
    side = w * np.where(ranks > 0, 1. - h / np.maximum(ranks, 1), 1.)
    cov[ranks] = side[:, None] * channel.medians
    cov = np.cumsum(cov[::-1], axis=0)[::-1][1:]  # medians above the epoch
    side = w * np.where(above > 0, 1. - h / np.maximum(above, 1), 1.)
    below = np.zeros((n + 1, x.shape[1]))
    below[ranks + 1] = side[:, None] * channel.medians
    cov = cov + np.cumsum(below, axis=0)[:-1]
    by_position = np.empty(cov.shape)
    np.put_along_axis(by_position, channel.at, cov, axis=0)

    size = np.arange(1, n + 1)[:, None]
    total = np.cumsum(x, axis=0)
    mu = total / size
    square = np.maximum(np.cumsum(x ** 2, axis=0) - total * mu, 0.)
    cross = (np.cumsum(x * by_position, axis=0) -
             mu * np.cumsum(by_position, axis=0))
    s2 = square / np.maximum(size - 1, 1)
    inverse, spread, empty = (v[:, None] for v in (inverse, spread, empty))
    own = mu ** 2 + s2 * np.maximum(inverse - 1. / size, 0.)
    middle = own + channel.var - 2. * inverse * cross
    error = 2. * np.sqrt(channel.var * s2 * spread)
    error += MARGIN * (own + channel.var)
    low = np.sqrt(own) - np.sqrt(channel.var / np.maximum(1. - empty, 1e-300))
    unbounded = empty > NEGLIGIBLE
    lower = np.where(unbounded, np.maximum(low, 0.) ** 2, middle - error)
    upper = np.where(unbounded, np.inf, middle + error)
    return lower.mean(axis=1), upper.mean(axis=1)


def _drawn_variance(pop, kept, h):
    """Get the variance of the number of kept epochs among h drawn."""
    share = h / np.maximum(pop, 1)
    return (kept * share * (1. - share) * (pop - kept) /
            np.maximum(pop - 1, 1))


def _shares(p, size, h, ranks, moments, n, lf):
    """Get P(K > 0) and the mean share of K below the median.

    Parameters
    ----------
    p : array, shape (n_p,)
        The numbers of kept epochs below the median.
    size : int
        The number of kept epochs, except for the median.

    Returns
    -------
    some, share : array, shape (n_ranks, n_p)
        The values, or 0 for the impossible numbers.
    """
    r, p = ranks[:, None], p[None]
    above, u = n - 1 - r, size - p
    possible = (p <= r) & (u >= 0) & (u <= above)
    p, u = np.where(possible, p, 0), np.where(possible, u, 0)
    mean_p = p - h * p / np.maximum(r, 1)
    mean_k = mean_p + u - h * u / np.maximum(above, 1)
    var_k = _drawn_variance(r, p, h) + _drawn_variance(above, u, h)
    series = possible & ((mean_k >= MIN_MEAN) | (
        (mean_k > 0.5) & (var_k <= MAX_REL_VAR * mean_k ** 2)))
    some, share = series.astype(float), np.zeros(p.shape)
    i, col = np.nonzero(series)
    if len(i):
        mean_p, mean_k = mean_p[i, col], mean_k[i, col]
        a = moments[i, p[i, col]].T
        b = moments[len(moments) - 1 - i, u[i, col]].T
        total, scale, small = np.zeros(len(i)), 1. / mean_k, 0
        for j in range(ORDER + 1):
            term = sum(BINOMIAL[j, k] * b[j - k] * (mean_p * a[k] - a[k + 1])
                       for k in range(j + 1)) * scale
            total += term
            scale /= mean_k
            small = (small + 1 if (abs(term) <= CONVERGED * abs(total)).all()
                     else 0)
            if small == 2:
                break
        share[i, col] = total
    # few kept epochs: sum over the numbers d and k of train epochs on both sides
    direct = possible & ~series
    for i in np.flatnonzero(direct.any(axis=1)):
        col = np.flatnonzero(direct[i])
        this_p, this_u = p[i, col][:, None], u[i, col][:, None]
        d, k = np.arange(this_p.max() + 1), np.arange(this_u.max() + 1)
        left = np.exp(log_probability(ranks[i], this_p, h, this_p - d, lf))
        right = np.exp(
            log_probability(n - 1 - ranks[i], this_u, h, this_u - k, lf))
        total = np.add.outer(d, k)
        some[i, col] = ((left @ (total > 0)) * right).sum(axis=1)
        share[i, col] = (
            ((left * d) @ (1. / np.maximum(total, 1))) * right).sum(axis=1)
    return some, share


def _loss(channel, size, h, ranks, w, inverse, moments, lf):
    """Get the exact loss of one candidate that keeps size epochs."""
    n = len(channel.x)
    x = channel.x[:size]
    mu = x.mean(axis=0)
    s2 = x.var(axis=0, ddof=1) if size > 1 else 0.
    keep = channel.at < size
    p = np.cumsum(keep, axis=0)[ranks]
    below = np.cumsum(channel.xs * keep, axis=0)[ranks]
    keep, medians = keep[ranks], channel.medians
    p -= keep  # strictly below the median
    below -= medians * keep
    above = size * mu - below - medians * keep
    values = np.arange(p.min(), p.max() + 1)
    some, share = np.zeros((2,) + p.shape)
    rows = np.arange(len(ranks))[:, None]
    for kept in (False, True):  # the median is not in the train set
        here = keep == kept
        if here.any():
            this_some, this_share = _shares(
                values, size - kept, h, ranks, moments, n, lf)
            np.copyto(some, this_some[rows, p - values[0]], where=here)
            np.copyto(share, this_share[rows, p - values[0]], where=here)
    u = size - p - keep
    cross = medians * (share * below / np.maximum(p, 1) +
                       (some - share) * above / np.maximum(u, 1))
    rest = w @ (some * medians ** 2 - 2. * cross) / (w @ some)
    return (mu ** 2 + s2 * (inverse[size - 1] - 1. / size) + rest).mean()


def _candidates(x, last, h, ranks, w, law):
    """Get one channel, and the candidates of it that can be the best."""
    channel = _Channel(x, ranks, w)
    lower, upper = _bounds(channel, h, ranks, w, *law)
    possible = lower[last] <= upper[last].min() * (1. + MARGIN)
    return channel, np.unique(last[possible])


def _channel_loss(x, last, h, ranks, w, law, moments, lf, cost, most):
    """Get the loss of the candidates of one channel that can be the best.

    Returns None if computing all its candidates is faster: each one that
    remains takes the time of cost values of them, and they have most values.
    """
    channel, positions = _candidates(x, last, h, ranks, w, law)
    if len(positions) * cost > most:
        return None
    loss = np.full(len(last), np.inf)
    for position in positions:
        loss[position] = _loss(
            channel, position + 1, h, ranks, w, law[0], moments, lf)
    return loss


def pruned_loss(X, order, last, m, lf, n_jobs=1):
    """Get the exact loss of the candidates that can be the best ones.

    Parameters
    ----------
    X : array, shape (n_epochs, n_channels, n_times)
        The data.
    order, last : array
        See sort_epochs.
    m : int
        The (odd) number of test epochs.
    lf : array, shape (n_epochs + 1,)
        The logarithms of the factorials.
    n_jobs : int
        The number of processes, or of threads from MAX_WHOLE epochs.

    Returns
    -------
    loss : array, shape (n_channels, n_epochs)
        The loss of each number of kept epochs, or infinity where another
        candidate is certain to have a lower loss.
    whole : array of int
        The channels left out: computing all their candidates is faster than
        computing those that remain, see _numba_pruning.
    """
    n, h = len(X), m // 2
    ranks, w = median_rank_law(n, m, lf)
    law = _train_size_law(n, m, lf)
    moments = np.stack(threads(n_jobs)(
        delayed(_centered_moments)(pop, n, h, lf)
        for pop in range(ranks[0], n - ranks[0])))
    loss = np.full(last.shape, np.inf)
    if n < MAX_WHOLE:
        # one channel at a time for each process
        found = Parallel(n_jobs=n_jobs, batch_size=1)(
            delayed(_channel_loss)(
                X[order[:, ch], ch], last[ch], h, ranks, w, law, moments, lf,
                CANDIDATE_COST, n * X.shape[2])
            for ch in range(len(last)))
        whole = [ch for ch, this_loss in enumerate(found) if this_loss is None]
        for ch in np.setdiff1d(np.arange(len(last)), whole):
            loss[ch] = found[ch]
        return loss, np.array(whole, dtype=int)
    # A channel can have forty times the candidates of another one, so the
    # threads share the candidates. A few channels at a time, for the memory.
    run, step = threads(n_jobs), 2 * effective_n_jobs(n_jobs)
    for start in range(0, len(last), step):
        chs = range(start, min(start + step, len(last)))
        found = run(delayed(_candidates)(
            X[order[:, ch], ch], last[ch], h, ranks, w, law) for ch in chs)
        jobs = [(ch, channel, position)
                for ch, (channel, positions) in zip(chs, found)
                for position in positions]
        values = run(delayed(_loss)(
            channel, position + 1, h, ranks, w, law[0], moments, lf)
            for _, channel, position in jobs)
        for (ch, _, position), value in zip(jobs, values):
            loss[ch, position] = value
    return loss, np.array([], dtype=int)
