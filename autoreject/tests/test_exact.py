"""Test the exact cross-validation."""
# License: BSD-3-Clause

import itertools
import subprocess
import sys
from fractions import Fraction

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

import mne

import autoreject
from autoreject import AutoReject, compute_thresholds, read_auto_reject
from autoreject.autoreject import _interpolate_bad_epochs
from autoreject.utils import clean_by_interp

pytest.importorskip('numba')

from autoreject import _exact  # noqa: E402
from autoreject._exact import (_ExactConsensusLoss, _exact_thresh_loss,  # noqa: E402
                               _first_minimum, _log_factorials,
                               _median_rank_law, _odd_test_size)

RTOL = 1e-12


def _data(kind, n, rng):
    x = rng.standard_t(2, (n, 3, 4)) * 1e-5
    if kind == 'ties':
        x = np.round(x * 1e5) * 1e-5
    elif kind == 'constant':
        x[:, :, 0] = 0.
    elif kind == 'outlier':
        x[1] *= 1e3
    return x


def _enumerate(x, z, keep, m):
    """Average over every split with a non-empty train set."""
    losses = list()
    for test in map(list, itertools.combinations(range(len(x)), m)):
        train = keep.copy()
        train[test] = False
        if train.any():
            losses.append(np.mean(
                (np.median(x[test], axis=0) - z[train].mean(axis=0)) ** 2))
    return np.mean(losses) if losses else np.inf


kinds = pytest.mark.parametrize(
    'kind', ('plain', 'ties', 'constant', 'outlier'))


@kinds
@pytest.mark.parametrize('n, m', [(6, 1), (8, 3), (11, 5), (12, 3)])
def test_exact_thresh_loss(kind, n, m):
    """Test the loss of the thresholds against all the splits."""
    X = _data(kind, n, np.random.default_rng(n * 10 + m))
    threshes, loss = _exact_thresh_loss(X, m)
    ptp = np.ptp(X, axis=2)
    for ch in range(X.shape[1]):
        want = [_enumerate(X[:, ch], X[:, ch], ptp[:, ch] <= thresh, m)
                for thresh in threshes[ch]]
        assert_allclose(loss[ch], want, rtol=RTOL)


@kinds
@pytest.mark.parametrize('n, m', [(8, 3), (11, 5)])
def test_exact_consensus_loss(kind, n, m):
    """Test the loss of the kept epochs against all the splits."""
    rng = np.random.default_rng(n + m)
    X = _data(kind, n, rng)
    X_interp = X + rng.normal(size=X.shape) * 1e-5
    keep = np.zeros((6, n), dtype=bool)
    for k, size in enumerate((0, 1, 2, m + 1, n)):
        keep[k, rng.permutation(n)[:size]] = True
    keep[5] = keep[2]  # the same epochs twice
    exact_loss = _ExactConsensusLoss(X, keep, m)
    for Z in (X, X_interp):
        want = [_enumerate(X, Z, k, m) for k in keep]
        assert_allclose(exact_loss(Z), want, rtol=RTOL)


def test_exact_loss_outlier():
    """Test that a huge artifact does not make the loss inaccurate."""
    n, m = 9, 3
    x = [Fraction(i * i - 7 * i + 3, 8) for i in range(n - 1)]
    x += [Fraction(10 ** 6)]
    errs = list()
    for test in itertools.combinations(range(n), m):
        train = [x[i] for i in range(n - 1) if i not in test]
        errs.append((sorted(x[i] for i in test)[m // 2] -
                     sum(train) / len(train)) ** 2)
    X = np.array(x, dtype=float).reshape(n, 1, 1)
    keep = np.arange(n)[np.newaxis] < n - 1
    assert_allclose(_ExactConsensusLoss(X, keep, m)(X),
                    float(sum(errs) / len(errs)), rtol=RTOL)


def test_exact_loss_order_and_jobs():
    """Test that the epoch order and the number of threads do not matter."""
    rng = np.random.default_rng(3)
    X = _data('plain', 60, rng)
    threshes, loss = _exact_thresh_loss(X)
    threshes_2, loss_2 = _exact_thresh_loss(X[rng.permutation(60)])
    assert_array_equal(threshes, threshes_2)
    assert_allclose(loss, loss_2, rtol=RTOL)
    keep = rng.random((3, 60)) < 0.8
    assert_array_equal(_ExactConsensusLoss(X, keep, n_jobs=1)(X),
                       _ExactConsensusLoss(X, keep, n_jobs=2)(X))

    # two thresholds with the same loss: rounding must not decide
    X = np.array([[0, -2], [-2, 2], [1, -1], [0, -1], [1, 0]], float)
    best = set()
    for perm in itertools.permutations(range(5)):
        threshes, loss = _exact_thresh_loss(X[list(perm), np.newaxis], 3)
        best.add(threshes[0, _first_minimum(loss[0])])
    assert len(best) == 1
    assert _first_minimum(np.array([2., 1. + 1e-12, 1.])) == 1
    assert _first_minimum(np.array([2., 1. + 1e-8, 1.])) == 2


def test_exact_input():
    """Test the checks of the input."""
    sizes = [_odd_test_size(n) for n in range(5, 300)]
    assert all(size % 2 for size in sizes)
    assert_allclose(sizes, 0.2 * np.arange(5, 300), atol=1)
    # the dropped terms are negligible
    _, w = _median_rank_law(200, 39, _log_factorials(200))
    assert_allclose(w.sum(), 1., rtol=1e-11)
    X = np.random.default_rng(6).normal(size=(12, 2, 5))
    with pytest.raises(ValueError, match='at least 2 epochs'):
        _exact_thresh_loss(X[:1])
    with pytest.raises(ValueError, match='must be odd'):
        _exact_thresh_loss(X, 4)
    with pytest.raises(ValueError, match='No candidate'):
        _first_minimum(np.array([np.inf, np.inf]))
    X[3, 1, 2] = np.nan
    with pytest.raises(ValueError, match='must be finite'):
        _exact_thresh_loss(X, 3)
    with pytest.raises(ValueError, match='must be finite'):
        _ExactConsensusLoss(X, np.ones((1, 12), bool), 3)


def _simulate_epochs(n_epochs=30, n_channels=16):
    """Simulate EEG epochs, some with one bad channel and some with many."""
    rng = np.random.default_rng(0)
    montage = mne.channels.make_standard_montage('biosemi16')
    info = mne.create_info(montage.ch_names[:n_channels], 100., 'eeg')
    data = rng.normal(size=(n_epochs, n_channels, 50)) * 5e-6
    data += 5e-6 * np.sin(np.linspace(0, 10, 50))
    data[:4, 2] *= 20
    data[4:7, :12] *= 20
    return mne.EpochsArray(data, info, verbose='error').set_montage(montage)


def test_exact_autoreject_enumerate(monkeypatch):
    """Test what AutoReject scores against all the splits."""
    # thresholds: the epochs and their interpolated copies
    epochs = _simulate_epochs(6)
    X = np.concatenate([epochs.get_data(copy=False),
                        clean_by_interp(epochs, verbose=False).get_data()])
    threshes = compute_thresholds(epochs, method='exact', verbose=False)
    for ch in (0, 2, 13):
        ptp = np.ptp(X[:, ch], axis=1)
        loss = [_enumerate(X[:, ch], X[:, ch], ptp <= thresh, 3)
                for thresh in np.sort(ptp)]
        assert threshes[epochs.ch_names[ch]] == np.sort(ptp)[np.argmin(loss)]

    # the target is the raw data, and the train mean the interpolated data
    epochs = _simulate_epochs(11)
    n_interpolate, consensus = [1, 4], [0.5, 0.75, 1.]
    kwargs = dict(n_interpolate=n_interpolate, consensus=consensus, cv='exact',
                  thresh_method='exact', verbose=False)
    ar = AutoReject(**kwargs).fit(epochs)
    X = epochs.get_data()
    ptp = np.ptp(X, axis=2)
    bad = ptp > [ar.threshes_[ch] for ch in epochs.ch_names]
    counts = bad.sum(axis=1)
    assert 0.75 * 16 in counts  # rejected: as many bad channels as consensus
    worst = np.argsort(-np.where(bad, ptp, -1.), axis=1)
    n_repaired = 0
    for jdx, n_interp in enumerate(n_interpolate):
        n_repaired += n_interp  # as with other cv, on top of the previous ones
        epochs_interp = epochs.copy()
        _interpolate_bad_epochs(
            epochs_interp, [[epochs.ch_names[ch] for ch in row[:min(n_repaired, k)]]
                            for row, k in zip(worst, counts)],
            picks=np.arange(16), verbose=False)
        want = [_enumerate(X, epochs_interp.get_data(), counts < c * 16, 3)
                for c in consensus]
        assert_allclose(ar.loss_['eeg'][:, jdx, 0], want, rtol=1e-9)

    # the first of the tied candidates wins, and n_jobs is used in both stages
    n_threads, seen = _exact.nb.config.NUMBA_NUM_THREADS, list()
    _exact.nb.set_num_threads(n_threads)
    numba_threads = _exact._numba_threads
    monkeypatch.setattr(_exact, '_numba_threads',
                        lambda n: seen.append(n) or numba_threads(n))
    compute_thresholds(epochs, method='exact', n_jobs=1, verbose=False)
    assert seen == [1]
    assert _exact.nb.get_num_threads() == n_threads
    seen.clear()
    monkeypatch.setattr(_exact, '_TIE_RTOL', 1e9)
    ar = AutoReject(n_jobs=2, **kwargs).fit(epochs)
    assert len(seen) > 1 and set(seen) == {2}
    X_interp = clean_by_interp(epochs, verbose=False).get_data()
    assert_array_equal(
        list(ar.threshes_.values()),
        np.minimum(ptp.min(axis=0), np.ptp(X_interp, axis=2).min(axis=0)))

    ar = AutoReject(random_state=0, **dict(
        kwargs, consensus=[1., 0.5],
        thresh_method='bayesian_optimization')).fit(epochs)
    assert ar.loss_['eeg'].argmin() > 0
    assert ar.consensus_['eeg'] == 1. and ar.n_interpolate_['eeg'] == 1

    # every consensus is too low
    with pytest.raises(ValueError, match='eeg.*consensus'):
        AutoReject(**dict(kwargs, n_interpolate=[4],
                          consensus=[0.25])).fit(epochs)


def test_exact_threads_and_cache(monkeypatch):
    """Test calls from several threads, and a read-only installation."""
    # in another process, because numba aborts it if the calls overlap
    code = """
import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import autoreject
assert 'numba' not in sys.modules  # it is slow to import
from autoreject._exact import _ExactConsensusLoss, _exact_threshes
X = np.random.default_rng(0).normal(size=(60, 4, 20))
def run(_):
    keep = np.ones((1, 60), bool)
    return _exact_threshes(X) + list(_ExactConsensusLoss(X, keep)(X))
want = run(0)
with ThreadPoolExecutor(3) as pool:
    assert all(got == want for got in pool.map(run, range(12)))
"""
    subprocess.run([sys.executable, '-c', code], check=True)

    njit = _exact.nb.njit

    def no_cache_dir(*args, cache=False, **kwargs):
        if cache:
            raise RuntimeError('cannot cache function: no locator available')
        return njit(*args, **kwargs)

    monkeypatch.setattr(_exact.nb, 'njit', no_cache_dir)
    assert _exact._njit()(lambda x: x + 1)(1) == 2


def test_exact_autoreject(tmp_path, monkeypatch):
    """Test the exact option of AutoReject and compute_thresholds."""
    epochs = _simulate_epochs()
    kwargs = dict(n_interpolate=[1, 4], consensus=[0.2, 0.5, 1.], cv='exact',
                  thresh_method='exact', verbose=False)
    ar = AutoReject(random_state=0, **kwargs)
    epochs_clean, log = ar.fit_transform(epochs, return_log=True)
    assert ar.loss_['eeg'].shape == (3, 2, 1)
    assert np.isinf(ar.loss_['eeg'][0, 1, 0])  # consensus below n_interpolate
    assert_array_equal(np.where(log.bad_epochs)[0], [4, 5, 6])
    assert (log.labels[:4, 2] == 2).all()
    assert len(epochs_clean) == 27
    threshes = compute_thresholds(epochs, method='exact', verbose=False)
    assert threshes == ar.threshes_

    # neither the seed, nor the order of the epochs, nor n_jobs matter
    order = np.random.default_rng(1).permutation(len(epochs))
    ar_2 = AutoReject(random_state=1, n_jobs=2, **kwargs).fit(epochs[order])
    assert ar_2.threshes_ == ar.threshes_
    assert ar_2.consensus_ == ar.consensus_
    assert ar_2.n_interpolate_ == ar.n_interpolate_
    assert_array_equal(ar_2.get_reject_log(epochs).labels, log.labels)

    # each stage can be exact on its own
    kwargs_cv = dict(kwargs, thresh_method='bayesian_optimization')
    ar_cv = AutoReject(random_state=0, **kwargs_cv).fit(epochs)
    assert ar_cv.loss_['eeg'].shape == (3, 2, 1)
    ar_thresh = AutoReject(random_state=0, **dict(kwargs, cv=5)).fit(epochs)
    assert ar_thresh.loss_['eeg'].shape == (3, 2, 5)
    assert ar_thresh.threshes_ == ar.threshes_

    fname = tmp_path / 'autoreject.hdf5'
    ar.save(fname)
    ar_3 = read_auto_reject(fname)
    assert ar_3.cv == ar_3.thresh_method == 'exact'
    assert_array_equal(ar_3.get_reject_log(epochs).labels, log.labels)

    with pytest.raises(ValueError, match="cv must be 'exact'"):
        AutoReject(cv='foo', verbose=False).fit(epochs)
    # without numba
    monkeypatch.setitem(sys.modules, 'autoreject._exact', None)
    monkeypatch.delattr(autoreject, '_exact')
    # it fails before any computation
    monkeypatch.setattr(autoreject.autoreject, '_precompute_interp', None)
    with pytest.raises(ImportError, match='need numba'):
        AutoReject(cv='exact', verbose=False).fit(epochs)
    with pytest.raises(ImportError, match='need numba'):
        compute_thresholds(epochs, method='exact', verbose=False)
