"""Test the exact cross-validation."""
# License: BSD-3-Clause

import itertools
import sys
from fractions import Fraction

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

import mne

import autoreject
from autoreject import AutoReject, compute_thresholds, read_auto_reject

pytest.importorskip('numba')

from autoreject._exact import (_ExactConsensusLoss, _exact_thresh_loss,  # noqa: E402
                               _first_minimum, _odd_test_size)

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


def test_exact_input():
    """Test the checks of the input."""
    sizes = [_odd_test_size(n) for n in range(5, 300)]
    assert all(size % 2 for size in sizes)
    assert_allclose(sizes, 0.2 * np.arange(5, 300), atol=1)
    X = np.random.default_rng(6).normal(size=(12, 2, 5))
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
    with pytest.raises(ImportError, match='need numba'):
        AutoReject(cv='exact', verbose=False).fit(epochs)
    with pytest.raises(ImportError, match='need numba'):
        compute_thresholds(epochs, method='exact', verbose=False)
