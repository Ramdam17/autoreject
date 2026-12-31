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

from autoreject import (AutoReject, compute_thresholds,
                        read_auto_reject)
from autoreject._exact import _common, first_minimum, get_backend
from autoreject.autoreject import _interpolate_bad_epochs
from autoreject.utils import clean_by_interp

SINGLE = sys.platform == 'darwin'  # the precision of the GPU
RTOL = dict(numpy=1e-12, numba=1e-12, gpu=1e-5 if SINGLE else 1e-12)


def _skip_if_missing(name):
    """Get a version of the exact cross-validation."""
    try:
        return get_backend(name)
    except (ImportError, RuntimeError) as exc:
        pytest.skip(str(exc))


@pytest.fixture(params=('numpy', 'numba', 'gpu'))
def backend(request):
    """Get the name of each version that can run here."""
    _skip_if_missing(request.param)
    return request.param


@pytest.fixture
def gpu():
    """Get the version that runs on the GPU."""
    return _skip_if_missing('gpu')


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
def test_exact_thresh_loss(kind, n, m, backend):
    """Test the loss of the thresholds against all the splits."""
    X = _data(kind, n, np.random.default_rng(n * 10 + m))
    threshes, loss = get_backend(backend).thresh_loss(X, m)
    ptp = np.ptp(X, axis=2)
    for ch in range(X.shape[1]):
        want = [_enumerate(X[:, ch], X[:, ch], ptp[:, ch] <= thresh, m)
                for thresh in threshes[ch]]
        assert_allclose(loss[ch], want, rtol=RTOL[backend])


@kinds
@pytest.mark.parametrize('n, m', [(8, 3), (11, 5)])
def test_exact_consensus_loss(kind, n, m, backend):
    """Test the loss of the kept epochs against all the splits."""
    rng = np.random.default_rng(n + m)
    X = _data(kind, n, rng)
    X_interp = X + rng.normal(size=X.shape) * 1e-5
    keep = np.zeros((6, n), dtype=bool)
    for k, size in enumerate((0, 1, 2, m + 1, n)):
        keep[k, rng.permutation(n)[:size]] = True
    keep[5] = keep[2]  # the same epochs twice
    exact_loss = get_backend(backend).ConsensusLoss(X, keep, m)
    for Z in (X, X_interp):
        want = [_enumerate(X, Z, k, m) for k in keep]
        assert_allclose(exact_loss(Z), want, rtol=RTOL[backend])


def test_exact_loss_outlier(backend):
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
    assert_allclose(get_backend(backend).ConsensusLoss(X, keep, m)(X),
                    float(sum(errs) / len(errs)), rtol=RTOL[backend])


def test_exact_loss_order_and_jobs(backend):
    """Test that the epoch order and the number of threads do not matter."""
    module, rng = get_backend(backend), np.random.default_rng(3)
    X = _data('plain', 60, rng)
    threshes, loss = module.thresh_loss(X)
    threshes_2, loss_2 = module.thresh_loss(X[rng.permutation(60)])
    assert_array_equal(threshes, threshes_2)
    assert_allclose(loss, loss_2, rtol=RTOL[backend])
    assert_array_equal(loss, module.thresh_loss(X, n_jobs=2)[1])
    keep = rng.random((3, 60)) < 0.8
    assert_array_equal(module.ConsensusLoss(X, keep, n_jobs=1)(X),
                       module.ConsensusLoss(X, keep, n_jobs=2)(X))

    # two thresholds with the same loss: rounding must not decide
    X = np.array([[0, -2], [-2, 2], [1, -1], [0, -1], [1, 0]], float)
    best = set()
    for perm in itertools.permutations(range(5)):
        threshes, loss = module.thresh_loss(X[list(perm), np.newaxis], 3)
        best.add(threshes[0, first_minimum(loss[0])])
    assert len(best) == 1
    assert first_minimum(np.array([2., 1. + 1e-12, 1.])) == 1
    assert first_minimum(np.array([2., 1. + 1e-8, 1.])) == 2


def test_exact_input(backend):
    """Test the checks of the input."""
    module = get_backend(backend)
    sizes = [_common.odd_test_size(n) for n in range(5, 300)]
    assert all(size % 2 for size in sizes)
    assert_allclose(sizes, 0.2 * np.arange(5, 300), atol=1)
    # the dropped terms are negligible
    _, w = _common.median_rank_law(200, 39, _common.log_factorials(200))
    assert_allclose(w.sum(), 1., rtol=1e-11)
    X = np.random.default_rng(6).normal(size=(12, 2, 5))
    with pytest.raises(ValueError, match='at least 2 epochs'):
        module.thresh_loss(X[:1])
    with pytest.raises(ValueError, match='must be odd'):
        module.thresh_loss(X, 4)
    with pytest.raises(ValueError, match='No candidate'):
        first_minimum(np.array([np.inf, np.inf]))
    X[3, 1, 2] = np.nan
    with pytest.raises(ValueError, match='must be finite'):
        module.thresh_loss(X, 3)
    with pytest.raises(ValueError, match='must be finite'):
        module.ConsensusLoss(X, np.ones((1, 12), bool), 3)
    X[3, 1, 2] = 0.
    with pytest.raises(ValueError, match='same shape'):
        module.ConsensusLoss(X, np.ones((1, 12), bool), 3)(X[:, :1])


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


def test_exact_autoreject_enumerate(backend, monkeypatch):
    """Test what AutoReject scores against all the splits."""
    # thresholds: the epochs and their interpolated copies
    epochs = _simulate_epochs(6)
    X = np.concatenate([epochs.get_data(copy=False),
                        clean_by_interp(epochs, verbose=False).get_data()])
    threshes = compute_thresholds(epochs, method='exact', verbose=False,
                                  backend=backend)
    for ch in (0, 2, 13):
        ptp = np.ptp(X[:, ch], axis=1)
        loss = [_enumerate(X[:, ch], X[:, ch], ptp <= thresh, 3)
                for thresh in np.sort(ptp)]
        assert threshes[epochs.ch_names[ch]] == np.sort(ptp)[np.argmin(loss)]

    # the target is the raw data, and the train mean the interpolated data
    epochs = _simulate_epochs(11)
    n_interpolate, consensus = [1, 4], [0.5, 0.75, 1.]
    kwargs = dict(n_interpolate=n_interpolate, consensus=consensus, cv='exact',
                  thresh_method='exact', verbose=False, backend=backend)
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
        assert_allclose(ar.loss_['eeg'][:, jdx, 0], want,
                        rtol=max(1e-9, RTOL[backend]))

    # the first of the tied candidates wins
    monkeypatch.setattr(_common, 'TIE_RTOL', 1e9)
    ar = AutoReject(**kwargs).fit(epochs)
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


def test_exact_numba_threads(monkeypatch):
    """Test the number of threads, and calls from several of them."""
    module = _skip_if_missing('numba')
    nb, numba_threads, seen = module.nb, module.numba_threads, list()
    n_threads = nb.config.NUMBA_NUM_THREADS
    nb.set_num_threads(n_threads)
    monkeypatch.setattr(module, 'numba_threads',
                        lambda n: seen.append(n) or numba_threads(n))
    epochs = _simulate_epochs(11)
    AutoReject(n_interpolate=[1], cv='exact', thresh_method='exact', n_jobs=2,
               backend='numba', verbose=False).fit(epochs)
    assert len(seen) > 2 and set(seen) == {2}  # in both stages
    assert nb.get_num_threads() == n_threads

    # in another process, because numba aborts it if the calls overlap
    code = """
import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import autoreject
assert 'numba' not in sys.modules  # it is slow to import
from autoreject._exact import exact_threshes, get_backend
X = np.random.default_rng(0).normal(size=(60, 4, 20))
def run(_):
    exact_loss = get_backend('numba').ConsensusLoss(X, np.ones((1, 60), bool))
    return exact_threshes(X, 'numba') + list(exact_loss(X))
want = run(0)
with ThreadPoolExecutor(3) as pool:
    assert all(got == want for got in pool.map(run, range(12)))
"""
    subprocess.run([sys.executable, '-c', code], check=True)

    njit = nb.njit

    def no_cache_dir(*args, cache=False, **kwargs):
        if cache:
            raise RuntimeError('cannot cache function: no locator available')
        return njit(*args, **kwargs)

    monkeypatch.setattr(nb, 'njit', no_cache_dir)
    assert module._njit()(lambda x: x + 1)(1) == 2


def test_exact_backends(monkeypatch):
    """Test the choice of the version."""
    epochs = _simulate_epochs(11)
    with pytest.raises(ValueError, match="backend must be one of 'auto'"):
        get_backend('foo')
    # without numba, whether it is installed or not
    for name in ('_numba', '_metal', '_cuda'):
        monkeypatch.setitem(sys.modules, 'autoreject._exact.' + name, None)
    assert get_backend('auto').__name__ == 'autoreject._exact._numpy'
    compute_thresholds(epochs, method='exact', verbose=False)
    # it fails before any computation
    monkeypatch.setattr('autoreject.autoreject._precompute_interp', None)
    for name, match in (('numba', 'needs numba'), ('gpu', 'needs .*numba')):
        with pytest.raises(ImportError, match=match):
            AutoReject(cv='exact', backend=name, verbose=False).fit(epochs)
        with pytest.raises(ImportError, match=match):
            compute_thresholds(epochs, method='exact', backend=name,
                               verbose=False)


def test_exact_autoreject(tmp_path, backend):
    """Test the exact option of AutoReject and compute_thresholds."""
    epochs = _simulate_epochs()
    kwargs = dict(n_interpolate=[1, 4], consensus=[0.2, 0.5, 1.], cv='exact',
                  thresh_method='exact', verbose=False, backend=backend)
    ar = AutoReject(random_state=0, **kwargs)
    assert "backend='%s'" % backend in repr(ar)
    epochs_clean, log = ar.fit_transform(epochs, return_log=True)
    assert ar.loss_['eeg'].shape == (3, 2, 1)
    assert np.isinf(ar.loss_['eeg'][0, 1, 0])  # consensus below n_interpolate
    assert_array_equal(np.where(log.bad_epochs)[0], [4, 5, 6])
    assert (log.labels[:4, 2] == 2).all()
    assert len(epochs_clean) == 27
    threshes = compute_thresholds(epochs, method='exact', verbose=False,
                                  backend=backend)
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
    assert ar_3.backend == backend
    assert_array_equal(ar_3.get_reject_log(epochs).labels, log.labels)

    with pytest.raises(ValueError, match="cv must be 'exact'"):
        AutoReject(cv='foo', verbose=False).fit(epochs)
    state = ar.__getstate__()
    del state['backend']  # saved before it existed
    ar_3.__setstate__(state)
    assert ar_3.backend == 'auto'


@pytest.mark.parametrize('backend', ('numba', 'gpu'), indirect=True)
@pytest.mark.parametrize('n, n_ch, n_t', [
    (2, 2, 5), (3, 1, 7), (41, 5, 33), (60, 2, 1100), (300, 2, 20)])
@pytest.mark.parametrize('scale, offset', [(1e-13, 0.), (1e-5, 1e-2)])
def test_exact_same_choice(n, n_ch, n_t, scale, offset, backend):
    """Test that all the versions select the same parameters."""
    want, module = get_backend('numpy'), get_backend(backend)
    rng = np.random.default_rng(n)
    X = rng.normal(size=(n, n_ch, n_t)) * scale + offset
    X_interp = X + rng.normal(size=X.shape) * 0.1 * scale
    keep = np.arange(n) < np.linspace(0, n, 6).astype(int)[:, np.newaxis]
    # clean, then with a few huge artifacts
    for factor in (1., 1e3, 1e6):
        X[:n // 8] = (X[:n // 8] - offset) * factor + offset
        threshes, loss = want.thresh_loss(X)
        got, got_loss = module.thresh_loss(X)
        assert_array_equal(got, threshes)
        assert ([first_minimum(this_loss) for this_loss in got_loss] ==
                [first_minimum(this_loss) for this_loss in loss])
        pair = list()
        for exact_loss in (want.ConsensusLoss(X, keep),
                           module.ConsensusLoss(X, keep)):
            loss = np.array([exact_loss(Z) for Z in (X, X_interp)]).T
            pair.append(first_minimum(exact_loss.settle(loss)))
        assert pair[0] == pair[1]


def _never_whole(backend, monkeypatch):
    """Make the remaining candidates cost nothing, so that none is added."""
    if backend == 'numpy':
        from autoreject._exact import _numpy_pruning
        monkeypatch.setattr(_numpy_pruning, 'CANDIDATE_COST', 0)
    elif backend == 'numba':
        from autoreject._exact import _numba_pruning
        monkeypatch.setattr(_numba_pruning, '_whole_channels',
                            lambda *args: np.zeros(0, int))


@pytest.mark.parametrize('whole', ('all', 'some', 'second'))
@pytest.mark.parametrize('name', ('numpy', 'numba'))
def test_exact_whole_channels(name, whole, monkeypatch):
    """Test the channels whose thresholds are all computed, for speed."""
    _skip_if_missing(name)
    module = get_backend(name)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(240, 3, 12)) * rng.uniform(0.5, 2., (240, 3, 1))
    X[:30] *= 50.
    X[:, 1] += rng.normal(size=(240, 12)) * rng.uniform(0., 9., (240, 1))
    monkeypatch.setattr(module, '_MIN_PRUNED', np.inf)
    threshes, loss = module.thresh_loss(X)
    monkeypatch.setattr(module, '_MIN_PRUNED', 2)
    if name == 'numpy':
        from autoreject._exact import _numpy_pruning
        if whole == 'all':
            monkeypatch.setattr(_numpy_pruning, 'CANDIDATE_COST', np.inf)
        elif whole == 'second':
            pytest.skip('numba only')
    else:
        from autoreject._exact import _numba_pruning
        if whole == 'all':
            monkeypatch.setattr(_numba_pruning, 'TABULATED_COST', np.inf)
        elif whole == 'second':
            monkeypatch.setattr(_numba_pruning, '_whole_channels',
                                lambda *args: np.array([1]))
    got_threshes, got = module.thresh_loss(X)
    assert_array_equal(got, module.thresh_loss(X, n_jobs=2)[1])
    assert_array_equal(got_threshes, threshes)
    done = np.isfinite(got)
    if whole == 'all':
        assert_array_equal(got, loss)
    elif whole == 'second':
        assert_array_equal(got[1], loss[1])
        assert not done[0].all() and not done[2].all()
    assert done.any(axis=1).all()
    assert_allclose(got[done], loss[done], rtol=1e-9)
    assert ([first_minimum(this_loss) for this_loss in got] ==
            [first_minimum(this_loss) for this_loss in loss])


@pytest.mark.parametrize('kind', ('plain', 'offset', 'constant', 'series'))
def test_exact_pruning(kind, backend, monkeypatch):
    """Test that the thresholds that are ruled out are not the best ones."""
    module, holder, name = get_backend(backend), None, '_MIN_PRUNED'
    if backend == 'gpu':
        from autoreject._exact import _gpu as holder
        name = 'MIN_PRUNED'
    rng = np.random.default_rng(0)
    X = rng.normal(size=(240, 3, 12)) * rng.uniform(0.5, 2., (240, 3, 1))
    X[:30] *= 50.
    if kind == 'offset':
        X += 1e6
    elif kind == 'constant':
        X[:, 0, :3] = 0.
    elif kind == 'series':  # few kept epochs, almost all below the median
        X = np.zeros((362, 1, 2))
        X[:, 0, 1] = np.r_[np.linspace(-0.01, 0.01, 36),
                           -np.linspace(1., 1.1, 163),
                           np.linspace(1.2, 1.3, 163)]
    monkeypatch.setattr(holder or module, name, 2)
    _never_whole(backend, monkeypatch)
    got_threshes, got = module.thresh_loss(X)
    # the number of threads changes neither what is ruled out nor a loss
    assert_array_equal(got, module.thresh_loss(X, n_jobs=2)[1])
    reference = get_backend('numpy')
    monkeypatch.setattr(reference, '_MIN_PRUNED', np.inf)
    threshes, loss = reference.thresh_loss(X)
    assert_array_equal(got_threshes, threshes)
    done = np.isfinite(got)
    assert done.any(axis=1).all() and not done.all()
    assert_allclose(got[done], loss[done], rtol=max(1e-9, RTOL[backend]))
    assert ([first_minimum(this_loss) for this_loss in got] ==
            [first_minimum(this_loss) for this_loss in loss])


@pytest.mark.parametrize('n', (90, 240))
def test_exact_tables(n, monkeypatch):
    """Test the constants from the series against the sum over all the counts."""
    _skip_if_missing('numba')
    from autoreject._exact import _numba_tables
    m = _common.odd_test_size(n)
    lf = _common.log_factorials(n)
    args = (n, m // 2, *_common.median_rank_law(n, m, lf))
    totals = np.r_[:4, n // 4, n // 2, n - 2:n + 1]  # all of n is impossible
    monkeypatch.setattr(_numba_tables, '_MIN_SERIES', n + 1)
    expected = _numba_tables.tables(*args, totals, lf)
    monkeypatch.setattr(_numba_tables, '_MIN_SERIES', n)
    got = _numba_tables.tables(*args, totals, lf)
    assert_allclose(got, expected, rtol=1e-10, atol=1e-13 * expected.max())


def test_exact_gpu_overflow(gpu):
    """Test interpolated data much larger than a flat raw channel."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 2, 10)) * 1e-5
    X[:, 0] = 0.
    X[3, 0, 2] = 1e-30
    keep = np.ones((1, 20), dtype=bool)
    X_interp = X + rng.normal(size=X.shape) * 1e-5
    want = get_backend('numpy').ConsensusLoss(X, keep)(X_interp)
    assert_allclose(gpu.ConsensusLoss(X, keep)(X_interp), want, rtol=1e-10)


def test_exact_gpu_settle(gpu, monkeypatch):
    """Test that double precision decides between close losses."""
    from autoreject._exact import _gpu
    if not SINGLE:
        pytest.skip('The GPU has double precision.')
    monkeypatch.setattr(_gpu, 'SETTLE_RTOL', 0.1)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3, 20)) * 1e-5
    X[5] = X[6]  # equal thresholds
    order, _, last = _common.sort_epochs(X)
    want = get_backend('numba').thresh_loss(X)[1]
    noisy = want * rng.uniform(0.96, 1.04, want.shape)
    noisy = np.take_along_axis(noisy, last, axis=1)
    settled = _gpu._settle_threshes(X, 7, order, last, noisy)
    close = noisy <= noisy.min(axis=1, keepdims=True) * 1.1
    assert_allclose(settled[close], want[close], rtol=1e-12)
    assert_array_equal(settled[~close], noisy[~close])
    assert_array_equal(settled.argmin(axis=1), want.argmin(axis=1))

    keep = rng.random((4, 40)) < 0.9
    keep[2] = keep[1]
    keep[3] = False
    Zs = [X, X + rng.normal(size=X.shape) * 1e-7]
    exact_loss = get_backend('numba').ConsensusLoss(X, keep)
    want = np.array([exact_loss(Z) for Z in Zs]).T
    exact_loss = gpu.ConsensusLoss(X, keep)
    noisy = np.array([exact_loss(Z) for Z in Zs]).T
    noisy *= rng.uniform(0.99, 1.01, (4, 1))
    noisy[2] = noisy[1]
    noisy[0, 1] = np.inf  # not allowed
    settled = exact_loss.settle(noisy)
    close = noisy <= noisy.min() * 1.1
    assert close.sum() > 1
    assert_allclose(settled[close], want[close], rtol=1e-12)
    assert np.isinf(settled[0, 1]) and np.isinf(settled[3]).all()


def test_exact_gpu_memory(gpu, monkeypatch, caplog):
    """Test that blocks of channels are used if there is little memory."""
    from autoreject._exact import _gpu
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 5, 40)) * 1e-5
    keep = rng.random((3, 30)) < 0.8

    def compute():
        return (gpu.thresh_loss(X)[1], gpu.ConsensusLoss(X, keep)(X))

    want = compute()
    assert not caplog.records

    # not enough for all the channels
    for memory in np.multiply((50, 40), 1024 * (4 if SINGLE else 8)):
        for cls in (gpu.ThreshSums, gpu.ConsensusLoss):
            monkeypatch.setattr(cls, 'memory', staticmethod(lambda: memory))
        for got, this_want in zip(compute(), want):
            assert_allclose(got, this_want, rtol=RTOL['gpu'])
    assert 'channels at a time' in caplog.text
    for cls in (gpu.ThreshSums, gpu.ConsensusLoss):
        monkeypatch.setattr(cls, 'memory', staticmethod(lambda: 1024))
    with pytest.raises(MemoryError, match='one channel needs'):
        gpu.thresh_loss(X)
    with pytest.raises(MemoryError, match='one channel needs'):
        gpu.ConsensusLoss(X, keep)
    monkeypatch.undo()

    # refused by the device: the blocks are halved
    caplog.clear()
    start, sums = gpu.ThreshSums.start, gpu.ConsensusLoss._sums

    def small_start(self):
        if self.shape[0] > 2:
            raise MemoryError('start')
        start(self)

    def small_sums(self, epochs, channels, X_interp):
        if channels.stop - channels.start > 2:
            raise MemoryError('sums')
        return sums(self, epochs, channels, X_interp)

    monkeypatch.setattr(gpu.ThreshSums, 'start', small_start)
    monkeypatch.setattr(gpu.ConsensusLoss, '_sums', small_sums)
    for got, this_want in zip(compute(), want):
        assert_allclose(got, this_want, rtol=RTOL['gpu'])
    assert 'trying again with 2 channels: start' in caplog.text
    assert 'trying again with 2 channels: sums' in caplog.text

    # other errors, and the ones with a single channel, are raised
    def fail(self):
        raise error

    monkeypatch.setattr(gpu.ThreshSums, 'start', fail)
    monkeypatch.setattr(gpu.ConsensusLoss, '_load', fail)
    for error in (RuntimeError('foo'), MemoryError('foo')):
        with pytest.raises(type(error), match='foo'):
            gpu.thresh_loss(X)
        with pytest.raises(type(error), match='foo'):
            gpu.ConsensusLoss(X, keep)

    # the job can have less memory than the node
    monkeypatch.setenv('SLURM_MEM_PER_NODE', '1')
    assert _gpu.host_memory() == 0
