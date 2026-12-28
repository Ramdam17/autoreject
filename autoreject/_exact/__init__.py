"""Exact cross-validated loss: the expectation over every train/test split.

autoreject scores a candidate (a peak-to-peak threshold, or a pair of
``consensus`` and ``n_interpolate``) by comparing the median of the test epochs
with the mean of the kept train epochs, averaged over a few splits. This package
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
leaves five constants for each ``(r, p, u)``, which depend on counts only and
are shared by all channels and time points.

Splits that leave no kept train epoch are excluded, i.e., the expectation is
conditional on a non-empty train set.

See Celisse & Robin (2008), https://doi.org/10.1016/j.csda.2007.10.002, for
exact leave-p-out cross-validation in another setting.

The computation has four versions, with the same two entry points: the function
``thresh_loss`` for the thresholds, and the class ``ConsensusLoss`` for the
other parameters. They select the same parameters:

- ``_numpy`` needs nothing else than NumPy.
- ``_numba`` is compiled and uses several threads.
- ``_metal`` runs on the GPU of a Mac, in single precision. What is too close
  to the minimum for that precision is computed again in double precision.
- ``_cuda`` runs on an NVIDIA GPU, in double precision.

With many epochs, all of them rule out most thresholds before computing their
loss, see ``_numba_pruning``. The constants of the loss of the other parameters
then come from a series, see ``_numba_tables``, except in ``_numpy``.
"""
# License: BSD-3-Clause

import importlib
import sys

from ._common import first_minimum

BACKENDS = ('auto', 'numpy', 'numba', 'gpu')


def get_backend(name):
    """Import the module that computes the exact loss.

    Parameters
    ----------
    name : 'auto' | 'numpy' | 'numba' | 'gpu'
        With 'auto', numba is used if it is installed, and NumPy otherwise. With
        'gpu', Metal is used on macOS and CUDA elsewhere.
    """
    if name not in BACKENDS:
        raise ValueError('backend must be one of %s, got %r'
                         % (', '.join(map(repr, BACKENDS)), name))
    if name == 'auto':
        try:
            return get_backend('numba')
        except ImportError:
            name = 'numpy'
    packages = 'numba'
    if name == 'gpu':
        name, packages = 'cuda', 'cupy, numba and psutil'
        if sys.platform == 'darwin':
            name = 'metal'
            packages = 'pyobjc-framework-Metal, numba and psutil'
    try:
        module = importlib.import_module('._' + name, __name__)
    except ImportError as exc:
        raise ImportError("The exact cross-validation needs %s with this "
                          "backend." % packages) from exc
    module.check_device()
    return module


def exact_threshes(X, backend='auto', n_jobs=1):
    """Get the channel-level thresholds with the lowest exact loss.

    Parameters
    ----------
    X : array, shape (n_epochs, n_channels, n_times)
        The data, including the interpolated copies of the epochs, if any.
    backend : str
        See get_backend.
    n_jobs : int
        The number of threads.

    Returns
    -------
    threshes : list of float
        The threshold of each channel.
    """
    threshes, loss = get_backend(backend).thresh_loss(X, n_jobs=n_jobs)
    return [thresh[first_minimum(this_loss)]
            for thresh, this_loss in zip(threshes, loss)]
