:orphan:

.. _explanation:

Explanation
===========

This section of the documentation exists to illuminate how ``autoreject`` works.
The primary source for understanding should be the original publication [1]_,
however the sections in this guide can make the content of that primary source
more graspable.


Intuition on how the - *autoreject global* - algorithm works
------------------------------------------------------------

- Given some MEEG data :math:`X` with the dimensions
  :math:`trials(=epochs) \times sensors \times timepoints`

- We want to find a threshold :math:`\tau` in :math:`\mu V` that will reject
  noisy epochs and retain clean epochs

- Do the following for a set of possible candidate thresholds: :math:`\Phi`

- For each :math:`\tau_i \in \Phi` :

  - Split your data :math:`X` into :math:`K` folds (:math:`K` equal parts)
    along the trial dimension

    - Each of the :math:`K` parts will be a "test" set once, while the
      remaining :math:`K-1` parts will be combined to be the corresponding
      "train" set (see `k-fold crossvalidation <https://en.wikipedia.org/wiki/Cross-validation_(statistics)#k-fold_cross-validation>`_)

  - Then for each fold :math:`K` (consisting of train and test trials) do:

    - apply threshold :math:`\tau_i` to reject trials in the train set

    - calculate the mean of the signal (for each sensor and timepoint) over
      the GOOD (=not rejected) trials in the train set

    - calculate the *median* of the signal (for each sensor and timepoint)
      over ALL trials in the test set

    - compare both of these signals and calculate the error :math:`e_k`
      (i.e., take the `Frobenius norm <https://en.wikipedia.org/wiki/Matrix_norm#Frobenius_norm>`_
      of their difference)

    - save that error :math:`e_k`

  - Now we have :math:`K` errors :math:`e_k  \in E`

  - Form the mean error :math:`\bar E` (over all :math:`K` errors) associated
    with our current threshold :math:`\tau_i` in :math:`\mu V`

  - Save the mapping of :math:`\tau_i` to its associated error :math:`\bar E`

- ... now each threshold candidate in the set :math:`\Phi` is mapped to a
  specific error value :math:`\bar E`

- the candidate threshold :math:`\tau_i` with the lowest error is the best
  rejection threshold for a global rejection

.. _exact_cv:

Exact cross-validation
----------------------

By default, :class:`autoreject.AutoReject` compares the candidate parameters on a
few train/test splits. The splits used for the thresholds are drawn at random, and
the ones used for ``n_interpolate`` and ``consensus`` follow the order of the
epochs. The result therefore depends on ``random_state`` and on that order.

With ``thresh_method='exact'`` and ``cv='exact'``, each candidate is instead
scored by its average over *all* the possible splits::

    >>> ar = AutoReject(thresh_method='exact', cv='exact')  # doctest: +SKIP

There are far too many splits to go through, but their average has a closed form.
For one channel and one time point, sort the epochs by value. The median of the
test set is one of them, with a known probability, and once it is chosen the
other test epochs are drawn independently below and above it. The mean and the
variance of the average of the kept train epochs then follow from the ones of the
kept epochs below and above the median. Nothing is drawn, so ``random_state`` is
not used, and the order of the epochs only changes rounding errors.

What differs from the default:

- The score of a split is the mean squared error, not its square root, for which
  no such closed form is known. The two can select different parameters.
- The size of the test set is odd: a fifth of the epochs, rounded up, minus one if
  that is even. It is a single epoch for up to 10 epochs.
  When computing the thresholds, the original epochs and their interpolated copies
  are not stratified.
- All the peak-to-peak values are candidate thresholds. There is no Bayesian
  optimization.
- Splits without any kept train epoch are left out.

What to be aware of:

- It removes the variability due to the splits, not the one due to the data: with
  an epoch more or less, the selected parameters can still change.
- Long recordings take longer than with the default. Use ``n_jobs`` to set the
  number of threads, or a GPU.
- With 10 to 30 epochs of which 30% or more are bad, it left slightly more bad
  segments undetected in simulations than an average over 10,000 random splits.
- Like the default, it kept about 70% of the epochs whose artifacts are shared by
  all the channels in simulations. The correlations between channels were then
  slightly less accurate than with an average over 10,000 random splits.
- It was evaluated on EEG data only, not on MEG or on several channel types.

The ``backend`` parameter sets what computes the scores. They all use the same
formula, and are meant to select the same parameters:

- ``'numpy'`` needs no other package.
- ``'numba'`` is compiled and uses ``n_jobs`` threads.
- ``'gpu'`` uses Metal on a Mac, and CUDA elsewhere. Metal only has single
  precision: the scores that are too close to the best one for it are computed
  again in double precision. If the memory is short, the channels are processed
  in several blocks.
- ``'auto'``, the default, uses ``numba`` if it is installed, and NumPy otherwise.

With many epochs, most of the candidate thresholds are first ruled out with bounds
of their scores, and the exact scores are computed for the remaining ones only.

The packages are installed with ``pip install autoreject[exact]`` for ``numba``, and
with ``pip install autoreject[gpu]`` for a GPU. For an NVIDIA GPU, also install the
``cupy`` package that matches the version of CUDA, for example ``cupy-cuda12x``.

The code compiled by ``numba`` is cached next to the package or in the home
directory. If neither is writable, it is compiled again in each process, unless
``NUMBA_CACHE_DIR`` is set to a writable directory.

References
----------
.. [1] Mainak Jas, Denis Engemann, Yousra Bekhti, Federico Raimondo, and
   Alexandre Gramfort. 2017. Autoreject: Automated artifact rejection for MEG
   and EEG data. NeuroImage, 159, 417-429.
