"""Constants of the fast threshold selection, see _numba_pruning."""
# License: BSD-3-Clause

import numpy as np

ORDER = 16  # of the series of 1 / K
# The series is used if the mean of K is at least MIN_MEAN, or if its standard
# deviation is at most 5% of its mean. The relative error is then below 1e-12.
MIN_MEAN = 60.
MAX_REL_VAR = 0.0025
# It is stopped after two consecutive terms below this fraction of the sum
CONVERGED = 1e-17
# Relative margin of the bounds, above their rounding errors
MARGIN = 1e-9
# Probability of a train set without any kept epoch that can be neglected
NEGLIGIBLE = 1e-16

BINOMIAL = np.zeros((ORDER + 2, ORDER + 2))
BINOMIAL[:, 0] = 1.
for _row in range(1, ORDER + 2):
    BINOMIAL[_row, 1:] = BINOMIAL[_row - 1, 1:] + BINOMIAL[_row - 1, :-1]
