"""The detectors that are not trained (detectors/filters.py): the Woodbury form of the whitened matched filter equals the
same likelihood ratio from the explicit covariance, and every read of the first fold, fitted on the other folds, equals
the reported scores."""
import numpy as np
import pandas as pd
import pytest

from comparison.criteria import KEY
from detectors import filters as F
from layer.cells import inaoe_pairs, person_folds
from lesions.build import main_reads, stored_reads

pytestmark = pytest.mark.filterwarnings('ignore::RuntimeWarning')    # statistics over cells no foot covers


def test_woodbury_map_equals_explicit_covariance():
    """The statistic at every cell from the Woodbury identity equals s^T C^-1 r / sqrt(s^T C^-1 s) with C built densely."""
    rng = np.random.default_rng(0)
    rows, cols, k = 9, 7, 3
    loadings = np.linalg.qr(rng.normal(size=(rows * cols, k)))[0]
    fit = dict(covered=np.ones((rows, cols), bool), mean=np.zeros((rows, cols)), loadings=loadings, variance=np.array([4.0, 2.0, 1.0]),
               residual=rng.uniform(0.2, 1, (rows, cols)))
    valid = rng.random((rows, cols)) < 0.8
    signal = np.where(valid, rng.normal(size=(rows, cols)), 0.0)
    g_rows, g_cols = F.kernel_1d(1.2), F.kernel_1d(0.9)

    covariance = loadings @ np.diag(fit['variance']) @ loadings.T + np.diag(fit['residual'].reshape(-1))
    cells = np.flatnonzero(valid.reshape(-1))
    inverse = np.linalg.inv(covariance[np.ix_(cells, cells)])
    radius_rows, radius_cols = len(g_rows) // 2, len(g_cols) // 2
    dense = np.full((rows, cols), -np.inf)
    for i in range(rows):
        for j in range(cols):
            template = np.zeros((rows, cols))
            for a in range(max(0, i - radius_rows), min(rows, i + radius_rows + 1)):
                for b in range(max(0, j - radius_cols), min(cols, j + radius_cols + 1)):
                    template[a, b] = g_rows[a - i + radius_rows] * g_cols[b - j + radius_cols]
            s = template.reshape(-1)[cells]
            dense[i, j] = s @ inverse @ signal.reshape(-1)[cells] / np.sqrt(s @ inverse @ s)
    np.testing.assert_allclose(F.whitened_statistic(signal, valid, fit, g_rows, g_cols), dense, rtol=0, atol=1e-9)


def test_first_fold_scores_equal_the_reported_scores(reported):
    directory, folds = reported / 'lesions', person_folds()
    reads = main_reads(stored_reads(directory))
    fits = F.fit_fold(0, *inaoe_pairs(), F.lesion_free_readings(directory, reads, 4))
    scores = pd.concat([F.foot_scores(directory, foot, rows, fits) for foot, rows in reads.items() if folds[foot] == 0]).set_index(KEY)
    stored = pd.read_csv(reported / 'scores/filters_scores.csv').set_index(KEY).loc[scores.index]
    assert len(scores) > 900 and set(scores) == set(stored)
    for column in scores:
        np.testing.assert_allclose(scores[column].to_numpy(float), stored[column].to_numpy(float), rtol=0, atol=1e-9, equal_nan=True, err_msg=column)
