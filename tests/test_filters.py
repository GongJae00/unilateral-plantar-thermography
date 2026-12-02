"""The filters that are not trained (comparison/filters.py) against what N263 and N264 stored for them on INAOE's +2 degC
planted lesions (runs/explore_2026-11-29/kernel_located_N263, centre_surround_located_N264):

  - the Woodbury form of the whitened matched filter equals the same likelihood ratio from the explicit covariance;
  - the standardisations of every lesion-free foot pooled equal null_all_folds.npz;
  - every read of fold 0 (49 of INAOE's 244 feet), fitted on the other folds, is scored within 1e-9 of the stored
    located_scores.csv: the stored columns were written at full precision; the full run is the module's CLI;
  - the comparisons, from the stored per-read scores through comparison.criteria, are the stored comparisons.csv rows
    of the seven filters (method, best, gap, low, high, share of the net's lead, and the reading of 'reaches the net').
"""
import json

import numpy as np
import pandas as pd
import pytest

from alarm import score as S
from comparison import criteria as C
from comparison import filters as F
from comparison import real_lesions as R
from data.inaoe import load
from layer.cells import FROZEN_V2

EXPLORE = S.RUNS / 'explore_2026-11-29'
KERNEL, CENTRE_SURROUND = EXPLORE / 'kernel_located_N263', EXPLORE / 'centre_surround_located_N264'
KERNEL_NAMES = {'Kone_chosen': 'one_w10_f1', 'Ktwo_chosen': 'two_plain_w5_f1'}
pytestmark = [pytest.mark.filterwarnings('ignore::RuntimeWarning'),    # nan statistics over cells no foot covers
              pytest.mark.usefixtures('restored_criteria')]
TOLERANCE = 1e-9
GAP = ['method', 'best', 'gap', 'low', 'high']


def stored_scores():
    """The seven filters' stored per-read columns: the kernel columns of N263 and the centre-surround columns of N264."""
    kernel = pd.read_csv(KERNEL / 'located_scores.csv', usecols=lambda c: c in F.KEY or c.startswith(tuple(F.WHITENED)))
    centre_surround = pd.read_csv(CENTRE_SURROUND / 'located_scores.csv')
    return kernel.merge(centre_surround, on=F.KEY, validate='one_to_one')


@pytest.fixture(scope='module')
def official():
    return C.tables(C.STOCK_TABLES, C.STOCK)


@pytest.fixture(scope='module')
def reads(official):
    return F.foot_reads(official)


@pytest.fixture(scope='module')
def readings(reads):
    return F.lesion_free_readings(reads, 4)


def test_filters_are_the_rival_set_of_addendum_11e():
    assert sorted(F.FILTERS) == sorted(name for names in R.RIVALS.values() for name in names)
    assert F.NET_OF == R.RIVAL_NET
    chosen = json.loads((KERNEL / 'chosen.json').read_text())
    assert set(F.WHITENED) == {chosen['one_foot'], chosen['two_foot']}


def test_every_inaoe_foot_has_one_other_foot_and_cell_size(reads):
    """What load_cache and whitened_maps rely on: cache row 0's other foot and the first read's cell size serve every read."""
    for foot in reads:
        cache = np.load(C.STOCK_TABLES / 'cache' / f'INAOE_{foot:03d}.npz')
        assert (cache['ref'] == 0).all() and len(np.unique(cache['cm'], axis=0)) == 1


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


def test_pooled_null_is_the_stored_null_of_all_folds(reads, readings):
    stored = np.load(CENTRE_SURROUND / 'null_all_folds.npz')
    pooled = {f'{name}_{key}': values for name, null in F.fit_pooled_null(readings).items() for key, values in null.items()}
    assert sorted(pooled) == sorted(stored.files)
    assert sorted(reads) == json.loads((CENTRE_SURROUND / 'null_all_folds.json').read_text())['foot_numbers']
    for key in stored.files:
        np.testing.assert_allclose(pooled[key], stored[key], rtol=0, atol=TOLERANCE, equal_nan=True, err_msg=key)


def test_fold_zero_reads_are_the_stored_scores(reads, readings):
    pairs, scale = load(FROZEN_V2)
    fits = F.fit_fold(0, pairs, scale, readings)
    scores = pd.concat([F.foot_scores(foot, rows, fits) for foot, (rows, _) in reads.items() if S.FOLDS[foot] == 0], ignore_index=True)
    stored = stored_scores().merge(scores[F.KEY], on=F.KEY)
    mine = scores.merge(stored[F.KEY], on=F.KEY)
    assert len(scores) == len(stored) == len(mine) > 900
    columns = [c for c in scores.columns if c not in F.KEY]
    assert len(columns) == 6 * len(F.FILTERS) and set(columns) <= set(stored.columns)
    for column in columns:
        np.testing.assert_allclose(mine[column].to_numpy(float), stored[column].to_numpy(float), rtol=0, atol=TOLERANCE, equal_nan=True, err_msg=column)


def test_comparisons_are_the_stored_rows(official):
    free, lesions = F.units_and_lesions(official, stored_scores(), F.NET_OF)
    mine = F.comparisons(free, lesions, 4).set_index(['family', 'detector', 'against'])
    kernel = pd.read_csv(KERNEL / 'comparisons.csv', float_precision='round_trip').replace({'detector': KERNEL_NAMES})
    stored = pd.concat([kernel[kernel.detector.isin([*KERNEL_NAMES.values(), 'final', 'one_net'])],
                        pd.read_csv(CENTRE_SURROUND / 'comparisons.csv', float_precision='round_trip')])
    stored = stored.drop_duplicates(['family', 'detector', 'against']).set_index(['family', 'detector', 'against'])
    assert sorted(mine.index) == sorted(stored.index) and len(mine) == 2 + 2 * len(F.FILTERS)
    for index, row in stored.iterrows():
        for column in [*GAP, 'share_of_net_lead', 'share_low', 'share_high']:
            if column in row and pd.notna(row[column]):
                assert abs(mine.loc[index, column] - row[column]) <= TOLERANCE, (index, column)
        assert mine.loc[index, 'rule'] == row['rule']
        if pd.notna(row.get('reaches_net')):
            assert (mine.loc[index, 'decidable'], mine.loc[index, 'reaches_net']) == (row['decidable'], row['reaches_net']), index
