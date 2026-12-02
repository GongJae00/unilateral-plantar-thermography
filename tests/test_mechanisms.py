"""The mechanism build and its readout against the run that first drew them (runs/explore_2026-12-01/mechanism_lesions_N341,
from lab/mechanism_lesions_N341.py, whose law is configs/lesion_mechanisms.json without its readout-only blocks) and the
readout first made on it (runs/explore_2026-12-02/adoption_reread_N356/mechanism_readouts_N341b, on the one net's tables
of that build).

Generation: every 20th diabetic INAOE foot (13 of 244) is drawn again from its random streams; each lesion's mechanism,
kind and draws, its centre, cell peak and zone size, and every read of it equal the stored run's at 1e-9.

Readout: comparison.mechanisms on the stored build gives the stored located catch of every detector per mechanism at
+2 degC and the three comparisons with their person-resampled intervals."""
import json

import numpy as np
import pandas as pd
import pytest

import lesions.build as B
from alarm import score as S
from comparison import mechanisms as R
from data.inaoe import load
from layer.cells import FROZEN_V2
from lesions import mechanisms as M

BUILD = S.RUNS / 'explore_2026-12-01/mechanism_lesions_N341'
READOUTS = S.RUNS / 'explore_2026-12-02/adoption_reread_N356/mechanism_readouts_N341b/readouts.json'
TOLERANCE = 1e-9
DRAWS = [f for f in M.SPEC_FIELDS if f not in ('mechanism', 'kind', 'depth_class')]
PLACED = ['dw_per_degc', 'valid_share', 'fine_edge_share', 'centre_row', 'centre_col', 'cell_peak', 'zone_cells']
COMPARISONS = {'two_foot_model_minus_strongest_rule': 'two-foot model minus best two-foot rule',
               'one_foot_model_minus_best_rule': 'one-foot model minus best one-foot rule',
               'two_foot_model_minus_one_foot_model': 'two-foot model minus one-foot model'}


@pytest.fixture(scope='module')
def regenerated(tmp_path_factory):
    """The build's configuration with the mechanism overlay for this module, restored after it."""
    config, spec_fields = dict(B.CONFIG), list(B.SPEC_FIELDS)
    B.with_kinds(M.OVERLAY)
    try:
        out = tmp_path_factory.mktemp('mechanisms')
        pairs, scale = load(FROZEN_V2)
        feet = np.where(pairs['group'] == 'DM')[0][::20]
        rows = [row for i in feet for row in M.job((int(i), pairs['subject'][i], pairs['side'][i],
                                                    (pairs['ref_temp'][i], pairs['ref_mask'][i]), scale[i], out))]
        yield pd.DataFrame(rows), out, feet
    finally:
        B.CONFIG.clear()
        B.CONFIG.update(config)
        B.SPEC_FIELDS[:] = spec_fields


def test_lesions_and_reads_equal_the_stored_run(regenerated):
    rows, out, feet = regenerated
    stored = pd.read_csv(BUILD / 'rows.csv', low_memory=False)
    stored = stored[(stored.dataset == 'INAOE') & (stored.read == 'lesion') & stored.foot.isin(feet)]
    lesions = rows[rows.read == 'lesion']
    both = lesions.merge(stored, on=['foot', 'zone', 'k', 'amplitude'], suffixes=('', '_stored'))
    assert len(both) == len(lesions) == len(stored)
    assert set(lesions.mechanism) == set(M.MECHANISMS)
    for column in ['mechanism', 'kind', 'depth_class']:
        assert (both[column] == both[f'{column}_stored']).all(), column
    for column in [*DRAWS, *PLACED]:
        assert np.allclose(both[column], both[f'{column}_stored'], rtol=0, atol=TOLERANCE, equal_nan=True), column

    for foot, part in both.groupby('foot'):
        mine, theirs = np.load(out / f'INAOE_{foot:03d}.npz'), np.load(BUILD / 'cache' / f'INAOE_{foot:03d}.npz')
        mine_rows, their_rows = [0, *part.cache_row.astype(int)], [0, *part.cache_row_stored.astype(int)]
        assert np.abs(mine['temp'][mine_rows].astype(float) - theirs['temp'][their_rows]).max() <= TOLERANCE
        for name in ['mask', 'zone']:
            assert (mine[name][mine_rows] == theirs[name][their_rows]).all()
        assert np.abs(mine['cm'][mine_rows] - theirs['cm'][their_rows]).max() <= TOLERANCE
        assert np.abs(mine['ref_temp'].astype(float) - theirs['ref_temp']).max() <= TOLERANCE


def test_readout_equals_the_stored_readout():
    readout = json.loads(json.dumps(R.mechanism_readouts(BUILD)))
    stored = json.loads(READOUTS.read_text())['per mechanism, +2 degC']
    for mechanism, catch in stored['catch'].items():
        assert readout['catch'][mechanism] == pytest.approx(catch, abs=TOLERANCE), mechanism
    for mine, theirs in COMPARISONS.items():
        for mechanism, comparison in stored['comparisons'][theirs].items():
            assert readout[mine][mechanism] == pytest.approx(comparison, abs=TOLERANCE, nan_ok=True), (mine, mechanism)
