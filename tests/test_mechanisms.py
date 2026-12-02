"""The lesions drawn by mechanism against their reported build: the lesions of every sixtieth foot with diabetes, drawn
again from their random streams, equal the reported ones in every draw and cell."""
import numpy as np
import pandas as pd
import pytest

import lesions.build as B
from layer.cells import inaoe_pairs
from lesions import mechanisms as M

NAMES = ['mechanism', 'kind', 'depth_class']
PLACED = ['dw_per_degc', 'valid_share', 'fine_edge_share', 'center_row', 'center_col', 'cell_peak', 'zone_cells']


@pytest.fixture
def mechanism_config():
    """The build's configuration with the mechanisms' overlay, restored after the test."""
    config, spec_fields = dict(B.CONFIG), list(B.SPEC_FIELDS)
    B.with_kinds(M.OVERLAY)
    yield
    B.CONFIG.clear()
    B.CONFIG.update(config)
    B.SPEC_FIELDS[:] = spec_fields


def test_lesions_and_reads_equal_the_reported_build(reported, mechanism_config, tmp_path):
    pairs, cell_cm = inaoe_pairs()
    feet = np.where(pairs['group'] == 'DM')[0][::60]
    rows = pd.DataFrame([row for i in feet for row in M.job((int(i), pairs['subject'][i], pairs['side'][i],
                                                             (pairs['ref_temp'][i], pairs['ref_mask'][i]), cell_cm[i], tmp_path))])
    stored = pd.read_csv(reported / 'mechanisms/rows.csv', low_memory=False)
    key = ['foot', 'zone', 'k', 'amplitude']
    stored = stored[(stored.dataset == 'INAOE') & (stored.read == 'lesion') & stored.foot.isin(feet)].set_index(key).sort_index()
    lesions = rows[rows.read == 'lesion'].set_index(key).sort_index()
    assert lesions.index.equals(stored.index) and set(lesions.mechanism) == set(M.MECHANISMS)
    assert lesions[NAMES].equals(stored[NAMES])
    for column in [*(field for field in M.SPEC_FIELDS if field not in NAMES), *PLACED]:
        assert np.allclose(lesions[column].astype(float), stored[column], rtol=0, atol=1e-9, equal_nan=True), column
    for foot in feet:
        mine, theirs = np.load(tmp_path / f'INAOE_{foot:03d}.npz'), np.load(reported / 'mechanisms/cache' / f'INAOE_{foot:03d}.npz')
        assert all(np.array_equal(mine[key], theirs[key]) for key in theirs.files)
