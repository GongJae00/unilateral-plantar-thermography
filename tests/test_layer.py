"""The measurement layer on a fixed set of feet: INAOE pairs equal the frozen v2 build (derived_layer_v2, which the nets
were trained on), and the reading region leaves out the rim and the toe gaps. The external captures' cells are pinned
with the lesion build (tests/test_lesions.py).
"""
import hashlib

import numpy as np
import pandas as pd
import pytest
from scipy import ndimage

import layer.cells as L

from data.inaoe import INAOE_FEET
from layer.atlas import ATLAS_OUTLINE, inaoe_outlines, mean_sole_outline
from layer.cells import FROZEN_V2, foot_pairs, frozen_folds, inaoe_feet

INAOE_SUBJECTS = ['DM004_M', 'DM076_M', 'CG038_M']        # DM076_M, CG038_M: the trim removes pixels on both feet


@pytest.fixture(scope='module')
def inaoe():
    return {subject: inaoe_feet(next(INAOE_FEET.glob(f'*/{subject}'))) for subject in INAOE_SUBJECTS}


def test_atlas_outline_is_the_mean_inaoe_sole():
    assert np.array_equal(mean_sole_outline(inaoe_outlines()), np.load(ATLAS_OUTLINE))


def test_inaoe_pairs_equal_the_frozen_v2_build(inaoe):
    stored = np.load(FROZEN_V2 / 'grid_pairs.npz')
    scale = pd.read_csv(FROZEN_V2 / 'foot_scale.csv', float_precision='round_trip').set_index(['subject', 'side'])
    for subject, feet in inaoe.items():
        for pair in foot_pairs(feet):
            row = np.where((stored['subject'] == subject) & (stored['side'] == pair['side']))[0][0]
            for key in ('temp', 'mask', 'ref_temp', 'ref_mask'):
                assert np.array_equal(np.asarray(pair[key], stored[key].dtype), stored[key][row]), (subject, pair['side'], key)
            assert np.array_equal(pair['cell_cm'], scale.loc[(subject, pair['side']), ['grid_row_cm', 'grid_col_cm']].to_numpy(float))


def test_reading_region_leaves_out_the_rim_and_toe_gaps():
    """A sole with one gap between two toes: without it the region stays RIM_CELLS inside the toes' edge and
    BODY_RIM_CELLS inside the sole's; with it, every cell within GAP_CELLS steps of the gap is left out as well, and
    cells farther than the gap's own rim are read as before."""
    valid = np.zeros((128, 48), bool)
    valid[4:124, 4:44] = True
    whole = L.reading_region(valid)
    assert whole[:L.TOE_ROWS].sum() == (L.TOE_ROWS - 4 - L.RIM_CELLS) * (40 - 2 * L.RIM_CELLS)
    assert whole[L.TOE_ROWS:].sum() == (124 - L.BODY_RIM_CELLS - L.TOE_ROWS) * (40 - 2 * L.BODY_RIM_CELLS)

    valid[4:20, 22:25] = False                                   # a toe gap, 3 cells wide and 16 long
    region = L.reading_region(valid)
    gap = np.zeros_like(valid)
    gap[4:20, 22:25] = True
    steps = ndimage.distance_transform_cdt(~gap, metric='taxicab')     # cells' city-block distance to the gap
    assert not region[steps <= L.GAP_CELLS].any()
    assert np.array_equal(region[steps > L.GAP_CELLS + L.RIM_CELLS], whole[steps > L.GAP_CELLS + L.RIM_CELLS])


def test_reading_region_finds_a_toe_gap_open_at_the_grid_edge():
    """Real feet reach the grid's border, where a gap is closed only against background beyond the grid: the cells
    within GAP_CELLS steps of a gap that runs off the top row are left out along its whole length."""
    valid = np.zeros((128, 48), bool)
    valid[0:124, 4:44] = True
    valid[0:16, 22:25] = False
    gap = np.zeros_like(valid)
    gap[0:16, 22:25] = True
    steps = ndimage.distance_transform_cdt(~gap, metric='taxicab')
    assert not L.reading_region(valid)[steps <= L.GAP_CELLS].any()


def test_frozen_folds_are_the_folds_the_stored_nets_were_trained_with():
    """A foot is scored by the nets of its subject's fold, which never saw that subject: the fold of every frozen pair,
    pinned as it stood when the stored nets were trained."""
    folds = frozen_folds()
    assert folds.shape == (334,) and hashlib.sha256(folds.tobytes()).hexdigest() == 'a542e41906327953980d5b6b0f3785236852f84e382dccb0fb52fa3b3dde8d2b'
