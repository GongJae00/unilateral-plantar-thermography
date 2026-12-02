"""The measurement layer on a fixed set of feet: INAOE pairs equal the reported cells, which the model was trained on, and
the reading region leaves out the rim and the toe gaps. The other cameras' cells are pinned in tests/test_data.py.
"""
import hashlib

import numpy as np
import pytest
from scipy import ndimage

import layer.cells as L
from data.inaoe import INAOE_FEET
from layer.atlas import ATLAS_OUTLINE, inaoe_outlines, mean_sole_outline


def test_atlas_outline_is_the_mean_inaoe_sole(reported):
    assert np.array_equal(mean_sole_outline(inaoe_outlines()), np.load(ATLAS_OUTLINE))


@pytest.mark.parametrize('subject', ['DM004_M', 'DM076_M', 'CG038_M'])        # DM076_M, CG038_M: the trim removes pixels on both feet
def test_pairs_equal_the_reported_cells(subject, reported):
    stored, cell_cm = L.inaoe_pairs()
    for pair in L.person_pairs(next(INAOE_FEET.glob(f'*/{subject}'))):
        row = np.where((stored['subject'] == subject) & (stored['side'] == pair['side']))[0][0]
        for key in ('temp', 'mask', 'angio', 'ref_temp', 'ref_mask'):
            assert np.array_equal(np.asarray(pair[key], stored[key].dtype), stored[key][row]), (pair['side'], key)
        np.testing.assert_allclose(pair['cell_cm'], cell_cm[row], rtol=1e-12)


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


def test_person_folds_are_the_folds_the_model_was_trained_with(reported):
    """A foot is scored by the nets of its person's fold, which never saw that person."""
    folds = L.person_folds()
    assert folds.shape == (334,) and hashlib.sha256(folds.tobytes()).hexdigest() == 'a542e41906327953980d5b6b0f3785236852f84e382dccb0fb52fa3b3dde8d2b'
