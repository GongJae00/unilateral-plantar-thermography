"""The promoted measurement layer and external loaders reproduce the frozen layer v2 exactly on a fixed set of feet.

INAOE pairs are compared with the frozen v2 build (derived_layer_v2, which the 15 nets were trained on); every layer
quantity and the consensus outlines are compared with the lab path that produced the reported numbers, while lab/
exists (lab/layer.py at lab/layer_v2_run.py's settings, lab/placement.py, lab/trained_detector.py).
"""
import numpy as np
import pandas as pd
import pytest
import torch
from scipy import ndimage

import layer.cells as L

from data.external import iac_capture, malh12_capture
from data.inaoe import INAOE, MM_PER_CSV_PIXEL, load_foot
from layer.atlas import ATLAS_OUTLINE, INAOE_FEET, inaoe_outlines, mean_sole_outline
from layer.cells import external_feet, foot_pairs, inaoe_feet, net_inputs, reliability, trimmed_outline

INAOE_SUBJECTS = ['DM004_M', 'DM076_M', 'CG038_M']        # DM076_M, CG038_M: the trim removes pixels on both feet
EXTERNAL = {'ADM001_T0': iac_capture, 'CTA003_T0': iac_capture,
            'IR000062': malh12_capture, 'IR100001': malh12_capture}   # IR100001: the two soles touch
FROZEN_V2 = INAOE / 'derived_layer_v2'
LAB_FIT_PIXEL_MM = dict(INAOE=MM_PER_CSV_PIXEL, external=1.2)   # lab/layer.py build_inaoe; lab/lesion_v3.py EXTERNAL_TEMPLATE_MM


def inaoe_images():
    for subject in INAOE_SUBJECTS:
        directory = next(INAOE_FEET.glob(f'*/{subject}'))
        for side in 'LR':
            temp, _ = load_foot(directory, subject, side)
            yield subject, side, temp, temp > 0


@pytest.fixture(scope='module')
def inaoe():
    return {subject: inaoe_feet(next(INAOE_FEET.glob(f'*/{subject}'))) for subject in INAOE_SUBJECTS}


@pytest.fixture(scope='module')
def captures():
    return {name: load(name) for name, load in EXTERNAL.items()}


@pytest.fixture(scope='module')
def external(captures):
    return {name: external_feet(capture) for name, capture in captures.items()}


@pytest.fixture(scope='module')
def lab_layer():
    L = pytest.importorskip('lab.layer')
    L.GATE_DROP_C = 0.5                                   # lab/layer_v2_run.py
    return L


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


def test_layer_equals_the_lab_layer_on_inaoe_and_external_feet(lab_layer, inaoe, captures, external):
    L = lab_layer
    feet = [(subject, side, temp, mask, MM_PER_CSV_PIXEL, LAB_FIT_PIXEL_MM['INAOE'], inaoe[subject][side]) for subject, side, temp, mask in inaoe_images()]
    feet += [(name, side, temp, outline, capture['pixel_mm'], LAB_FIT_PIXEL_MM['external'], external[name][side])
             for name, capture in captures.items() for side, (temp, outline) in capture['feet'].items()]
    for name, side, temp, mask, pixel_mm, lab_fit_pixel_mm, (cell_temp, valid, cell_cm) in feet:
        L.use_atlas(lab_fit_pixel_mm)
        lab_outline = L.refine_outline(temp, mask, pixel_mm)
        lab_temp, lab_valid, lab_cm = L.foot_grid(temp, mask, pixel_mm, refine_edge=True)
        outline = trimmed_outline(temp, mask, pixel_mm)
        assert np.array_equal(outline, lab_outline), (name, side)
        assert np.array_equal(reliability(temp, outline, pixel_mm), L.reliability(temp, lab_outline, pixel_mm)), (name, side)
        assert np.array_equal(cell_temp, lab_temp) and np.array_equal(valid, lab_valid) and np.array_equal(cell_cm, lab_cm), (name, side)


def test_consensus_outlines_equal_placement(captures):
    P = pytest.importorskip('lab.placement')
    sides = {'target': 'L', 'other': 'R'}
    seen = set()
    for dataset, name, side, temp, outline, pixel_mm, agreement in P.external_feet(set(EXTERNAL)):
        capture = captures[name]
        assert np.array_equal(capture['feet'][sides[side]][0], temp), (name, side)
        assert np.array_equal(capture['feet'][sides[side]][1], outline), (name, side)
        assert capture['pixel_mm'] == pixel_mm and capture['agreement'] == agreement, name
        seen.add((name, sides[side]))
    assert seen == {(name, side) for name in EXTERNAL for side in 'LR'}


def test_net_inputs_equal_the_lab_inputs(inaoe, external):
    T = pytest.importorskip('lab.trained_detector')
    pairs = [pair for feet in [*inaoe.values(), *external.values()] for pair in foot_pairs(feet)]
    temp, ref_temp = (torch.tensor(np.stack([p[k] for p in pairs]).astype(np.float32)) for k in ('temp', 'ref_temp'))
    mask, ref_mask = (torch.tensor(np.stack([p[k] for p in pairs])) for k in ('mask', 'ref_mask'))
    row_cm, col_cm = (torch.tensor([p['cell_cm'][j] for p in pairs], dtype=torch.float32) for j in (0, 1))
    planes = net_inputs(temp, mask, ref_temp, ref_mask, row_cm, col_cm)
    assert torch.equal(planes, T.inputs(temp, mask, ref_temp, ref_mask, row_cm, col_cm))
    deviation_mean = (planes[:, 0] * planes[:, 1]).sum((-2, -1)) / planes[:, 1].sum((-2, -1))
    assert deviation_mean.abs().max() < 1e-4                                      # each foot's own mean is removed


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

