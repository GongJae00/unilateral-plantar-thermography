"""The second lesion generator against its reported build: the lesions of every tenth foot with diabetes, drawn again from
their random streams, equal the reported ones in every law, shape and cell. Scoring them is not repeated here: the stored
outputs of the model are pinned on the main build (tests/test_alarm.py)."""
import numpy as np
import pandas as pd
import pytest

from data.inaoe import MM_PER_CSV_PIXEL
from layer.cells import inaoe_pairs
from lesions import second_generator as G
from lesions.placement import ZONES

TOLERANCE = 1e-9
LAWS = ['n_sources', 'spread_mm', 'law_aspect', 'depth_mm', 'lp_mm', 'center_row', 'center_col', 'cell_peak', 'zone_cells']
SHAPE = ['half_peak_cm2', 'half_peak_aspect', 'edge_width_mm', 'edge_spread', 'added_peak_c']


def test_lesions_and_reads_equal_the_reported_build(reported, tmp_path):
    pairs, cell_cm = inaoe_pairs()
    feet = np.where(pairs['group'] == 'DM')[0][::10]
    rows = pd.DataFrame([row for i in feet for row in G.inaoe_foot(int(i), pairs['subject'][i], pairs['side'][i],
                                                                   (pairs['ref_temp'][i], pairs['ref_mask'][i]), cell_cm[i], tmp_path)])
    stored = pd.read_csv(reported / 'second_generator/rows.csv', low_memory=False)
    key = ['foot', 'zone', 'k', 'amplitude']
    stored = stored[(stored.read == 'lesion') & stored.foot.isin(feet)].set_index(key).sort_index()
    lesions = rows[rows.read == 'lesion'].set_index(key).sort_index()
    assert lesions.index.equals(stored.index) and set(lesions.index.unique('zone')) == set(ZONES)
    for column in [*LAWS, *SHAPE]:
        assert np.abs(lesions[column] - stored[column]).max() <= TOLERANCE, column
    for foot in feet:      # the stored cache holds more reads than its rows.csv names
        mine, theirs = np.load(tmp_path / f'INAOE_{foot:03d}.npz'), np.load(reported / 'second_generator/cache' / f'INAOE_{foot:03d}.npz')
        for key in ['temp', 'mask', 'zone', 'cm']:
            assert np.array_equal(mine[key][lesions.loc[foot].cache_row], theirs[key][stored.loc[foot].cache_row]), (foot, key)
            assert np.array_equal(mine[key][0], theirs[key][0])
        assert np.array_equal(mine['ref_temp'], theirs['ref_temp']) and np.array_equal(mine['ref_mask'], theirs['ref_mask'])


def test_surface_rise_is_the_insulated_bioheat_kernel():
    laws = dict(offsets_mm=np.zeros((1, 2)), depths_mm=np.array([5.0]), weights=np.array([1.0]), lp_mm=10.0)
    rise = G.surface_rise((41, 41), (20, 20), laws)
    distance = np.hypot(7 * MM_PER_CSV_PIXEL, 5.0)
    assert rise[20, 27] == pytest.approx(np.exp(-distance / 10.0) / distance, abs=TOLERANCE)
    assert rise.argmax() == 20 * 41 + 20


def test_peak_on_the_skin_is_the_target_rise():
    skin = np.zeros((41, 41), bool)
    skin[5:30, 8:34] = True
    laws = G.draw_laws(np.random.default_rng(1))
    field = G.lesion_field(skin, (18, 20), laws, 2.5)
    assert field[skin].max() == pytest.approx(2.5, abs=TOLERANCE) and not field[~skin].any()
