"""The other cameras' captures: each kept capture's outline, read by the layer, gives the cells of the reported build's
lesion-free read, the captures left out are the build's, and consecutive captures fall into its sessions."""
import numpy as np
import pandas as pd
import pytest

from data.external import captures
from data.inaoe import ANGIOSOMES, INAOE_FEET, angiosome_means, load_foot
from data.sessions import capture_maps, sessions
from layer.cells import EXTERNAL_FIT_PIXEL_MM, foot_cells


def test_outlines_give_the_reported_cells_and_captures_left_out(reported):
    left_out = pd.read_csv(reported / 'lesions/excluded.csv')
    rows = pd.read_csv(reported / 'lesions/rows.csv', low_memory=False).query("read == 'free' and outline == 'consensus' and target == 'target'")
    foot_number = rows.set_index('name').foot
    names = []
    for capture in captures():
        if not capture['kept']:
            names.append(capture['name'])
            continue
        temp, valid, _ = foot_cells(*capture['feet']['L'], capture['pixel_mm'], EXTERNAL_FIT_PIXEL_MM)
        stored = np.load(reported / 'lesions/cache' / f"{capture['dataset']}_{foot_number[capture['name']]:03d}.npz")
        assert np.array_equal(temp.astype(np.float32), stored['temp'][0]) and np.array_equal(valid, stored['mask'][0]), capture['name']
    assert sorted(names) == sorted(left_out.name)


def test_sessions_are_the_reported_ones(reported):
    stored = pd.read_csv(reported / 'lesions/cinvestav_sessions.csv', index_col='name').session
    assert sessions(capture_maps(reported / 'lesions')) == stored.to_dict()
    assert (len(stored), stored.nunique()) == (79, 29)


def test_a_session_ends_where_consecutive_captures_differ():
    rng = np.random.default_rng(0)
    first, second = rng.normal(size=(2, 30, 40))
    noise = lambda: rng.normal(scale=0.05, size=(30, 40))
    maps = {'a': [first], 'b': [first + noise()], 'c': [second], 'd': [second + noise()]}
    assert sessions(maps) == {'a': 0, 'b': 0, 'c': 1, 'd': 1}


@pytest.mark.parametrize('side', 'RL')
def test_angiosome_means_are_the_thermogram_means(side, reported):
    """The database's sheet gives the means of the released temperatures over its released angiosome masks."""
    sheet = angiosome_means(INAOE_FEET / 'Plantar Thermogram Database.xlsx').loc['DM004', side]
    temp, angiosomes = load_foot(next(INAOE_FEET.glob('*/DM004_M')), 'DM004_M', side)
    assert temp[temp > 0].mean() == pytest.approx(sheet.foot, abs=1e-6)
    for name, region in zip(ANGIOSOMES, angiosomes):
        assert temp[region & (temp > 0)].mean() == pytest.approx(sheet[name], abs=1e-6)
