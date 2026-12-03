"""The other cameras' captures: each kept capture's outline, read by the layer, gives the cells of the reported build's
lesion-free read, the captures left out are the build's, and consecutive captures fall into its sessions."""
import numpy as np
import pandas as pd
import pytest

from comparison.sessions import capture_maps, sessions
from data.external import captures
from data.inaoe import ANGIOSOMES, angiosome_means, load_foot
from layer.cells import EXTERNAL_FIT_PIXEL_MM, foot_cells
from lesions.build import stored_cells, stored_reads


def test_outlines_give_the_reported_cells_and_captures_left_out(reported, other_cameras):
    target_reads = stored_reads(reported / 'lesions').query("read == 'free' and outline == 'consensus' and target == 'target'").set_index('name')
    left_out = []
    for capture in captures():
        if not capture['kept']:
            left_out.append(capture['name'])
            continue
        temp, valid, _ = foot_cells(capture['images']['target'], capture['outlines']['consensus']['target'], capture['pixel_mm'], EXTERNAL_FIT_PIXEL_MM)
        read = target_reads.loc[capture['name']]
        stored = stored_cells(reported / 'lesions', read.foot, read.dataset)
        assert np.array_equal(temp.astype(np.float32), stored['temp'][read.cache_row]), capture['name']
        assert np.array_equal(valid, stored['mask'][read.cache_row]), capture['name']
    assert sorted(left_out) == sorted(pd.read_csv(reported / 'lesions/excluded.csv').name)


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
def test_angiosome_means_are_the_thermogram_means(side, inaoe_thermograms):
    """The database's sheet gives the means of the released temperatures over its released angiosome masks."""
    sheet = angiosome_means().loc['DM004', side]
    temp, angiosomes = load_foot('DM004_M', side)
    assert temp[temp > 0].mean() == pytest.approx(sheet.foot, abs=1e-6)
    for name, region in zip(ANGIOSOMES, angiosomes):
        assert temp[region & (temp > 0)].mean() == pytest.approx(sheet[name], abs=1e-6)
