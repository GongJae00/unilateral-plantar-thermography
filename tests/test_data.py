"""The other cameras' captures: each one's outline, read by the layer, gives the cells of the reported build's lesion-free read, and
consecutive captures fall into its sessions."""
import numpy as np
import pandas as pd
import pytest

from comparison.generalization.sessions import capture_maps, sessions
from data.layer.cells import EXTERNAL_FIT_PIXEL_MM, foot_cells
from data.sets.external import captures, outlined_feet
from data.sets.inaoe import WORKBOOK, load_foot
from lesions.planting.build import stored_cells, stored_reads


def test_outlines_give_the_reported_cells(reported, other_cameras):
    target_reads = stored_reads(reported / 'test').query("read == 'free' and target == 'target'").set_index('name')
    for capture in captures(['IAC', 'CINVESTAV']):
        temp, valid, _ = foot_cells(*outlined_feet(capture)['target'], capture['pixel_mm'], EXTERNAL_FIT_PIXEL_MM)
        read = target_reads.loc[capture['name']]
        stored = stored_cells(reported / 'test', read.foot, read.dataset)
        assert np.array_equal(temp.astype(np.float32), stored['temp'][read.cache_row]), capture['name']
        assert np.array_equal(valid, stored['mask'][read.cache_row]), capture['name']


def test_sessions_are_the_reported_ones(reported):
    stored = pd.read_csv(reported / 'test/cinvestav_sessions.csv', index_col='name').session
    assert sessions(capture_maps(reported / 'test')) == stored.to_dict()
    assert (len(stored), stored.nunique()) == (103, 36)


def test_a_session_ends_where_consecutive_captures_differ():
    rng = np.random.default_rng(0)
    first, second = rng.normal(size=(2, 30, 40))
    noise = lambda: rng.normal(scale=0.05, size=(30, 40))
    maps = {'a': [first], 'b': [first + noise()], 'c': [second], 'd': [second + noise()]}
    assert sessions(maps) == {'a': 0, 'b': 0, 'c': 1, 'd': 1}


@pytest.mark.parametrize('side', 'RL')
def test_angiosome_means_are_the_thermogram_means(side, inaoe_thermograms):
    """The database's sheet gives the means of the released temperatures over the foot and over its released angiosome masks."""
    sheet = pd.read_excel(WORKBOOK, sheet_name='DM Group', header=None).set_index(0).loc['DM004']
    temp, angiosomes = load_foot('DM004_M', side)
    regions = [np.ones(temp.shape, bool), *angiosomes]
    assert [temp[region & (temp > 0)].mean() for region in regions] == pytest.approx(sheet[dict(R=range(6, 11), L=range(12, 17))[side]].tolist(), abs=1e-6)
