"""The rules of detectors/rules.py: every statistic of two INAOE people and one capture of each other camera, read from the
cells, equals the reported build's rules.csv, and a planted foot with one hot cell pins where each rule peaks."""
import numpy as np
import pandas as pd
import pytest

from data.layer.atlas import GRID
from data.layer.cells import person_folds
from data.sets.external import cinvestav_capture, iac_capture
from detectors import rules as R
from lesions.planting.build import stored_reads
from lesions.planting.placement import peak_distance

FEET = {('INAOE', 'DM004_M'): [96, 97], ('INAOE', 'DM076_M'): [240, 241], ('IAC', 'ADM001_T0'): [0], ('CINVESTAV', 'IR000062'): [44]}
CAPTURE = dict(IAC=iac_capture, CINVESTAV=cinvestav_capture)
pytestmark = pytest.mark.filterwarnings('ignore::RuntimeWarning')     # statistics over cells no foot covers


@pytest.mark.parametrize('dataset, name', FEET)
def test_statistics_equal_the_reported_table(dataset, name, reported, inaoe_thermograms, other_cameras, assert_reported_scores):
    reads = stored_reads(reported / 'test').query('dataset == @dataset and name == @name')
    atlases, folds = R.lesion_free_atlases(), person_folds()
    if dataset == 'INAOE':
        mine = pd.concat([R.inaoe_statistics(reported / 'test', reads[reads.foot == foot], atlases[folds[foot]]) for foot in FEET[dataset, name]])
    else:
        mine = R.capture_statistics(reported / 'test', reads, atlases['all'], CAPTURE[dataset](name))
    assert len(mine) == len(reads)
    assert_reported_scores(mine, 'test/rules.csv', atol=5e-6)     # the table's float32 text


def test_peak_distance(planted_foot):
    """0 on the lesion, and from a cell beside it the distance to the centroid of the zone's cells, in cm along each axis's own cell size."""
    _, _, zones, cm = planted_foot
    assert peak_distance((60, 24), zones['far'], cm) == pytest.approx(5.0)
    assert peak_distance((60, 24), zones['near'], cm) == pytest.approx(1.0)
    assert peak_distance((56, 21), zones['on'], cm) == pytest.approx(np.hypot(1.0, 1.5))
    assert peak_distance((61, 25), zones['on'], cm) == 0


def read_rules(planted_foot, zone, sites, ref_temp=None, temp=None):
    """Every statistic of a planted foot at the sites' cells against an other foot, uniform unless given."""
    planted, mask, zones, cm = planted_foot
    temp, atlas = planted if temp is None else temp, (np.zeros(GRID), np.ones(GRID))
    ref_temp = np.where(mask, 28.0, 0.0) if ref_temp is None else ref_temp
    return R.two_foot(temp, mask, ref_temp, mask, cm, zones[zone], sites) | R.one_foot(temp, mask, cm, zones[zone], sites, atlas)


SITES = dict(hallux=(20, 24), MTH1=(60, 24), heel=(100, 24))


def test_rules_mark_the_hot_cell(planted_foot):
    """Every rule that reads the cells or the site there reads the hot cell's 2 degC and marks it, 5 cm from the lesion beside it."""
    out = read_rules(planted_foot, 'far', SITES)
    offset = 2.0 / planted_foot[1].sum()
    assert (out['one_hottest'], out['one_range'], out['one_atlas'], out['one_itr'], out['anatomic']) == (30.0, 2.0, 2.0, 2.0, 2.0)
    assert out['tolerant'] == pytest.approx(2.0 - offset)
    assert all(out[f'{rule}_cm'] == pytest.approx(5.0) for rule in ('one_hottest', 'one_range', 'one_atlas', 'one_itr', 'anatomic', 'tolerant'))
    assert read_rules(planted_foot, 'on', SITES)['one_hottest_cm'] == 0


def test_site_rules_read_nothing_without_a_site(planted_foot):
    out = read_rules(planted_foot, 'on', dict(hallux=(0, 0)))
    assert out['anatomic'] == out['one_itr'] == out['one_level'] == -np.inf and np.isnan(out['anatomic_cm']) and np.isnan(out['one_itr_cm'])
    assert read_rules(planted_foot, 'on', dict(MTH1=(60, 24)))['one_itr'] == -np.inf       # one site has no range


def test_site_range_is_marked_at_the_warmest_site(planted_foot):
    _, mask, zones, cm = planted_foot
    temp = np.where(mask, 28.0, 0.0)
    temp[20, 24], temp[100, 24] = 31.0, 27.0
    out = read_rules(planted_foot, 'on', SITES, temp=temp)
    assert (out['one_itr'], out['one_itr_cm']) == (4.0, pytest.approx(10.0)) and (out['one_level'], out['one_level_cm']) == (28.0, pytest.approx(10.0))
