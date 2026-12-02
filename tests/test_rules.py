"""The rules of detectors/rules.py: every statistic of two INAOE people and one capture of each other camera, read from the
cells, equals the reported build's rules.csv, and a planted foot with one hot cell pins where each rule peaks."""
import numpy as np
import pandas as pd
import pytest

from data.external import cinvestav_capture, iac_capture
from data.inaoe import GRID
from detectors import rules as R
from layer.cells import person_folds
from lesions.build import stored_reads
from lesions.placement import peak_distance

FEET = {('INAOE', 'DM004_M'): [96, 97], ('INAOE', 'DM076_M'): [240, 241], ('IAC', 'ADM001_T0'): [0], ('CINVESTAV', 'IR000062'): [44]}
CAPTURE = dict(IAC=iac_capture, CINVESTAV=cinvestav_capture)
KEY = ['dataset', 'foot', 'cache_row']
pytestmark = pytest.mark.filterwarnings('ignore::RuntimeWarning')     # statistics over cells no foot covers


@pytest.mark.parametrize('dataset, name', FEET)
def test_statistics_equal_the_reported_table(dataset, name, reported):
    reads = stored_reads(reported / 'lesions').query('dataset == @dataset and name == @name')
    atlases, folds = R.lesion_free_atlases(), person_folds()
    mine = []
    for foot in FEET[dataset, name]:
        part = reads[reads.foot == foot]
        if dataset == 'INAOE':
            sites, atlas = R.inaoe_sites(name, part.side.iloc[0]), atlases[folds[foot]]
        else:
            sites, atlas = R.capture_sites(CAPTURE[dataset](name)), atlases['all']
        cache = np.load(reported / 'lesions/cache' / f'{dataset}_{foot:03d}.npz')
        mine.append(R.foot_statistics(cache, dict(zip(part.cache_row, zip(part.outline, part.target))), sites, atlas).assign(dataset=dataset, foot=foot))
    mine = pd.concat(mine).set_index(KEY)
    stored = pd.read_csv(reported / 'lesions/rules.csv').set_index(KEY).loc[mine.index]
    assert len(mine) == len(reads) and set(reads.read) == {'free', 'lesion'}
    for column in [*R.STATISTICS, *R.FOOT_COLUMNS]:
        np.testing.assert_allclose(mine[column].to_numpy(float), stored[column].to_numpy(float), rtol=0, atol=5e-6, equal_nan=True, err_msg=column)     # the table's float32 text


def test_peak_distance(planted_foot):
    """From a cell to the centroid of the zone's cells, in cm along each axis's own cell size."""
    _, _, zones, cm = planted_foot
    assert peak_distance((60, 24), zones['far'], cm) == pytest.approx(5.0)
    assert peak_distance((60, 24), zones['near'], cm) == pytest.approx(1.0)
    assert peak_distance((56, 21), zones['on'], cm) == pytest.approx(np.hypot(1.0, 1.5))


def test_one_foot_rules_peak_at_the_hot_cell(planted_foot):
    """In the zone each rule reads the plain foot; over the foot, the hot cell, 5 cm from a zone beside it."""
    temp, mask, zones, cm = planted_foot
    atlas = np.zeros(GRID), np.ones(GRID)
    far, on = (R.one_foot(temp, mask, atlas, zones[z], cm) for z in ('far', 'on'))
    assert (far['one_hottest'], far['one_hottest_foot'], far['one_range'], far['one_range_foot']) == (28.0, 30.0, 0.0, 2.0)
    assert far['one_atlas_foot'] == 2.0 and all(far[f'{r}_peak_cm'] == pytest.approx(5.0) for r in ('one_range', 'one_atlas', 'one_hottest'))
    assert (on['one_hottest'], on['one_hottest_peak_cm']) == (30.0, 0.0)


def test_two_foot_rules_peak_at_the_hot_cell(planted_foot):
    """Against a uniform other foot, the tolerant rule peaks at the hot cell; the anatomic rule at its warmest site."""
    temp, mask, zones, cm = planted_foot
    ref_temp = np.where(mask, 28.0, 0.0)
    out = R.readouts(temp, mask, ref_temp, mask, cm, zones['far'])
    offset = 2.0 / mask.sum()
    assert out['tolerant_foot'] == pytest.approx(2.0 - offset) and out['tolerant'] == pytest.approx(-offset)
    assert out['tolerant_peak_cm'] == pytest.approx(5.0)
    sites = dict(hallux=(20, 24), MTH1=(60, 24), heel=(100, 24))
    out = R.anatomic(temp, mask, ref_temp, mask, sites, zones['far'], cm)
    assert (out['anatomic'], out['anatomic_foot'], out['anatomic_peak_cm']) == (-np.inf, 2.0, pytest.approx(5.0))


def test_site_rules_read_nothing_without_a_site(planted_foot):
    temp, mask, zones, cm = planted_foot
    out = R.anatomic(temp, mask, temp, mask, dict(hallux=(0, 0)), zones['on'], cm)
    assert out['anatomic'] == out['anatomic_foot'] == -np.inf and np.isnan(out['anatomic_peak_cm'])


def test_site_range_credit(planted_foot):
    """The range of the sites counts at the lesion only when its warmest site is in the zone or, with none in it, is
    the site nearest to it; over the foot it always counts, its peak at the warmest site."""
    _, mask, zones, cm = planted_foot
    temp = np.where(mask, 28.0, 0.0)
    sites = dict(hallux=(20, 24), MTH1=(60, 24), heel=(100, 24))
    temp[20, 24], temp[100, 24] = 31.0, 27.0
    beside_hallux = np.zeros(GRID, bool)
    beside_hallux[26:29, 23:26] = True
    assert R.site_range(temp, mask, sites, zones['on'], cm) == dict(one_itr=-np.inf, one_itr_foot=4.0, one_itr_peak_cm=pytest.approx(10.0))
    assert R.site_range(temp, mask, sites, beside_hallux, cm) == dict(one_itr=4.0, one_itr_foot=4.0, one_itr_peak_cm=pytest.approx(1.75))
    assert R.site_range(temp, mask, dict(MTH1=(60, 24)), zones['on'], cm)['one_itr_foot'] == -np.inf
