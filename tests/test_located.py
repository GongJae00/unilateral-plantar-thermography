"""The located readouts against the criteria's own +2 degC block (results/alarm.json C6.credits): at the criteria's
share, rise, radius and toe shares, each readout of comparison.located is the stored lead, the cross-rate resampling
included; a detector's margin over its threshold is non-negative exactly where criteria.alarms fires; and the
tolerant rule's reading at the cell that sets it is the stored reading, with a tolerance that never adds warmth."""
import json

import numpy as np
import pytest

from comparison import criteria as C
from comparison import located as L

STORED = json.loads(C.RESULTS.read_text())['C6']['credits']
FOCAL, KINDS = STORED['focal']['2'], STORED['kinds']['2']
GAP = ['method', 'best', 'gap', 'low', 'high']


@pytest.fixture(scope='module')
def focal_table():
    return C.tables(C.TABLES)


@pytest.fixture(scope='module')
def focal(focal_table):
    return C.free_units(focal_table, 'INAOE'), C.lesion_reads(focal_table, 'INAOE')


@pytest.fixture(scope='module')
def kinds():
    table = C.tables(C.KINDS_TABLES)
    return C.free_units(table, 'INAOE'), C.lesion_reads(table, 'INAOE')


def test_leads_at_the_criteria_share(focal):
    free, lesions = focal
    mine = C.plain(L.leads(free, lesions, L.zone_groups(lesions)))
    assert mine['two_foot'] == FOCAL['two_foot_rules_located']
    assert mine['one_foot'] == FOCAL['gap']['located']


def test_lead_by_rise_at_the_criteria_rise(focal_table, focal):
    at_criteria_rise = focal_table[(focal_table.read == 'free') | (focal_table.amplitude == C.AMPLITUDE)]
    mine = C.plain(L.by_rise(at_criteria_rise, focal[0]))
    assert list(mine) == [f'{C.AMPLITUDE:g}'] and mine[f'{C.AMPLITUDE:g}'] == FOCAL['two_foot_rules_located']


def test_leads_by_share_at_the_criteria_share(focal, monkeypatch):
    monkeypatch.setattr(L, 'LOW_SHARES', [])
    mine = C.plain(L.by_share(*focal))[f'{C.SHARE:g}']
    assert mine['two_foot'] == FOCAL['two_foot_rules_located'] and mine['one_foot'] == FOCAL['gap']['located']


def test_margin_detectors_are_the_strongest_rules():
    assert L.MARGIN_DETECTORS == [FOCAL['two_foot_rules_located']['all']['rule'], 'final', FOCAL['gap']['located']['all']['rule'], 'one_net']


def test_nominal_credit_radius(focal, monkeypatch):
    monkeypatch.setattr(L, 'POSSIBLE_PIXEL_MM', [])
    mine = C.plain(L.credit_radius(*focal))[f'{L.NOMINAL_PIXEL_MM:g} mm']
    assert C.LOCATED_CM == 2.0 and mine['located_cm'] == 2.0
    assert mine['two_foot']['all'] == FOCAL['two_foot_rules_located']['all']
    assert mine['one_foot']['all'] == FOCAL['gap']['located']['all']


def test_cross_rate_at_the_share(focal, monkeypatch):
    monkeypatch.setattr(L, 'LOW_SHARES', [])
    mine = L.cross_rate(*focal)
    for block, stored in (('two_foot', FOCAL['two_foot_rules_located']['all']), ('one_foot', FOCAL['gap']['located']['all'])):
        assert np.allclose([mine[block][f'{C.SHARE:g}'][k] for k in GAP], [stored[k] for k in GAP])


def test_own_toe_shares(focal, monkeypatch):
    monkeypatch.setattr(L, 'SECOND_FOOT_SHARES', [C.SHARE])
    monkeypatch.setattr(L, 'MATCHED_TOE_SHARES', [])
    mine = C.plain(L.toe_share(*focal))[f'share {C.SHARE:g}, toe share own']['all']
    assert mine == FOCAL['two_foot_minus_one_foot']['located']['all']


def test_kinds_pooled(kinds):
    mine = C.plain(L.by_kind(*kinds))
    assert mine['located']['two_foot']['all'] == KINDS['two_foot_rules_located']['all']
    assert mine['located']['one_foot']['all'] == KINDS['gap']['located']['all']
    assert sum(mine['lesions'][f'diffuse {low:g}-{high:g} cm'] for low, high in L.DIAMETER_BINS_CM) == mine['lesions']['diffuse']


def test_one_foot_lead_on_the_foot(focal):
    free, lesions = focal
    assert C.plain(L.leads(free, lesions, L.everyone(lesions), credit='on the foot'))['one_foot']['all'] == FOCAL['gap']['on the foot']['all']


@pytest.mark.parametrize('name', L.MARGIN_DETECTORS)
def test_margin_fires_with_the_detector(focal, name):
    free, lesions = focal
    thresholds = C.detector_thresholds(free, C.SHARE, name)
    iqr = L.lesion_free_iqr(free, thresholds)
    free_alarm, at_lesion = C.alarms(free, lesions, C.SHARE, [name])[name]
    assert np.array_equal(L.margin(free, thresholds, iqr) >= 0, free_alarm)
    assert np.array_equal(L.margin(lesions, thresholds, iqr) >= 0, at_lesion)


def test_tolerant_split_reads_the_stored_reading(focal_table, focal):
    _, lesions = focal
    four_feet = lesions[lesions.foot.isin(sorted(lesions.foot.unique())[:4])]
    terms = L.tolerant_split(C.TABLES, focal_table, four_feet)
    assert np.allclose(terms.reading, four_feet.sort_values('foot', kind='stable').tolerant)
    assert (terms.tolerance[np.isfinite(terms.reading)] <= 1e-9).all()   # the other foot's warmest cell within reach is no cooler than its own
