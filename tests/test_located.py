"""The located readouts against the criteria's own +2 degC block (results/alarm.json C6.credits): at the criteria's
share, rise, radius and toe shares, each readout of comparison.located is the stored lead, the cross-rate resampling
included; a detector's margin over its threshold is non-negative exactly where criteria.alarms fires; and the
tolerant rule's reading at the cell that sets it is the stored reading, with a tolerance that never adds warmth. The
size of the reading region and the rise a 2 degC lesion reads as the rule's one-cell difference are those of the runs that
first read them (runs/explore_2026-12-02/reading_region_N383, runs/explore_2026-12-01/roi_units_N318c)."""
import json

import numpy as np
import pytest

from alarm.score import RUNS
from comparison import criteria as C
from comparison import located as L
from data.inaoe import ANGIOSOMES, INAOE_FEET, angiosome_means, load_foot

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
    monkeypatch.setattr(L, 'RADII_CM', [2.0])
    mine = C.plain(L.credit_radius(*focal))['2 cm']
    assert C.LOCATED_CM == 2.0
    assert mine['two_foot']['all'] == FOCAL['two_foot_rules_located']['all']
    assert mine['one_foot']['all'] == FOCAL['gap']['located']['all']


def test_symmetric_people_are_everyone_at_share_zero(focal, monkeypatch):
    monkeypatch.setattr(L, 'ASYMMETRIC_SHARE', 0.0)
    mine = C.plain(L.symmetric(*focal))
    assert mine['people'] == len(focal[0])
    assert mine['two_foot']['all'] == FOCAL['two_foot_rules_located']['all'] and mine['one_foot']['all'] == FOCAL['gap']['located']['all']


def test_matching_rate_locates_as_many_as_the_best_rule(focal):
    """At the rate the model locates at least as many lesions as the best rule does at SHARE, and one lesion-free person
    fewer it locates fewer; a rule matches itself at its own rate or below."""
    free, lesions = focal
    weights = np.ones(len(lesions))
    located = lambda share, detector: C.alarms(free, lesions, share, [detector], credit='located')[detector][1].sum()
    for model, rules in L.BLOCKS.values():
        best = max(located(C.SHARE, rule) for rule in rules)
        rate = L.matching_rate(free, lesions, weights, model, rules)
        assert located(rate, model) >= best > located(rate - 1 / len(free), model)
        assert L.matching_rate(free, lesions, weights, rules[0], rules[:1]) <= C.SHARE


@pytest.mark.parametrize('side', 'RL')
def test_angiosome_means_are_the_thermogram_means(side):
    """The database's sheet gives the means of the released temperatures over its released angiosome masks."""
    sheet = angiosome_means(INAOE_FEET / 'Plantar Thermogram Database.xlsx').loc['DM004', side]
    temp, angiosomes = load_foot(next(INAOE_FEET.glob('*/DM004_M')), 'DM004_M', side)
    assert temp[temp > 0].mean() == pytest.approx(sheet.foot, abs=1e-6)
    for name, region in zip(ANGIOSOMES, angiosomes):
        assert temp[region & (temp > 0)].mean() == pytest.approx(sheet[name], abs=1e-6)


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


def test_reading_region_is_the_first_runs(focal_table):
    log = (RUNS / 'explore_2026-12-02/reading_region_N383/read.log').read_text()
    kept = float(log.split('== current: cells kept (all, toe rows, below) [')[1].split()[0])
    assert round(L.region_share(focal_table, C.TABLES), 3) == kept


def test_peak_difference_is_the_first_runs():
    """The record's median over every +2 degC lesion (tests/test_results.py holds the record to its module)."""
    first = json.loads((RUNS / 'explore_2026-12-01/roi_units_N318c/roi_units.json').read_text())['by_rise']['2']['peak_difference_median_25_75'][0]
    assert json.loads(L.RESULTS.read_text())['tolerant_terms']['medians']['all']['peak_difference'] == pytest.approx(first, abs=1e-9)


def test_model_alone_is_the_lesions_both_readings_add(focal):
    """The lesions that, of MARGIN_DETECTORS, exactly the model's two readings locate."""
    free, lesions = focal
    located = np.stack([C.alarms(free, lesions, C.SHARE, [d], credit='located')[d][1] for d in L.MARGIN_DETECTORS], 1)
    pattern = [d in C.MODE_OF for d in L.MARGIN_DETECTORS]
    assert L.model_alone(free, lesions) == (located == pattern).all(1).mean()
