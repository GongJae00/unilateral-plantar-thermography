"""The operating point and the credit of comparison/criteria.py on planted reads, and the units of the reported tables."""
import numpy as np
import pandas as pd
import pytest

from alarm.net import READINGS
from comparison import criteria as C
from data.layer.atlas import GRID
from detectors import rules as R
from lesions.planting.build import CONDITIONS, RISES


def test_value_at_rank_leaves_that_many_at_or_above_it():
    values = np.arange(100.0)
    assert (values >= C.value_at_rank(values, 32)).sum() == 32 and (values >= C.value_at_rank(values, 0)).sum() == 0


def test_whole_foot_alarms_count_in_the_rate():
    """The alarms of the whole foot and the output's together are the budget, and with one foot as many are the whole foot's as with both."""
    rng = np.random.default_rng(0)
    free = pd.DataFrame(dict(two_foot=rng.normal(size=100), one_foot=rng.normal(size=100), two_foot_whole_c=rng.normal(1.5, 0.5, size=100),
                             one_foot_whole_c=rng.normal(0, 2, size=100)))
    warm = []
    for reading in READINGS:
        thresholds = C.detector_thresholds(free, reading, 0.32)
        warm.append(C.fires(free, {column: t for column, t in thresholds.items() if column == f'{reading}_whole_c'}).sum())
        assert set(thresholds) == {reading, f'{reading}_whole_c'} and C.fires(free, thresholds).sum() == 32
    assert warm[0] == warm[1] == (free.two_foot_whole_c >= 2.2).sum() > 0


def test_credit_of_a_planted_lesion(planted_foot):
    """The hot cell alarms on all three lesions' feet and locates the one it lies on and the one whose center lies within 2 cm of it."""
    temp, mask, zones, cm = planted_foot
    lesions = pd.DataFrame([R.one_foot(temp, mask, cm, zones[z], {}, (np.zeros(GRID), np.ones(GRID))) for z in ('far', 'near', 'on')])
    thresholds = {'one_hottest': 29.0}
    assert C.located(lesions, thresholds).tolist() == [False, True, True]
    assert C.located(lesions, thresholds, np.inf).tolist() == [True, True, True]
    assert not C.located(lesions, {'one_hottest': 31.0}, np.inf).any()


def test_the_whole_foot_alarms_without_moving_the_mark():
    lesions = pd.DataFrame(dict(two_foot=[4.0, 4.0, 6.0], two_foot_cm=[0.5, 3.0, 0.5], two_foot_whole_c=[3.0, 3.0, 0.0]))
    assert C.located(lesions, dict(two_foot_whole_c=2.2, two_foot=5.0)).tolist() == [True, False, True]
    assert C.located(lesions, dict(two_foot=5.0)).tolist() == [False, False, True]


def test_comparison_takes_the_best_rule_and_resamples_people():
    """One reading that locates every lesion against two rules that locate half and none of them, and the same lesions weighted to the
    half that the rule locates."""
    people = np.repeat(np.arange(20), 2)
    free = pd.DataFrame(dict(person=np.arange(20), one_hottest=np.linspace(30, 34, 20), one_range=np.linspace(1, 3, 20), one_itr=np.linspace(1, 3, 20)))
    found = dict(one_hottest=np.ones(40, bool), one_range=people < 10, one_itr=np.zeros(40, bool))
    lesions = pd.DataFrame(dict(person=people, weight=1.0) | {c: 99.0 for c in found} | {f'{c}_cm': np.where(f, 0.0, 9.0) for c, f in found.items()})
    out = C.lead(free, lesions, 'one_hottest', ['one_range', 'one_itr'])
    assert (out['method'], out['best'], out['rule'], out['gap']) == (1.0, 0.5, 'one_range', 0.5)
    assert 0.2 < out['low'] < 0.5 < out['high'] < 0.8
    weighted = C.lead(free, lesions.assign(weight=np.where(people < 10, 3.0, 1.0)), 'one_hottest', ['one_range', 'one_itr'])
    assert weighted['best'] == pytest.approx(0.75)


def test_units_of_the_reported_tables(lesion_table):
    """A person with both feet in INAOE, a capture in IAC, and in CINVESTAV the first capture of a session, its person."""
    units = {dataset: C.free_units(lesion_table, dataset) for dataset in ('INAOE', 'IAC', 'CINVESTAV')}
    assert len(units['INAOE']) == units['INAOE'].person.nunique() == 122
    assert len(units['IAC']) > units['IAC'].person.nunique() and len(units['CINVESTAV']) == units['CINVESTAV'].person.nunique()


def test_weights_lay_every_conditions_lesions_on_its_sites(lesion_table):
    """Over a foot the weights of a condition's lesions add up to 1 at a rise that all of them reach, and to less at any other."""
    for condition in CONDITIONS:
        totals = C.lesion_reads(lesion_table, RISES[0], condition=condition).groupby('foot').weight.sum()
        assert totals.max() == pytest.approx(1)


def test_thresholds_alarm_on_the_rate(lesion_table):
    free = C.free_units(lesion_table)
    for name in C.DETECTORS:
        rate = C.fires(free, C.detector_thresholds(free, name)).mean()
        assert name in C.LITERAL_RULES or rate == pytest.approx(C.ALARM_RATE, abs=0.5 / len(free)), name
