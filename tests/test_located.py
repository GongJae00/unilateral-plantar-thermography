"""The located readouts of comparison/located.py where each has a value known without it: at the comparison's own rise and alarm rate
every readout is the main lead."""
import numpy as np
import pytest

from comparison import criteria as C
from comparison import located as L
from lesions.build import RISE

DRAWS = 100      # of the intervals compared with each other


@pytest.fixture(scope='module')
def reads(lesion_table):
    return lesion_table, C.free_units(lesion_table), C.lesion_reads(lesion_table)


def test_readouts_at_the_comparison_point_are_the_main_leads(reads, monkeypatch):
    table, free, lesions = reads
    monkeypatch.setattr(C, 'DRAWS', DRAWS)
    monkeypatch.setattr(L, 'RISES', [RISE])
    monkeypatch.setattr(L, 'LOW_RATES', [])
    main = C.leads(free, lesions, C.everyone(lesions))
    at_rise, at_rate = L.by_rise(table, free)[f'{RISE:g}'], L.by_alarm_rate(free, lesions)[f'{C.ALARM_RATE:g}']
    for reading, lead in main.items():
        assert at_rise[reading]['all'] == at_rate[reading]['all'] == lead['all']
        assert at_rise['located'][reading] == pytest.approx(lead['all']['method'])


def test_matching_rate_locates_as_many_as_the_best_rule(reads):
    """At the rate the model locates at least as many lesions as the best rule does at the alarm rate, and one lesion-free
    person fewer it locates fewer."""
    _, free, lesions = reads
    share = lambda detector, rate: C.located_share(C.located_by(free, lesions, [detector], rate)[detector], lesions)
    for model, rules in C.RULES.items():
        best = max(share(rule, C.ALARM_RATE) for rule in rules)
        rate = L.matching_rate(free, lesions, np.ones(len(lesions)), model, rules)
        assert share(model, rate) >= best > share(model, rate - 1 / len(free))


def test_lesions_missed_by_the_rule_counted_one_by_one(reads):
    _, free, lesions = reads
    for reading, missed in L.missed_by_the_rule(free, lesions).items():
        (threshold,), rule = C.detector_thresholds(free, missed['rule']).values(), C.STATISTIC.get(missed['rule'], missed['rule'])
        found = C.located_by(free, lesions, [reading, missed['rule']])
        counted = dict(on_lesion=0, elsewhere=0, alarm_elsewhere=0)
        for k, lesion in lesions.iterrows():
            if found[reading][k] and not found[missed['rule']][k]:
                counted['on_lesion' if lesion[f'{rule}_cm'] <= C.LOCATED_CM else 'alarm_elsewhere' if lesion[rule] >= threshold else 'elsewhere'] += lesion.weight
        assert missed['lesions'] == pytest.approx(sum(counted.values()) / lesions.weight.sum())
        assert {part: missed[part] for part in counted} == pytest.approx({part: weight / sum(counted.values()) for part, weight in counted.items()})


def test_groups_cover_the_lesions(reads):
    _, _, lesions = reads
    groups = L.groups(lesions)
    assert (np.sum([groups[region] for region in L.REGIONS], 0) == 1).all()
    assert (np.sum([groups[width] for width in L.WIDTHS_CM], 0) == 1).all()
