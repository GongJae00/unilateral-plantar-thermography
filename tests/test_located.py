"""The located readouts of comparison/located.py where each has a value known without it: at the comparison's own alarm rate,
radius and people every readout is the main lead."""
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
    monkeypatch.setattr(L, 'ASYMMETRIC_TENTH', 0.0)
    main = C.leads(free, lesions, C.everyone(lesions))
    at_rise = L.by_rise(table, free)[f'{RISE:g}']
    at_rate, symmetric = L.by_alarm_rate(free, lesions)[f'{C.ALARM_RATE:g}'], L.symmetric(free, lesions)
    for reading, lead in main.items():
        assert at_rise[reading]['all'] == at_rate[reading]['all'] == symmetric[reading]['all'] == lead['all']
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


def test_groups_cover_the_lesions(reads):
    _, _, lesions = reads
    groups = L.groups(lesions)
    assert (np.sum([groups[region] for region in L.REGIONS], 0) == 1).all()
    assert (np.sum([groups[width] for width in L.WIDTHS_CM], 0) == 1).all()
