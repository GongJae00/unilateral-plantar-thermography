"""The located readouts of comparison/located.py where each has a value known without it: at the comparison's own alarm rate,
radius every readout is the main lead, a detector's margin over its threshold is non-negative exactly where it alarms, and
the tolerant rule's reading splits into its terms."""
import numpy as np
import pytest

from comparison import criteria as C
from comparison import located as L
from lesions.build import RISE

DRAWS = 100      # of the intervals compared with each other


@pytest.fixture(scope='module')
def reads(lesion_table):
    return lesion_table, C.free_units(lesion_table, 'INAOE'), C.lesion_reads(lesion_table)


@pytest.fixture(scope='module')
def main_leads(reads):
    _, free, lesions = reads
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(C, 'DRAWS', DRAWS)
        return C.leads(free, lesions, C.everyone(lesions))


def test_readouts_at_the_comparison_point_are_the_main_leads(reads, main_leads, monkeypatch):
    table, free, lesions = reads
    monkeypatch.setattr(C, 'DRAWS', DRAWS)
    monkeypatch.setattr(L, 'LOW_RATES', [])
    monkeypatch.setattr(L, 'ASYMMETRIC_TENTH', 0.0)
    at_rise = L.by_rise(table[(table.read == 'free') | (table.amplitude == RISE)], free)[f'{RISE:g}']
    at_rate, symmetric = L.by_alarm_rate(free, lesions)[f'{C.ALARM_RATE:g}'], L.symmetric(free, lesions)
    for reading, main in main_leads.items():
        assert at_rise[reading]['all'] == at_rate[reading]['all'] == symmetric[reading]['all'] == main['all']
        assert at_rise['located'][reading] == main['all']['method']


def test_margin_detectors_are_the_model_and_its_best_rules(main_leads):
    assert L.MARGIN_DETECTORS == [main_leads['two_foot']['all']['rule'], 'two_foot', main_leads['one_foot']['all']['rule'], 'one_foot']


def test_matching_rate_locates_as_many_as_the_best_rule(reads):
    """At the rate the model locates at least as many lesions as the best rule does at the alarm rate, and one lesion-free
    person fewer it locates fewer."""
    _, free, lesions = reads
    count = lambda detector, rate: C.located_by(free, lesions, [detector], rate)[detector].sum()
    for model, rules in C.RULES.items():
        best = max(count(rule, C.ALARM_RATE) for rule in rules)
        rate = L.matching_rate(free, lesions, np.ones(len(lesions)), model, rules)
        assert count(model, rate) >= best > count(model, rate - 1 / len(free))


@pytest.mark.parametrize('name', L.MARGIN_DETECTORS)
def test_margin_is_non_negative_where_the_detector_alarms(name, reads):
    _, free, lesions = reads
    thresholds = C.detector_thresholds(free, name)
    iqr = L.lesion_free_iqr(free, thresholds)
    for part in (free, lesions):
        assert np.array_equal(L.margin(part, thresholds, iqr) >= 0, C.fires(part, thresholds))


def test_tolerant_split_adds_up_to_the_rules_reading(reads, reported):
    table, _, lesions = reads
    four_feet = lesions[lesions.foot.isin(sorted(lesions.foot.unique())[:4])]
    terms = L.tolerant_split(reported / 'lesions', table, four_feet)
    assert np.allclose(terms.reading, four_feet.sort_values('foot', kind='stable').tolerant)
    read = terms[np.isfinite(terms.reading)]
    assert np.allclose(read.reading, read.rise + read.plain + read.tolerance - read.offset, atol=1e-5)
    assert (read.tolerance <= 1e-9).all()      # the other foot's maximum within reach is no cooler than its own cell


def test_kinds_are_the_lesions_of_the_kinds_build(reported):
    table = C.tables(reported / 'kinds')
    lesions = C.lesion_reads(table)
    counts = L.by_kind(C.free_units(table, 'INAOE'), lesions)['lesions']
    assert sum(counts[kind] for kind in lesions.kind.unique()) == len(lesions)
    assert sum(counts[f'diffuse {low:g}-{high:g} cm'] for low, high in L.DIAMETER_BINS_CM) == counts['diffuse']
