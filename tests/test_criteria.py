"""The operating point and the credit of comparison/criteria.py on planted reads, and the units of the reported tables."""
import numpy as np
import pandas as pd

from alarm.thresholds import split_thresholds, threshold
from comparison import criteria as C
from detectors import rules as R
from layer.atlas import GRID


def test_threshold_leaves_the_rate_at_or_above_it():
    values = np.arange(100.0)
    assert (values >= threshold(values, 0.32)).sum() == 32 and (values >= threshold(values, 0)).sum() == 0


def test_split_thresholds_with_fewer_toes_than_the_toe_count():
    """Most units toe-amputated (toe output -inf), fewer units with toes than the toe count asks for: every unit with
    toes alarms on the toe output and the body output fills the rest of the budget."""
    toe = np.array([-np.inf] * 8 + [1.0, 2.0])
    body = np.arange(10.0)
    t, b = split_thresholds(toe, body, 0.5, 0.8)     # budget 5 units, toe count 4 against 2 units with toes
    assert t == 1.0 and b == 5.0 and ((toe >= t) | (body >= b)).sum() == 5


def test_credit_of_a_planted_lesion(planted_foot):
    """The hot cell alarms on all three lesions' feet and locates only the two whose center lies within 2 cm of it."""
    temp, mask, zones, cm = planted_foot
    atlas = np.zeros(GRID), np.ones(GRID)
    lesions = pd.DataFrame([R.one_foot(temp, mask, atlas, zones[z], cm) for z in ('far', 'near', 'on')])
    thresholds = {'one_hottest': 29.0}
    assert C.located(lesions, thresholds).tolist() == [False, True, True]
    assert C.located(lesions, thresholds, np.inf).tolist() == [True, True, True]
    assert not C.located(lesions, {'one_hottest': 31.0}, np.inf).any()


def test_model_peak_is_the_output_furthest_over_its_threshold():
    """A two-output detector's peak is that of the output with the larger margin over its own threshold, not the larger
    value."""
    lesions = pd.DataFrame(dict(two_foot_toe_foot=[6.0, 6.3], two_foot_body_foot=[5.6, 5.3],
                                two_foot_toe_peak_cm=[0.5, 0.5], two_foot_body_peak_cm=[3.0, 3.0]))
    thresholds = dict(two_foot_toe=5.8, two_foot_body=5.1)
    assert C.peak_cm(lesions, thresholds).tolist() == [3.0, 0.5]
    assert C.located(lesions, thresholds).tolist() == [False, True]


def test_comparison_takes_the_best_rule_and_resamples_people():
    """One reading that locates every lesion against two rules that locate half and none of them."""
    people = np.repeat(np.arange(20), 2)
    free = pd.DataFrame(dict(person=np.arange(20), one_hottest=np.linspace(30, 34, 20), one_range=np.linspace(1, 3, 20), one_itr=np.linspace(1, 3, 20)))
    found = dict(one_hottest=np.ones(40, bool), one_range=people < 10, one_itr=np.zeros(40, bool))
    lesions = pd.DataFrame(dict(person=people) | {f'{c}_foot': 99.0 for c in found} | {f'{c}_peak_cm': np.where(f, 0.0, 9.0) for c, f in found.items()})
    out = C.lead(free, lesions, 'one_hottest', ['one_range', 'one_itr'])
    assert (out['method'], out['best'], out['rule'], out['gap']) == (1.0, 0.5, 'one_range', 0.5)
    assert 0.2 < out['low'] < 0.5 < out['high'] < 0.8


def test_units_of_the_reported_tables(lesion_table):
    """A person with both feet in INAOE, a capture in IAC, and in CINVESTAV the first capture of a session, its person."""
    units = {'INAOE': C.free_units(lesion_table, 'INAOE')} | {camera: C.free_units(lesion_table, camera) for camera in ['IAC', 'CINVESTAV']}
    assert {d: (len(free), free.person.nunique()) for d, free in units.items()} == {'INAOE': (122, 122), 'IAC': (72, 19), 'CINVESTAV': (29, 29)}


def test_rules_and_model_read_the_same_cells(lesion_table):
    """A lesion with no cell of the reading region in its zone is unreadable to the every-cell rules and to the model
    alike, and no other lesion is."""
    lesions = C.lesion_reads(lesion_table)
    unread = lambda columns: np.isneginf(lesions[columns]).all(axis=1)
    assert (unread(['tolerant']) == unread(['two_foot_toe', 'two_foot_body'])).all()
    assert (unread(['one_range']) == unread(['one_foot_toe', 'one_foot_body'])).all()


def test_thresholds_alarm_on_the_rate(lesion_table):
    free = C.free_units(lesion_table, 'INAOE')
    for name in [*C.DETECTORS, *C.ONE_THRESHOLD]:
        alarmed = C.fires(free, C.detector_thresholds(free, name)).sum()
        assert alarmed == (34 if name in C.LITERAL_RULES else 39), name
    for name in C.ONE_THRESHOLD:
        toe, body = C.detector_thresholds(free, name).values()
        assert toe == body
