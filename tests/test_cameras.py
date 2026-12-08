"""The comparison on another camera at thresholds set elsewhere: what is located, the alarm rates and the paired interval."""
import numpy as np
import pandas as pd

from comparison import criteria as C
from comparison.generalization import cameras as K


def test_leads_at_fixed_thresholds():
    """Of ten people's lesions the model locates all and the tolerant rule every second one; the other rules alarm on no foot.
    The thresholds are given, so the interval moves with the people drawn alone and the lesion-free captures only set the
    alarm rates."""
    people = [f'person {i}' for i in range(10)]
    thresholds = {d: {C.STATISTIC.get(d, d): 1.0} for d in C.DETECTORS}
    columns = {column for t in thresholds.values() for column in t}
    free = pd.DataFrame(dict(person=people) | {column: np.zeros(10) for column in columns})
    free.loc[:1, 'tolerant'] = 2.0
    lesions = pd.DataFrame(dict(person=people, weight=1.0) | {column: np.zeros(10) for column in columns} | {f'{column}_cm': np.zeros(10) for column in columns})
    lesions[['two_foot', 'one_foot']] = 2.0
    lesions.loc[::2, 'tolerant'] = 2.0
    lead = K.with_alarm_rates(C.overall_leads(free, lesions, thresholds=thresholds), thresholds, free)['two_foot']
    assert (lead['method'], lead['best'], lead['rule']) == (1.0, 0.5, 'tolerant')
    assert (lead['method_alarm'], lead['best_alarm']) == (0.0, 0.2)
    assert 0 < lead['low'] < lead['gap'] < lead['high'] < 1


def test_inaoes_thresholds_leave_out_the_one_foot_alarm_of_the_whole_foot(lesion_table):
    """Its output alone alarms on the rate, so the shift of a camera's level alarms on nobody; with both feet the shift cancels and the alarm stays."""
    thresholds, free = K.inaoe_thresholds(lesion_table), C.free_units(lesion_table)
    assert set(thresholds['one_foot']) == {'one_foot'} and set(thresholds['two_foot']) == {'two_foot', 'two_foot_whole_c'}
    assert C.fires(free, thresholds['one_foot']).sum() == round(C.ALARM_RATE * len(free))
