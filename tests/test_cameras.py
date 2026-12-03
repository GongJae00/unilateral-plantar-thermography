"""The comparison on another camera at fixed thresholds: what is located, the alarm rates and the paired interval."""
import numpy as np
import pandas as pd

from comparison import cameras as K
from comparison import criteria as C


def test_leads_at_fixed_thresholds():
    """Of ten people's lesions the model locates all and the tolerant rule every second one; the other rules alarm on no foot.
    The thresholds are given, so the interval moves with the people drawn alone and the lesion-free captures only set the
    alarm rates."""
    people = [f'person {i}' for i in range(10)]
    thresholds = {d: {C.RULE_STATISTIC.get(d, d): 1.0} for d in C.DETECTORS}
    columns = {column for t in thresholds.values() for column in t}
    free = pd.DataFrame(dict(person=people) | {column: np.zeros(10) for column in columns})
    free.loc[:1, 'tolerant'] = 2.0
    lesions = pd.DataFrame(dict(person=people) | {f'{column}_foot': np.zeros(10) for column in columns} | {f'{column}_peak_cm': np.zeros(10) for column in columns})
    for column in ('two_foot', 'one_foot'):
        lesions[f'{column}_foot'] = 2.0
    lesions.loc[::2, 'tolerant_foot'] = 2.0
    lead = K.leads_at(thresholds, free, lesions)['two_foot']
    assert (lead['method'], lead['best'], lead['rule']) == (1.0, 0.5, 'tolerant')
    assert (lead['method_alarm'], lead['best_alarm']) == (0.0, 0.2)
    assert 0 < lead['low'] < lead['gap'] < lead['high'] < 1
