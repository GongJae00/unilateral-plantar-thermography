"""Thresholds at the clinical rule's alarm rate. Every detector, the model and each rule, is set on the lesion-free units,
INAOE's people with diabetes, to alarm on the share of them the 2.2 degC six-site rule alarms on (configs/alarm.json
'alarm_share', computed in comparison/alarm_rate.py). A detector then finds more lesions only by reading the images better,
not by alarming more often.

The model has two outputs, one for the toe rows and one for the rest of the sole. At the alarm rate, toe_share of the units
alarm on the toe output (each reading's 'toe_share' in configs/alarm.json), and the other output fills the rest of the budget
among the units the toe output leaves. At another share the toe output keeps the same fraction of the budget.
"""
import numpy as np


def threshold(values, share):
    """The value that leaves round(share * n) of the units at or above it; above every value when that count is 0."""
    k = int(round(share * len(values)))
    ordered = np.sort(values)[::-1]
    return ordered[k - 1] if k > 0 else np.nextafter(ordered[0], np.inf)


def split_thresholds(toe, body, share, toe_share, alarm_share):
    """(toe threshold, body threshold) of the two-output alarm at share: round(share * toe_share / alarm_share * n)
    units alarm on the toe output, at most the units that have one (a toe-amputated foot has none), and the body
    threshold fills the budget round(share * n) among the units the toe output leaves."""
    n = len(toe)
    budget = int(round(share * n))
    toe_k = min(int(round(share * toe_share / alarm_share * n)), int(np.isfinite(toe).sum()))
    t = np.sort(toe)[::-1][toe_k - 1] if toe_k > 0 else np.nextafter(toe.max(), np.inf)
    rest = np.sort(body[toe < t])[::-1]
    left = budget - (toe >= t).sum()
    return t, (rest[left - 1] if left > 0 else np.nextafter(rest[0], np.inf))
