"""Thresholds at the clinical rule's alarm rate. Every detector, the model and each rule, is set on the lesion-free units,
INAOE's people with diabetes, to alarm on the share of them the 2.2 degC six-site rule alarms on
(comparison/alarm_rate.py). A detector then finds more lesions only by reading the images better, not by alarming more
often.

The model has two outputs, one for the toe rows and one for the rest of the sole. At that rate, the toe output alarms on a
share of the units that is the reading's own (toe_alarm_rate in configs/alarm.json), and the other output fills the rest of
the budget among the units the toe output leaves. At another rate the toe output keeps the same part of the budget.
"""
import numpy as np


def value_at_rank(values, k):
    """The kth largest value, so that k units are at or above it; above every value when k is 0."""
    ordered = np.sort(values)[::-1]
    return ordered[k - 1] if k > 0 else np.nextafter(ordered[0], np.inf)


def threshold(values, rate):
    """The value that leaves round(rate * n) of the units at or above it."""
    return value_at_rank(values, int(round(rate * len(values))))


def split_thresholds(toe, body, rate, toe_part):
    """(toe threshold, body threshold) of the two-output alarm: round(rate * toe_part * n) units alarm on the toe output, at
    most the units that have one (a toe-amputated foot has none), and the body threshold fills the budget round(rate * n)
    among the units the toe output leaves."""
    n = len(toe)
    toe_threshold = value_at_rank(toe, min(int(round(rate * toe_part * n)), int(np.isfinite(toe).sum())))
    on_toe = toe >= toe_threshold
    return toe_threshold, value_at_rank(body[~on_toe], int(round(rate * n)) - on_toe.sum())
