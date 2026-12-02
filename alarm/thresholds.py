"""Thresholds at the clinical rule's own alarm rate. Every detector, the learned alarm and each rule, is set on the
lesion-free units, INAOE's people with diabetes, to alarm on the share of them the 2.2 degC six-site rule alarms on, 0.3197
(configs/alarm.json 'alarm_share'), as read on the registered grid of data/ before the layer existed; read on the
layer's reading region the same rule alarms on 0.279 (34 of 122), and the share was kept fixed. A detector then finds more
lesions only by reading the images better, not by alarming more often.
The learned alarm has two outputs, toes and body: at the alarm rate, toe_share of the units come
from the toe output (each recipe's 'toe_share' in configs/alarm.json, of the 0.3197), and the rest of the budget from the body output
among the units the toe output leaves; at another share the toe output keeps the same fraction of the budget.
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
