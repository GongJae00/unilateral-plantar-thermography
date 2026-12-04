"""The comparison on STANDUP, people with diabetes before a first ulcer and a camera that had no part in the choice of the model, its
training or its thresholds. The weights are unchanged, and the pre-ulcerative lesions, the credit and the two sets of
thresholds are comparison/cameras.py's, at every peak rise.

  alarm_rate   the share of its people whom each detector alarms on at INAOE's thresholds, in all and in the set's own groups of
               risk: R0 without neuropathy or ischemia, R1 with neuropathy, R2 with ischemia

Reads the lesions builds test, for INAOE's thresholds, and standup, and writes results/standup.json:
    uv run python -m comparison.standup
"""
import json
from pathlib import Path

from comparison import criteria as C
from comparison.cameras import camera_lead
from data.external import standup_listing
from data.inaoe import REPORTED
from lesions.build import RISES

RESULTS = Path('results/standup.json')


def standup_readouts(inaoe_table, table):
    inaoe, free = C.free_units(inaoe_table, 'INAOE'), C.free_units(table, 'STANDUP')
    thresholds = {d: C.detector_thresholds(inaoe, d) for d in C.DETECTORS}
    risk = free.person.map(standup_listing().risk)
    groups = C.everyone(free) | {group: risk == group for group in sorted(risk.dropna().unique())}
    return C.plain({f'{rise:g}': camera_lead(thresholds, free, C.lesion_reads(table, rise, 'STANDUP')) for rise in RISES}
                   | dict(alarm_rate={group: dict(people=of.sum()) | {d: C.fires(free[of], t).mean() for d, t in thresholds.items()}
                                      for group, of in groups.items()}))


if __name__ == '__main__':
    RESULTS.write_text(json.dumps(standup_readouts(C.tables(REPORTED / 'test'), C.tables(REPORTED / 'standup')), indent=1) + '\n')
    print('wrote', RESULTS)
