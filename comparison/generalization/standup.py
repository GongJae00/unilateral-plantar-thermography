"""The comparison on STANDUP, people with diabetes before a first ulcer and a camera that had no part in the choice of the model, its
training or its thresholds. The weights are unchanged, and the pre-ulcerative lesions, the credit and the two sets of
thresholds are comparison/generalization/cameras.py's, at every peak rise.

  by_risk      both leads at RISE in each of the set's own groups of risk, with the thresholds set on all its people: R0 without neuropathy
               or ischemia, R1 with neuropathy alone, R2 its high-risk group, which includes those with ischemia, and the share of each
               group's people whom the model and the best rule alarm on
  alarm_rate   the share of its people whom each detector alarms on at INAOE's thresholds, in all and in these groups
  one_foot_against_two_foot_rules   the model with one foot against the best of the rules with both at RISE, with the thresholds set on all its people

Reads the lesions builds test, for INAOE's thresholds, and standup, and writes results/standup.json:
    uv run python -m comparison.generalization.standup
"""
import json
from pathlib import Path

from comparison import criteria as C
from comparison.generalization.cameras import camera_lead, inaoe_thresholds, with_alarm_rates
from data.sets.external import standup_listing
from data.sets.inaoe import REPORTED
from lesions.planting.build import RISE, RISES

RESULTS = Path('results/standup.json')


def standup_readouts(inaoe_table, table):
    thresholds, free = inaoe_thresholds(inaoe_table), C.free_units(table, 'STANDUP')
    risk, at_rise = standup_listing().risk, {rise: C.lesion_reads(table, rise, 'STANDUP') for rise in RISES}
    of_risk = lambda reads: {group: (reads.person.map(risk) == group).to_numpy() for group in sorted(risk.dropna().unique())}
    own_thresholds, people = C.all_thresholds(free), of_risk(free)
    return C.plain({f'{rise:g}': camera_lead(thresholds, free, lesions) for rise, lesions in at_rise.items()}
                   | dict(one_foot_against_two_foot_rules=C.lead(free, at_rise[RISE], 'one_foot', C.RULES['two_foot']),
                          by_risk={reading: {group: with_alarm_rates({reading: lead}, own_thresholds, free[people[group]])[reading] for group, lead in of_reading.items()}
                                   for reading, of_reading in C.leads(free, at_rise[RISE], of_risk(at_rise[RISE])).items()},
                          alarm_rate={group: dict(people=of.sum()) | {d: C.fires(free[of], t).mean() for d, t in thresholds.items()}
                                      for group, of in (C.everyone(free) | people).items()}))


if __name__ == '__main__':
    RESULTS.write_text(json.dumps(standup_readouts(C.tables(REPORTED / 'test'), C.tables(REPORTED / 'standup')), indent=1) + '\n')
    print('wrote', RESULTS)
