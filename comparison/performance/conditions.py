"""The comparison on the six conditions of lesions/simulation/law.py, five of which the model was not trained on, and on lesions made another
way, on INAOE.

  by_condition       at every rise, the share of the condition's lesions that reach it, both leads on them and what the other foot adds
  on_the_foot        the same when an alarm anywhere on the foot counts: an infection, osteomyelitis or a Charcot foot warms the foot
                     as a whole, and an alarm on the right foot is already of use
  whole_foot         for the conditions that warm the foot as a whole, the share of feet that how warm the foot is alarms on alone, at the
                     alarm rate: above its own pattern or above the other foot (alarm/whole_foot.py), each against its level
  whole_foot_alone   of each of these readings, the SD over the lesion-free feet and the threshold that it has alone at the alarm rate
  alarms_shared      with one foot, as the whole foot's alarm is given none to all of the lesion-free people alarmed: the share of the
                     pre-ulcerative lesions at RISE that the model locates, and of the feet of each condition that warms the whole foot
                     that it alarms on
  second_simulation  both leads on the lesions of lesions/simulation/second_simulation.py, whose heat solution and shapes the model was not
                     trained on, at every rise

Writes results/conditions.json:
    uv run python -m comparison.performance.conditions [--workers 6]
"""
import argparse
import json
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from alarm.net import READINGS
from comparison import criteria as C
from data.sets.inaoe import REPORTED
from lesions.planting.build import CONDITIONS, RISES, WHOLE_FOOT_CONDITIONS

RESULTS = Path('results/conditions.json')
WHOLE_FOOT = ['one_level', *(f'{reading}_whole_c' for reading in READINGS)]      # how warm a foot is: its level, above its own pattern, above the other foot


def by_rise(table, condition='pre_ulcer', dataset='INAOE', **operating_point):
    free, feet, out = C.free_units(table, dataset), table[(table.read == 'free') & (table.dataset == dataset)].foot.nunique(), {}
    for rise in RISES:
        lesions = C.lesion_reads(table, rise, dataset, condition)
        out[f'{rise:g}'] = dict(reached=lesions.weight.sum() / feet, lesions=len(lesions), second_foot=C.second_foot(free, lesions, **operating_point),
                                 **C.overall_leads(free, lesions, **operating_point))
    return out


def whole_foot(table, condition, dataset='INAOE'):
    free, at_rise = C.free_units(table, dataset), {f'{rise:g}': C.lesion_reads(table, rise, dataset, condition) for rise in RISES}
    return {rise: {reading: C.lead(free, lesions, f'{reading}_whole_c', ['one_level'], radius_cm=np.inf) for reading in READINGS} for rise, lesions in at_rise.items()}


def whole_foot_alone(table):
    free, people = table[(table.read == 'free') & (table.dataset == 'INAOE')], C.free_units(table)
    return {column: dict(sd_c=free[column].std(), threshold_c=C.value_at_rank(people[column], round(C.ALARM_RATE * len(people)))) for column in WHOLE_FOOT}


def alarms_shared(table):
    free, spots = C.free_units(table), C.lesion_reads(table)
    warm, people = {condition: C.lesion_reads(table, condition=condition) for condition in WHOLE_FOOT_CONDITIONS}, round(C.ALARM_RATE * len(free))
    out = []
    for given in range(people + 1):
        thresholds = C.beside_whole_foot(free, 'one_foot', dict(one_foot_whole_c=C.value_at_rank(free.one_foot_whole_c, given)))
        out.append(dict(given=given / people, located=C.located_share(C.located(spots, thresholds), spots),
                        alarmed={condition: C.located_share(C.fires(feet, thresholds), feet) for condition, feet in warm.items()}))
    return out


def condition_readouts(directory, second_simulation, workers=6):
    table = C.tables(directory)
    with Pool(workers) as pool:
        over = lambda conditions, readout: dict(zip(conditions, pool.map(readout, conditions, chunksize=1)))
        return C.plain(dict(by_condition=over(CONDITIONS, partial(by_rise, table)), on_the_foot=over(CONDITIONS, partial(by_rise, table, radius_cm=np.inf)),
                            whole_foot=over(WHOLE_FOOT_CONDITIONS, partial(whole_foot, table)),
                            whole_foot_alone=whole_foot_alone(table), alarms_shared=alarms_shared(table), second_simulation=by_rise(C.tables(second_simulation))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=6)
    readouts = condition_readouts(REPORTED / 'test', REPORTED / 'second_simulation', parser.parse_args().workers)
    RESULTS.write_text(json.dumps(readouts, indent=1) + '\n')
    print('wrote', RESULTS)
