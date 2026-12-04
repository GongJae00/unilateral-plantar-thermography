"""The comparison on the six conditions of lesions/law.py, five of which the model was not trained on, and on lesions made another
way, on INAOE.

  by_condition       at every rise, the share of the condition's lesions that reach it and both leads on them
  on_the_foot        the same when an alarm anywhere on the foot counts: an infection, osteomyelitis or a Charcot foot warms the foot
                     as a whole, and an alarm on the right foot is already of use
  whole_foot         for the conditions that warm the foot as a whole, the share of feet that how warm the foot is alarms on alone, at the
                     alarm rate: above its own pattern or above the other foot (alarm/whole_foot.py), each against its level
  second_simulation  both leads on the lesions of lesions/second_simulation.py, whose heat solution and shapes the model was not
                     trained on, at every rise

Writes results/conditions.json:
    uv run python -m comparison.conditions [--workers 6]
"""
import argparse
import json
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from alarm.net import READINGS
from comparison import criteria as C
from data.inaoe import REPORTED
from lesions.build import CONDITIONS, RISES
from lesions.law import CONDITIONS as LAWS

RESULTS = Path('results/conditions.json')
WHOLE_FOOT = ['one_level', *(f'{reading}_whole_c' for reading in READINGS)]      # how warm a foot is: its level, above its own pattern, above the other foot


def by_rise(table, condition='pre_ulcer', **operating_point):
    free, feet, out = C.free_units(table), table[table.read == 'free'].foot.nunique(), {}
    for rise in RISES:
        lesions = C.lesion_reads(table, rise, condition=condition)
        out[f'{rise:g}'] = dict(reached=lesions.weight.sum() / feet, lesions=len(lesions), **C.overall_leads(free, lesions, **operating_point))
    return out


def whole_foot(table, condition):
    free, at_rise = C.free_units(table), {f'{rise:g}': C.lesion_reads(table, rise, condition=condition) for rise in RISES}
    return {rise: {reading: C.lead(free, lesions, f'{reading}_whole_c', ['one_level'], radius_cm=np.inf) for reading in READINGS} for rise, lesions in at_rise.items()}


def condition_readouts(directory, second_simulation, workers=6):
    table = C.tables(directory)
    table = table[table.dataset == 'INAOE']
    with Pool(workers) as pool:
        over = lambda conditions, readout: dict(zip(conditions, pool.map(readout, conditions, chunksize=1)))
        return C.plain(dict(by_condition=over(CONDITIONS, partial(by_rise, table)), on_the_foot=over(CONDITIONS, partial(by_rise, table, radius_cm=np.inf)),
                            whole_foot=over([name for name, law in LAWS.items() if 'whole_foot' in law], partial(whole_foot, table)),
                            whole_foot_sd_c=table[table.read == 'free'][WHOLE_FOOT].std().to_dict(), second_simulation=by_rise(C.tables(second_simulation))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=6)
    readouts = condition_readouts(REPORTED / 'test', REPORTED / 'second_simulation', parser.parse_args().workers)
    RESULTS.write_text(json.dumps(readouts, indent=1) + '\n')
    print('wrote', RESULTS)
