"""The comparison on the six conditions of lesions/law.py, five of which the model was not trained on, and on lesions made another
way, on INAOE.

  by_condition       at every rise, the share of the condition's lesions that reach it and both leads on them
  on_the_foot        the same when an alarm anywhere on the foot counts: an infection, osteomyelitis or a Charcot foot warms the foot
                     as a whole, and an alarm on the right foot is already of use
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

from comparison import criteria as C
from data.inaoe import REPORTED
from lesions.build import CONDITIONS, RISES

RESULTS = Path('results/conditions.json')


def by_rise(table, condition='pre_ulcer', **operating_point):
    free, feet, out = C.free_units(table), table[table.read == 'free'].foot.nunique(), {}
    for rise in RISES:
        lesions = C.lesion_reads(table, rise, condition=condition)
        out[f'{rise:g}'] = dict(reached=lesions.weight.sum() / feet, lesions=len(lesions), **C.overall_leads(free, lesions, **operating_point))
    return out


def condition_readouts(directory, second_simulation, workers=6):
    table = C.tables(directory)
    table = table[table.dataset == 'INAOE']
    with Pool(workers) as pool:
        over_conditions = lambda **operating_point: dict(zip(CONDITIONS, pool.map(partial(by_rise, table, **operating_point), CONDITIONS, chunksize=1)))
        return C.plain(dict(by_condition=over_conditions(), on_the_foot=over_conditions(radius_cm=np.inf), second_simulation=by_rise(C.tables(second_simulation))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=6)
    readouts = condition_readouts(REPORTED / 'test', REPORTED / 'second_simulation', parser.parse_args().workers)
    RESULTS.write_text(json.dumps(readouts, indent=1) + '\n')
    print('wrote', RESULTS)
