"""The comparison on the six conditions of lesions/law.py, five of which the model was not trained on, and on lesions made another
way, on INAOE.

  by_condition       at every rise, the share of the condition's lesions that reach it and both leads on them
  on_the_foot        the same when an alarm anywhere on the foot counts: an infection, osteomyelitis or a Charcot foot warms the foot
                     as a whole, and an alarm on the right foot is already of use
  second_simulation  both leads on the lesions of lesions/second_simulation.py, whose heat solution and shapes the model was not
                     trained on, at every rise

Writes results/conditions.json:
    uv run python -m comparison.conditions
"""
import json
from pathlib import Path

import numpy as np

from comparison import criteria as C
from data.inaoe import REPORTED
from lesions.build import CONDITIONS, RISES

RESULTS = Path('results/conditions.json')


def by_rise(table, condition='pre_ulcer', rises=RISES, **operating_point):
    free, feet, out = C.free_units(table), table[table.read == 'free'].foot.nunique(), {}
    for rise in rises:
        lesions = C.lesion_reads(table, rise, condition=condition)
        out[f'{rise:g}'] = dict(reached=lesions.weight.sum() / feet, lesions=len(lesions),
                                **{reading: C.lead(free, lesions, reading, rules, **operating_point) for reading, rules in C.RULES.items()})
    return out


def condition_readouts(directory, second_simulation):
    table = C.tables(directory)
    table = table[table.dataset == 'INAOE']
    return C.plain(dict(by_condition={condition: by_rise(table, condition) for condition in CONDITIONS},
                        on_the_foot={condition: by_rise(table, condition, radius_cm=np.inf) for condition in CONDITIONS},
                        second_simulation=by_rise(C.tables(second_simulation))))


if __name__ == '__main__':
    readouts = condition_readouts(REPORTED / 'test', REPORTED / 'second_simulation')
    RESULTS.write_text(json.dumps(readouts, indent=1) + '\n')
    print('wrote', RESULTS)
