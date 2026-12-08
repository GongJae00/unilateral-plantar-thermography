"""The comparison on two cameras the model was not trained on, IAC-TecMed and CINVESTAV, with the weights unchanged. The
pre-ulcerative lesions at RISE are planted on one foot of each capture (lesions/planting/build.py), and the credit and the intervals are
comparison.criteria's, over people, or CINVESTAV's sessions.

  own_thresholds     every detector set on the camera's own lesion-free captures at the alarm rate
  inaoe_thresholds   the thresholds INAOE's people set, for a camera with no capture of its own yet: what the model and the rule
                     that locates the most of the lesions locate, the lead's interval with the thresholds fixed and that rule
                     chosen again on each resample, and the share of the camera's lesion-free captures each alarms on. They leave out
                     the one-foot alarm of the whole foot, which reads a foot's level, since a camera and its room shift that level

  one_foot_against_two_foot_rules   the model with one foot against the best of the rules that read both, at the camera's own thresholds
  whole_foot         for the conditions that warm the foot as a whole, the lesions build whole_foot, at every rise and the camera's own
                     thresholds: how often the foot alarms at all (on_the_foot) and how often it does by how warm it is alone (alone), as
                     comparison/performance/conditions.py reads INAOE

Writes results/cameras.json:
    uv run python -m comparison.generalization.cameras [--workers 6]
"""
import argparse
import json
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from comparison import criteria as C
from comparison.performance.conditions import by_rise, whole_foot
from data.sets.inaoe import REPORTED
from lesions.planting.build import WHOLE_FOOT_CONDITIONS

RESULTS = Path('results/cameras.json')
CAMERAS = ['IAC', 'CINVESTAV']


def inaoe_thresholds(table):
    """The thresholds that INAOE's people set, for another camera: the one-foot output's alone takes the whole alarm rate."""
    free = C.free_units(table)
    return C.all_thresholds(free) | dict(one_foot=dict(one_foot=C.value_at_rank(free.one_foot, round(C.ALARM_RATE * len(free)))))


def with_alarm_rates(leads, thresholds, free):
    """The leads with the share of the lesion-free units that the model and the best rule alarm on."""
    alarm_rate = lambda detector: C.fires(free, thresholds[detector]).mean()
    return {reading: lead | dict(method_alarm=alarm_rate(reading), best_alarm=alarm_rate(lead['rule'])) for reading, lead in leads.items()}


def camera_lead(thresholds, free, lesions):
    """What INAOE's thresholds and the camera's own locate on one camera, and what they alarm on."""
    return dict(captures=len(free), people=free.person.nunique(), lesions=len(lesions),
                own_thresholds=with_alarm_rates(C.overall_leads(free, lesions), C.all_thresholds(free), free),
                inaoe_thresholds=with_alarm_rates(C.overall_leads(free, lesions, thresholds=thresholds), thresholds, free))


def warm_foot(table, camera, condition):
    return dict(on_the_foot=by_rise(table, condition, camera, radius_cm=np.inf), alone=whole_foot(table, condition, camera))


def camera_readouts(directory, warm_feet, workers=6):
    table = C.tables(directory)
    thresholds = inaoe_thresholds(table)
    cases = list(product([C.tables(warm_feet)], CAMERAS, WHOLE_FOOT_CONDITIONS))
    with Pool(workers) as pool:
        warm = dict(zip([case[1:] for case in cases], pool.starmap(warm_foot, cases, chunksize=1)))
    units = {camera: (C.free_units(table, camera), C.lesion_reads(table, dataset=camera)) for camera in CAMERAS}
    return C.plain({camera: camera_lead(thresholds, *units[camera])
                    | dict(one_foot_against_two_foot_rules=C.lead(*units[camera], 'one_foot', C.RULES['two_foot']),
                           whole_foot={condition: warm[camera, condition] for condition in WHOLE_FOOT_CONDITIONS}) for camera in CAMERAS})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=6)
    readouts = camera_readouts(REPORTED / 'test', REPORTED / 'whole_foot', parser.parse_args().workers)
    RESULTS.write_text(json.dumps(readouts, indent=1) + '\n')
    print('wrote', RESULTS)
