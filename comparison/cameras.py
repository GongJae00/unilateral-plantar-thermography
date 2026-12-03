"""The comparison on two cameras the model was not trained on, IAC-TecMed and CINVESTAV, with the weights unchanged. The
lesions are the focal law's at RISE, planted on one foot of each capture (lesions/build.py), and the credit and the
intervals are comparison.criteria's, over people, or CINVESTAV's sessions.

  own_thresholds     every detector set on the camera's own lesion-free captures at the alarm rate: comparison.criteria.leads
  inaoe_thresholds   the thresholds INAOE's people set, for a camera with no capture of its own yet: what the model and the rule
                     that locates the most of the lesions locate, the lead's interval with the thresholds fixed and that rule
                     chosen again on each resample, and the share of the camera's lesion-free captures each alarms on
  lesion_free_alarm  the model's share of the lesion-free captures at INAOE's thresholds, on the consensus and on the
                     visible-image ('given') outline

Writes results/cameras.json:
    uv run python -m comparison.cameras
"""
import json
from pathlib import Path

import numpy as np

from alarm.net import READINGS
from comparison import criteria as C
from data.inaoe import REPORTED

RESULTS = Path('results/cameras.json')
CAMERAS = ['IAC', 'CINVESTAV']
OUTLINES = ['consensus', 'given']


def leads_at(thresholds, free, lesions):
    """{reading: the model against the best of its rules at fixed thresholds}, with the alarm rate of both on free."""
    found = {d: C.located(lesions, t) for d, t in thresholds.items()}
    draws = [weights for _, weights in C.resamples(free, lesions)]
    out = {}
    for reading, rules in C.RULES.items():
        def against_best(weights):
            sensitivity = {d: (found[d] * weights).sum() / weights.sum() for d in (reading, *rules)}
            best = max(rules, key=sensitivity.get)
            return sensitivity[reading], sensitivity[best], best

        model, rule, name = against_best(np.ones(len(lesions)))
        gaps = [m - b for m, b, _ in map(against_best, draws)]
        out[reading] = dict(method=model, best=rule, rule=name, gap=model - rule, low=np.percentile(gaps, 2.5), high=np.percentile(gaps, 97.5),
                            method_alarm=C.fires(free, thresholds[reading]).mean(), best_alarm=C.fires(free, thresholds[name]).mean())
    return out


def camera_leads(table):
    inaoe = C.free_units(table, 'INAOE')
    inaoe_thresholds = {d: C.detector_thresholds(inaoe, d) for d in C.DETECTORS}
    out = {}
    for camera in CAMERAS:
        units = {outline: C.free_units(table, camera, outline) for outline in OUTLINES}
        free, lesions = units['consensus'], C.lesion_reads(table, dataset=camera)
        own_thresholds = {d: C.detector_thresholds(free, d) for d in C.DETECTORS}
        own = {reading: groups['all'] for reading, groups in C.leads(free, lesions, C.everyone(lesions)).items()}
        for reading, lead in own.items():
            lead |= dict(method_alarm=C.fires(free, own_thresholds[reading]).mean(), best_alarm=C.fires(free, own_thresholds[lead['rule']]).mean())
        out[camera] = dict(captures=len(free), people=free.person.nunique(), lesions=len(lesions),
                           own_thresholds=own,
                           inaoe_thresholds=leads_at(inaoe_thresholds, free, lesions),
                           lesion_free_alarm={outline: {reading: C.fires(of_outline, inaoe_thresholds[reading]).mean() for reading in READINGS}
                                              for outline, of_outline in units.items()})
    return C.plain(out)


if __name__ == '__main__':
    RESULTS.write_text(json.dumps(camera_leads(C.tables(REPORTED / 'lesions')), indent=1) + '\n')
    print('wrote', RESULTS)
