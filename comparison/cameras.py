"""The comparison on two cameras the model was not trained on, IAC-TecMed and CINVESTAV, with the weights unchanged. The
lesions are the focal law's at RISE, planted on one foot of each capture (lesions/build.py), and the credit and the
intervals are comparison.criteria's, over people, or CINVESTAV's sessions.

  own_thresholds     every detector set on the camera's own lesion-free captures at the alarm rate: comparison.criteria.leads
  inaoe_thresholds   the thresholds INAOE's people set, for a camera with no capture of its own yet: what the model and the rule
                     that locates the most of the lesions locate, the lead's interval with the thresholds fixed and that rule
                     chosen again on each resample, and the share of the camera's lesion-free captures each alarms on

  as_people          the intervals of CINVESTAV's leads at INAOE's thresholds with CINVESTAV_PEOPLE sessions drawn instead of all of
                     them. Its release names no person, so a person can stand in more than one session, and a review counts
                     CINVESTAV_PEOPLE people in the release's 108 captures, the most that the sessions read here can come from

Writes results/cameras.json:
    uv run python -m comparison.cameras
"""
import json
from pathlib import Path

import numpy as np

from comparison import criteria as C
from data.inaoe import REPORTED

RESULTS = Path('results/cameras.json')
CAMERAS = ['IAC', 'CINVESTAV']
CINVESTAV_PEOPLE = 17       # Teixeira et al. 2026, doi:10.1177/19322968261432639


def leads_at(thresholds, free, lesions, people=None):
    """{reading: the model against the best of its rules at fixed thresholds}, with the alarm rate of both on free."""
    found = {d: C.located(lesions, t) for d, t in thresholds.items()}
    draws = [weights for _, weights in C.resamples(free, lesions, people)]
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
        free, lesions = C.free_units(table, camera), C.lesion_reads(table, dataset=camera)
        own_thresholds = {d: C.detector_thresholds(free, d) for d in C.DETECTORS}
        own = {reading: groups['all'] for reading, groups in C.leads(free, lesions, C.everyone(lesions)).items()}
        for reading, lead in own.items():
            lead |= dict(method_alarm=C.fires(free, own_thresholds[reading]).mean(), best_alarm=C.fires(free, own_thresholds[lead['rule']]).mean())
        out[camera] = dict(captures=len(free), people=free.person.nunique(), lesions=len(lesions),
                           own_thresholds=own, inaoe_thresholds=leads_at(inaoe_thresholds, free, lesions))
        if camera == 'CINVESTAV':
            fewer = leads_at(inaoe_thresholds, free, lesions, CINVESTAV_PEOPLE)
            out[camera]['as_people'] = dict(drawn=CINVESTAV_PEOPLE) | {reading: dict(low=lead['low'], high=lead['high']) for reading, lead in fewer.items()}
    return C.plain(out)


if __name__ == '__main__':
    RESULTS.write_text(json.dumps(camera_leads(C.tables(REPORTED / 'lesions')), indent=1) + '\n')
    print('wrote', RESULTS)
