"""The comparison on two cameras the model was not trained on, IAC-TecMed and CINVESTAV, with the weights unchanged. The
pre-ulcerative lesions at RISE are planted on one foot of each capture (lesions/build.py), and the credit and the intervals are
comparison.criteria's, over people, or CINVESTAV's sessions.

  own_thresholds     every detector set on the camera's own lesion-free captures at the alarm rate
  inaoe_thresholds   the thresholds INAOE's people set, for a camera with no capture of its own yet: what the model and the rule
                     that locates the most of the lesions locate, the lead's interval with the thresholds fixed and that rule
                     chosen again on each resample, and the share of the camera's lesion-free captures each alarms on

Writes results/cameras.json:
    uv run python -m comparison.cameras
"""
import json
from pathlib import Path

from comparison import criteria as C
from data.inaoe import REPORTED

RESULTS = Path('results/cameras.json')
CAMERAS = ['IAC', 'CINVESTAV']


def with_alarm_rates(leads, thresholds, free):
    """The leads with the share of the lesion-free units that the model and the best rule alarm on."""
    alarm_rate = lambda detector: C.fires(free, thresholds[detector]).mean()
    return {reading: lead | dict(method_alarm=alarm_rate(reading), best_alarm=alarm_rate(lead['rule'])) for reading, lead in leads.items()}


def camera_lead(inaoe_thresholds, free, lesions):
    """What the two sets of thresholds locate on one camera, and what they alarm on."""
    return dict(captures=len(free), people=free.person.nunique(), lesions=len(lesions),
                own_thresholds=with_alarm_rates(C.overall_leads(free, lesions), C.all_thresholds(free), free),
                inaoe_thresholds=with_alarm_rates(C.overall_leads(free, lesions, thresholds=inaoe_thresholds), inaoe_thresholds, free))


def camera_readouts(table):
    thresholds = C.all_thresholds(C.free_units(table))
    return C.plain({camera: camera_lead(thresholds, C.free_units(table, camera), C.lesion_reads(table, dataset=camera)) for camera in CAMERAS})


if __name__ == '__main__':
    RESULTS.write_text(json.dumps(camera_readouts(C.tables(REPORTED / 'test')), indent=1) + '\n')
    print('wrote', RESULTS)
