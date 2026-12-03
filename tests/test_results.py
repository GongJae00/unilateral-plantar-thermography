"""Every record in results/ equals its module on the reported run, its floats to 1e-9, except internals.json, which takes its
module 18 minutes and is checked in tests/test_internals.py against located.json."""
import json
from pathlib import Path

import pytest

from comparison import alarm_rate, cameras, conditions, extent, located, mechanisms, perfusion, references, rivals, territories
from comparison import criteria as C
from data.inaoe import REPORTED

LESIONS, KINDS = REPORTED / 'lesions', REPORTED / 'kinds'
RECORDS = {'alarm_rate': alarm_rate.rule_alarm_rate,
           'alarm': lambda: C.operating_point(LESIONS),
           'located': lambda: located.located_readouts(LESIONS, KINDS),
           'cameras': lambda: cameras.camera_leads(C.tables(LESIONS)),
           'references': lambda: references.reference_residuals(LESIONS),
           'extent': lambda: extent.extent_readouts(LESIONS),
           'conditions': lambda: conditions.condition_readouts(LESIONS, REPORTED / 'conditions'),
           'perfusion': lambda: perfusion.perfusion_readouts(LESIONS),
           'territories': lambda: territories.territory_readouts(LESIONS),
           'mechanisms': lambda: mechanisms.mechanism_readouts(REPORTED / 'mechanisms'),
           'rivals': lambda: rivals.rival_readouts(LESIONS, REPORTED / 'scores', REPORTED / 'second_generator')}


def values(record, prefix=()):
    if isinstance(record, dict):
        return {path: value for key, sub in record.items() for path, value in values(sub, prefix + (key,)).items()}
    if isinstance(record, list):
        return {path: value for i, sub in enumerate(record) for path, value in values(sub, prefix + (i,)).items()}
    return {prefix: record}


@pytest.mark.parametrize('name', RECORDS)
def test_record_is_its_module_on_the_reported_run(name, reported, inaoe_thermograms):
    computed = values(json.loads(json.dumps(RECORDS[name]())))
    stored = values(json.loads(Path(f'results/{name}.json').read_text()))
    assert computed.keys() == stored.keys()
    for path, value in stored.items():
        assert computed[path] == (pytest.approx(value, abs=1e-9) if isinstance(value, float) else value), path
