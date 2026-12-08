"""Every record in results/ equals its module on the reported run, its floats to 1e-9, except internals.json, which takes its
module 18 minutes and is checked in tests/test_internals.py against located.json."""
import json
from pathlib import Path

import pytest

from comparison import alarm_rate
from comparison import criteria as C
from comparison.generalization import cameras, standup
from comparison.interpretability import references
from comparison.performance import conditions, located, mirrored_warmth, rivals, territories
from data.sets.inaoe import REPORTED

TEST, SECOND_SIMULATION = REPORTED / 'test', REPORTED / 'second_simulation'
RECORDS = {'alarm_rate': alarm_rate.rule_alarm_rate,
           'alarm': lambda: C.operating_point(TEST),
           'located': lambda: located.located_readouts(TEST),
           'cameras': lambda: cameras.camera_readouts(TEST, REPORTED / 'whole_foot'),
           'standup': lambda: standup.standup_readouts(C.tables(TEST), C.tables(REPORTED / 'standup')),
           'references': lambda: references.reference_readouts(TEST, REPORTED / 'standup'),
           'conditions': lambda: conditions.condition_readouts(TEST, SECOND_SIMULATION),
           'mirrored_warmth': lambda: mirrored_warmth.mirrored_readouts(TEST, REPORTED / 'mirrored_warmth'),
           'territories': lambda: territories.territory_readouts(TEST),
           'rivals': lambda: rivals.rival_readouts(TEST, SECOND_SIMULATION)}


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
