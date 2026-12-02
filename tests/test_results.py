"""Each record in results/ equals its module run on the stored tables the README names, as the one net reads them in
its two modes: alarm.json is comparison.criteria on the lesion reads and the kinds, located.json comparison.located on
the same two, cameras.json, references.json and extent.json their modules on the lesion reads, conditions.json
comparison.conditions on the lesion reads and the conditions folder, mechanisms.json comparison.mechanisms on the
mechanism build, and rivals.json comparison.rivals on the rivals' scores and the second generator's tables. Each record was written by the same computation,
so its floats are compared at 1e-9 (NaN where a band of rows holds no foot)."""
import json
from pathlib import Path

import pytest

from alarm import score as S
from comparison import cameras, conditions, extent, located, mechanisms, references, rivals
from comparison import criteria as C

CONDITIONS = S.RUNS / 'explore_2026-12-02/conditions_N382'
MECHANISMS = S.RUNS / 'explore_2026-12-01/mechanism_lesions_N341'
RIVALS = S.RUNS / 'explore_2026-12-02/linear_one_net_N373/scores'
SECOND_GENERATOR = S.RUNS / 'explore_2026-12-02/second_generator_N360'
TOLERANCE = 1e-9
RECORDS = {'alarm': lambda: C.criteria(C.TABLES, C.KINDS_TABLES),
           'located': lambda: located.located_readouts(C.TABLES, C.KINDS_TABLES),
           'cameras': lambda: cameras.camera_readouts(C.tables(C.TABLES)),
           'references': lambda: references.reference_residuals(C.tables(C.TABLES), C.TABLES),
           'extent': lambda: extent.extent_readouts(C.TABLES),
           'conditions': lambda: conditions.conditions(C.TABLES, CONDITIONS),
           'mechanisms': lambda: mechanisms.mechanism_readouts(MECHANISMS),
           'rivals': lambda: rivals.rival_readouts(RIVALS, SECOND_GENERATOR)}


def values(record, prefix=()):
    if isinstance(record, dict):
        return {path: value for key, sub in record.items() for path, value in values(sub, prefix + (key,)).items()}
    if isinstance(record, list):
        return {path: value for i, sub in enumerate(record) for path, value in values(sub, prefix + (i,)).items()}
    return {prefix: record}


@pytest.mark.parametrize('name', RECORDS)
def test_record_is_its_module_on_the_stored_tables(name):
    computed = values(json.loads(json.dumps(RECORDS[name]())))
    stored = values(json.loads(Path(f'results/{name}.json').read_text()))
    assert computed.keys() == stored.keys()
    for path, value in stored.items():
        assert computed[path] == (pytest.approx(value, abs=TOLERANCE, nan_ok=True) if isinstance(value, float) else value), path
