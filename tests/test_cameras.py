"""The detectors' alarms on the other cameras' lesion-free captures, without and with the few-image threshold shift, equal
the stored run runs/explore_2026-11-30/one_foot_transfer_N300/one_foot_transfer.json. The run's JSON holds full-precision
floats, so every value is compared at 1e-9 (the same computation and rng stream give the same numbers); its
'malh12' keys are the CINVESTAV set, 'cinvestav' in comparison.cameras, and its 'within_0_22_0_42' is 'within_band'."""
import json

import pytest

from alarm import score as S
from comparison import cameras as K
from comparison import criteria as C


STORED = json.loads((S.RUNS / 'explore_2026-11-30/one_foot_transfer_N300/one_foot_transfer.json').read_text())
STORED = {key.replace('malh12', 'cinvestav'): value for key, value in STORED.items()}
STORED_NAMES = {'within_0_22_0_42': 'within_band'}
TOLERANCE = 1e-9


@pytest.fixture(scope='module')
def mine():
    return K.camera_alarms(C.tables(C.STOCK_TABLES, C.STOCK))


def values(record, prefix=()):
    if isinstance(record, dict):
        return {path: value for key, sub in record.items() for path, value in values(sub, prefix + (STORED_NAMES.get(key, key),)).items()}
    return {prefix: record}


def test_keys_are_the_stored_ones(mine):
    assert set(mine) == set(STORED) == {f'{camera} {outline}' for camera in ['IAC', 'cinvestav'] for outline in C.OUTLINES}
    assert set(values(mine)) == set(values(STORED))


def test_every_value_equals_the_stored_run(mine):
    stored, computed = values(STORED), values(mine)
    assert max(abs(computed[path] - stored[path]) for path in stored) <= TOLERANCE
