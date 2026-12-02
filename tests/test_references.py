"""What each reference predicts of a lesion-free foot equals the stored run
runs/explore_2026-11-30/other_foot_surrogate_N301/other_foot_surrogate.json: every median and quartile of the residual
RMS and largest warm residual (overall and by band of rows), the share of feet the other foot predicts better than the
population, and the number of feet. The record holds full-precision floats, so values are compared at 1e-9; the 'no
reference' flat foot also leaves the toes band of some feet empty, which the stored run reads as NaN. The record's key
'<reference> warmest' is '<reference> largest warm residual' in comparison.references, and its 'other foot differs by
2.2 degC' is 'deviations differ from the other foot by 2.2 degC', which says what both compute."""
import json

import pytest

from alarm import score as S
from comparison import criteria as C
from comparison import references as R


STORED = json.loads((S.RUNS / 'explore_2026-11-30/other_foot_surrogate_N301/other_foot_surrogate.json').read_text())
STORED = {key.replace(' warmest', ' largest warm residual').replace('other foot differs by', 'deviations differ from the other foot by'): value
          for key, value in STORED.items()}
TOLERANCE = 1e-9


@pytest.fixture(scope='module')
def mine():
    return R.reference_residuals(C.tables(C.STOCK_TABLES, C.STOCK), C.STOCK_TABLES)


def test_keys_are_the_stored_ones(mine):
    assert list(mine) == list(STORED)
    assert mine['feet'] == 244


def test_every_value_equals_the_stored_run(mine):
    for key, stored in STORED.items():
        for name, value in (stored.items() if isinstance(stored, dict) else [(None, stored)]):
            computed = mine[key][name] if name else mine[key]
            assert computed == pytest.approx(value, abs=TOLERANCE, nan_ok=True), (key, name)
