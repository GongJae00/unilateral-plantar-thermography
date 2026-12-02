"""The detectors' alarms on the other cameras' lesion-free captures, without and with the few-image threshold shift, equal
the stored run runs/explore_2026-11-30/one_foot_transfer_N300/one_foot_transfer.json. The run's JSON holds full-precision
floats, so every value is compared at 1e-9 (the same computation and rng stream give the same numbers); its
'malh12' keys are the CINVESTAV set, 'cinvestav' in comparison.cameras, and its 'within_0_22_0_42' is 'within_band'.
The intervals of the leads after the shift in results/cameras.json equal those of the run that first drew them,
runs/explore_2026-12-02/camera_band_bootstrap_N371/band_shares.csv (draw 0 the sample, 200 resamples of the people)."""
import json

import numpy as np
import pandas as pd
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


def test_leads_after_the_shift_equal_the_stored_resamples():
    record = json.loads(K.RESULTS.read_text())
    stored = pd.read_csv(S.RUNS / 'explore_2026-12-02/camera_band_bootstrap_N371/band_shares.csv')
    for (camera, outline), shares in stored.groupby(['camera', 'outline']):
        for reading, leads in record[f'{camera} {outline}']['within_band_leads'].items():
            for rule, lead in leads.items():
                difference = (shares[reading] - shares[rule]).to_numpy()
                expected = [difference[0], *np.percentile(difference[1:], [2.5, 97.5])]
                assert [lead['lead'], lead['low'], lead['high']] == pytest.approx(expected, abs=TOLERANCE)
