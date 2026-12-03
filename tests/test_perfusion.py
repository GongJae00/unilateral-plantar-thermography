"""The perfusion rise a planted lesion's peak needs: the stored rows are the module's, and the warmed tissue takes up less heat the
more it is perfused."""
import numpy as np
import pandas as pd
import pytest

from lesions.build import RISE, stored_reads
from lesions.perfusion import LESION, PERFUSION_RISES, RISES, needed, skin_rises


def test_needed_perfusion_equals_the_stored_rows(reported):
    reads = stored_reads(reported / 'lesions')
    lesions = reads[(reads.read == 'lesion') & (reads.dataset == 'INAOE') & (reads.amplitude == RISE)].iloc[::400]
    stored = pd.read_csv(reported / 'lesions/perfusion.csv', dtype={'zone': str}).merge(lesions[LESION], on=LESION, how='right')
    for row, lesion in zip(stored.to_dict('records'), lesions.to_dict('records')):
        assert needed(lesion) == pytest.approx(row, rel=1e-9)


def test_rise_saturates_with_perfusion():
    first_order, rises = skin_rises(2.0, 3.0, 2.0, 0.0, 'forefoot', PERFUSION_RISES)
    per_perfusion = rises[:, 0] / PERFUSION_RISES
    assert (np.diff(per_perfusion) < 0).all() and (np.diff(rises[:, 0]) > 0).all()
    assert per_perfusion[0] < first_order[0] and per_perfusion[0] == pytest.approx(first_order[0], rel=0.03)
    assert rises.max() < 1      # no skin above arterial temperature
