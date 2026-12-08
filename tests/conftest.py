import numpy as np
import pandas as pd
import pytest
import torch

from comparison import criteria as C
from data.layer.atlas import GRID
from data.sets.external import CINVESTAV, IAC
from data.sets.inaoe import INAOE_FEET, REPORTED

torch.set_num_threads(1)      # a worker forked from a process whose torch holds more threads can wait on them forever


@pytest.fixture(scope='session')
def reported():
    """The folder of the run the paper reports. A test that reads it, or a fixture below, is skipped where it is not there."""
    if not REPORTED.exists():
        pytest.skip(f'needs the reported run in {REPORTED}')
    return REPORTED


@pytest.fixture(scope='session')
def inaoe_thermograms():
    if not INAOE_FEET.exists():
        pytest.skip("needs INAOE's thermograms in runs/datasets")
    return INAOE_FEET


@pytest.fixture(scope='session')
def other_cameras(reported):
    if not (IAC.exists() and CINVESTAV.exists()):
        pytest.skip("needs the other cameras' thermograms in runs/datasets")


@pytest.fixture(scope='session')
def lesion_table(reported):
    return C.tables(reported / 'test')


@pytest.fixture
def assert_reported_scores(reported):
    """Checks a detector's scores of some reads, column by column, against the same reads in a file of the reported run."""
    def check(scores, file, rtol=0, atol=1e-9):
        scores = scores.set_index(C.KEY)
        stored = pd.read_csv(reported / file).set_index(C.KEY).loc[scores.index]
        assert len(scores) and set(scores) == set(stored)
        for column in scores:
            np.testing.assert_allclose(scores[column].to_numpy(float), stored[column].to_numpy(float), rtol=rtol, atol=atol, equal_nan=True, err_msg=column)
    return check


@pytest.fixture
def torch_threads(request):
    """torch on one thread, or on the test's parameter, for float32 sums that are pinned at that thread count; restored after it."""
    threads = torch.get_num_threads()
    torch.set_num_threads(getattr(request, 'param', 1))
    yield
    torch.set_num_threads(threads)


@pytest.fixture
def planted_foot():
    """A rectangular foot at 28 degC with one hot cell of 30 degC at (60, 24), three lesion zones of 3 x 3 cells around it
    (5 cm to its side, 1 cm below it without it, and centered on it), and its cell size in cm (row, column), unequal so
    that swapped axes show."""
    mask = np.zeros(GRID, bool)
    mask[5:123, 5:43] = True
    temp = np.where(mask, 28.0, 0.0)
    temp[60, 24] = 30.0
    zones = {}
    for name, (row, col) in dict(far=(60, 34), near=(64, 24), on=(60, 24)).items():
        zones[name] = np.zeros(GRID, bool)
        zones[name][row - 1:row + 2, col - 1:col + 2] = True
    return temp, mask, zones, np.array([0.25, 0.5])
