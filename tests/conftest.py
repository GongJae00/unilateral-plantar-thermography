import numpy as np
import pytest
import torch

from data.inaoe import GRID, REPORTED


@pytest.fixture(scope='session')
def reported():
    """The folder of the run the paper reports. A test that reads it is skipped where it is not there."""
    if not REPORTED.exists():
        pytest.skip('needs the reported run in runs/reported')
    return REPORTED


@pytest.fixture
def one_thread():
    """torch on one thread for a test whose float32 sums are pinned at that thread count, restored after it."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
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
