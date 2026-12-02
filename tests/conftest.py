"""Fixtures that keep one test module's process state out of the others."""
import pytest
import torch

from comparison import criteria as C


@pytest.fixture
def one_thread():
    """torch on one thread for a test whose float32 sums are pinned at that thread count, restored after it."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.fixture(scope='module')
def restored_criteria():
    """comparison.criteria's detector registry (SPLIT, TOE_SHARE) as it was before the module registered its rivals."""
    split, toe_share = dict(C.SPLIT), dict(C.TOE_SHARE)
    yield
    for registry, before in [(C.SPLIT, split), (C.TOE_SHARE, toe_share)]:
        registry.clear()
        registry.update(before)

