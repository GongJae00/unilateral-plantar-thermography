"""comparison/performance/territories.py: the cooled territories are COOLING_DEGC colder on average and nothing off the foot changes."""
import numpy as np
import pytest

from comparison.performance import territories as T


@pytest.mark.parametrize('case', [case for case, names in T.CASES.items() if names])
def test_the_territories_are_two_degrees_colder_on_average(planted_foot, case):
    _, mask, _, cm = planted_foot
    row, col = np.indices(mask.shape)
    quarters = dict(MPA=(row < 80) & (col < 20), LPA=(row < 80) & (col >= 20), MCA=(row >= 80) & (col < 20), LCA=(row >= 80) & (col >= 20))
    foot = dict(mask=mask, cm=cm, territories={name: mask & cells for name, cells in quarters.items()})
    names = T.CASES[case]
    cold, change = np.any([foot['territories'][name] for name in names], 0), T.cooling(foot, names)
    assert change[cold].mean() == pytest.approx(-T.COOLING_DEGC, abs=1e-5) and change.max() <= 0 and not change[~mask].any()
    assert change[cold].mean() < 4 * change[mask & ~cold].mean()
