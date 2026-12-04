"""comparison/territories.py: a cold part is COOLING_DEGC colder on average and nothing off the foot changes."""
import numpy as np
import pytest

from comparison import territories as T


@pytest.mark.parametrize('part', T.PARTS)
def test_each_part_is_two_degrees_colder_on_average(part, planted_foot):
    _, mask, _, cm = planted_foot
    row, col = np.indices(mask.shape)
    quarters = dict(MPA=(row < 80) & (col < 20), LPA=(row < 80) & (col >= 20), MCA=(row >= 80) & (col < 20), LCA=(row >= 80) & (col >= 20))
    foot = dict(mask=mask, cm=cm, territories={name: mask & cells for name, cells in quarters.items()})
    cold, change = np.any([foot['territories'][name] for name in T.PARTS[part]], 0), T.cold_part(part, foot)
    assert change[cold].mean() == pytest.approx(-T.COOLING_DEGC, abs=1e-5) and change.max() <= 0 and not change[~mask].any()
    assert change[cold].mean() < 4 * change[mask & ~cold].mean()
