"""comparison/territories.py: the cold parts, the contrast, and the alarm rates of the territory that comparison/altered_feet.py cools
with its own stored build."""
import json

import numpy as np
import pytest

from comparison import altered_feet, territories as T


def foot(planted_foot):
    _, mask, _, cm = planted_foot
    heel = mask.copy()
    heel[:80], heel[:, :20] = False, False
    medial, lateral = mask & (np.indices(T.GRID)[1] < 20), mask & ~heel & (np.indices(T.GRID)[1] >= 20)
    return dict(mask=mask, cm=cm, territories=dict(LCA=heel, MPA=medial, LPA=lateral, PT=mask & ~heel))


def test_each_part_is_two_degrees_colder_on_average(planted_foot):
    feet = foot(planted_foot)
    front = feet['mask'] & (np.indices(T.GRID)[0] < T.FRONT * T.GRID[0])
    cooled = {'plantar arteries': feet['mask'] & ~feet['territories']['LCA'], 'PT': feet['territories']['PT'],
              'lateral heel': feet['territories']['LCA'], 'front': front, 'toward the toes': feet['mask']}
    for part, cells in cooled.items():
        change = T.cold_part(part, feet)
        assert change[cells].mean() == pytest.approx(-T.COOLING_DEGC, abs=1e-5) and change.max() <= 0 and not change[~feet['mask']].any()


def test_a_spot_hardly_moves_a_contrast_that_a_cooled_territory_moves_whole():
    region, territory = np.ones(T.GRID, bool), np.zeros(T.GRID, bool)
    territory[:, :24] = True
    temp = np.random.default_rng(0).normal(30, 0.3, T.GRID)
    spot, cooled = temp.copy(), temp - 2 * territory
    spot[60:70, 8:14] += 4
    before = T.contrast(temp, territory, region)
    assert abs(T.contrast(spot, territory, region) - before) < 0.05
    assert T.contrast(cooled, territory, region) == pytest.approx(before - 2)


def test_alarm_rates_equal_those_of_the_cooled_builds():
    alarms, cooled = (json.loads(path.read_text()) for path in (T.RESULTS, altered_feet.RESULTS))
    for reading, cases in alarms['alarms'].items():
        for sides in T.COOLINGS:
            rate = cooled['cooled territory'][sides]['alarm_rate'][reading]
            assert cases['uncooled']['people'] == pytest.approx(rate['reported']) and cases[f'PT, {sides}']['people'] == pytest.approx(rate['cooled'])
