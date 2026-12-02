"""The builds of lesions/conditions.py, derived again from the reported lesions build for three people, equal the reported
ones: every row and every cache array with its dtype. The cooled territory's mean cooling is pinned on a planted foot."""
import numpy as np
import pandas as pd
import pytest

from lesions import conditions as L

PEOPLE = ['DM004_M', 'DM076_M', 'DM101_F']
BUILDS = ['mirror_0.5', 'mirror_1', 'cut_hallux', 'cut_toes', 'flat_other_foot', 'cooled_one_foot', 'cooled_both_feet']
read_rows = lambda folder: pd.read_csv(folder / 'rows.csv', dtype=str, keep_default_na=False)


@pytest.fixture(scope='module')
def rebuilt(reported, tmp_path_factory):
    source, out = tmp_path_factory.mktemp('source'), tmp_path_factory.mktemp('conditions')
    rows = read_rows(reported / 'lesions')
    rows[rows.unit.isin(PEOPLE)].to_csv(source / 'rows.csv', index=False)
    (source / 'cache').symlink_to((reported / 'lesions/cache').resolve())
    L.condition_builds(source, out)
    return out


@pytest.mark.parametrize('build', BUILDS)
def test_builds_equal_the_reported_ones(build, rebuilt, reported):
    rows, stored = read_rows(rebuilt / build), read_rows(reported / 'conditions' / build)
    assert rows.equals(stored[stored.unit.isin(PEOPLE)].reset_index(drop=True)) and rows.foot.nunique() == 2 * len(PEOPLE)
    for foot in rows.foot.unique():
        mine, theirs = (dict(np.load(folder / 'cache' / f'INAOE_{int(foot):03d}.npz')) for folder in (rebuilt / build, reported / 'conditions' / build))
        assert mine.keys() == theirs.keys()
        for key in theirs:
            assert mine[key].dtype == theirs[key].dtype and np.array_equal(mine[key], theirs[key]), (foot, key)


def test_cooled_territory_is_cooled_by_two_degrees_on_average(planted_foot):
    _, mask, _, cm = planted_foot
    territory = mask.copy()
    territory[100:, 24:] = False
    field = L.cooling_field(mask, territory, cm)
    assert field[territory].mean() == pytest.approx(-L.COOLING_DEGC, abs=1e-5)
    assert not field[~mask].any() and field.max() <= 0 and field[120, 40] > field[60, 24]
