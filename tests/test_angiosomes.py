"""The angiosome estimators (detectors/angiosomes.py): on a made pair of feet each names the territory or the cell it should, at
the value worked out by hand, and every read of the first fold equals the reported scores."""
import numpy as np
import pandas as pd

from detectors import angiosomes as A
from layer.atlas import GRID
from layer.cells import inaoe_pairs, person_folds, reading_region
from lesions.build import main_reads, stored_reads


def test_warm_territory_and_hot_spot():
    """One territory 0.4 degC warmer than the other foot's and, in another, a spot of nine cells at 2 degC: the difference names the
    territory, since its mean outweighs the spot's share of the other's, and the hot spot estimator the spot."""
    rows, cols = np.indices(GRID)
    mask = np.ones(GRID, bool)
    front, medial = rows < GRID[0] // 2, cols < GRID[1] // 2
    angiosomes = np.stack([front & medial, front & ~medial, ~front & medial, ~front & ~medial])
    region, spot = reading_region(mask), np.zeros(GRID, bool)
    spot[90:93, 10:13] = True
    ref_temp = np.full(GRID, 30.0)
    temp = ref_temp + 0.4 * angiosomes[1] + 2 * spot
    cm = np.array([0.2, 0.2])
    offset = 0.4 * angiosomes[1].mean() + 2 * spot.mean()

    two_feet = A.territory_difference(temp, mask, ref_temp, mask, angiosomes, spot, cm)
    share = spot[angiosomes[2] & region].mean()
    np.testing.assert_allclose([two_feet['angiosome_two_foot_foot'], two_feet['angiosome_two_foot']], [0.4 - offset, 2 * share - offset])
    one_foot = A.above_territory(temp, mask, angiosomes, spot, cm)
    np.testing.assert_allclose([one_foot['angiosome_one_foot_foot'], one_foot['angiosome_one_foot']], 2 - 2 * share)
    assert two_feet['angiosome_two_foot_peak_cm'] > 5 > 0.3 > one_foot['angiosome_one_foot_peak_cm']


def test_first_fold_scores_equal_the_reported_scores(reported, assert_reported_scores):
    directory, folds, masks = reported / 'lesions', person_folds(), inaoe_pairs()[0]['angio']
    scores = pd.concat([A.foot_scores(directory, foot, rows, masks[foot]) for foot, rows in main_reads(stored_reads(directory)).items() if folds[foot] == 0])
    assert_reported_scores(scores, 'scores/angiosomes_scores.csv')
