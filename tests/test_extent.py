import numpy as np
from scipy import ndimage

from comparison import extent as E
from comparison.references import BANDS
from layer.cells import reading_region


def test_disc_centers_lie_deepest_in_their_rows(planted_foot):
    """Each center is a cell of the reading region in its own rows, at distance zero, and no cell of that region in those
    rows lies farther from the foot's outline."""
    _, mask, _, cm = planted_foot
    mask = ndimage.binary_opening(mask, iterations=4)       # rounded corners
    region = reading_region(mask)
    depth = ndimage.distance_transform_edt(np.pad(mask, 1), sampling=cm)[1:-1, 1:-1]
    for site, (center, distance) in zip(E.SITES, E.disc_distances(region, mask, cm)):
        assert region[center] and center[0] in range(*BANDS[site].indices(len(mask))) and distance[center] == 0
        assert depth[center] == depth[BANDS[site]][region[BANDS[site]]].max()
        assert distance[center[0] + 1, center[1]] == cm[0] and distance[center[0], center[1] + 1] == cm[1]
