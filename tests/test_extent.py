"""The discs of comparison/extent.py: each centre is a cell of the reading region in its own rows, at distance zero, and
no cell of that region in those rows lies farther from the foot's outline."""
import numpy as np
from scipy import ndimage

from comparison import extent as E
from comparison.references import BANDS
from data.inaoe import load
from layer.cells import FROZEN_V2, reading_region


def test_disc_centres_lie_deepest_in_their_rows():
    pairs, scale = load(FROZEN_V2)
    mask, cm = pairs['mask'][0] & pairs['ref_mask'][0], scale[0]
    region = reading_region(mask)
    depth = ndimage.distance_transform_edt(np.pad(mask, 1), sampling=cm)[1:-1, 1:-1]
    for site, (centre, distance) in zip(E.SITES, E.disc_distances(region, mask, cm)):
        assert region[centre] and centre[0] in range(*BANDS[site].indices(len(mask))) and distance[centre] == 0
        assert depth[centre] == depth[BANDS[site]][region[BANDS[site]]].max()
        assert distance[centre[0] + 1, centre[1]] == cm[0] and distance[centre[0], centre[1] + 1] == cm[1]
