"""The atlas frame of one foot: INAOE's mean sole outline fitted to the foot's outline by position, angle, length and
width, so that 128 x 48 cells in atlas coordinates land on the same anatomy for every foot, camera and side.

Atlas coordinates run from the toe tip (u = 0) to the heel (u = 1) and from the medial edge (v = 0) to the lateral
edge (v = 1); every foot is read with left-foot geometry, the right foot mirrored first. The fit minimizes the
truncated chamfer distance between the two outlines: every point of either is pulled toward the nearest of the other, so that
the atlas neither reaches past the foot nor leaves a part of it out, and a point farther than TRUNCATE_MM stops pulling,
so a leak at the ankle, a cut toe or a ragged edge leaves the frame in place.

data/layer/atlas_outline.npy holds the mean sole outline, in atlas coordinates. It is written from INAOE's 334 feet by
    uv run python -m data.layer.atlas
"""
from pathlib import Path

import numpy as np
from scipy import ndimage, optimize
from scipy.spatial.distance import cdist
from skimage.measure import find_contours

from data.sets.inaoe import load_foot, subjects

GRID = (128, 48)    # the cells: rows along the foot from the toes, columns across it from the medial edge
ATLAS_OUTLINE = Path('data/layer/atlas_outline.npy')
TRUNCATE_MM = 10.0   # a distance beyond this stops pulling the fit: a leak or a cut toe is not foot shape
# Empty margin (px) around the outline for the fit. An atlas point beyond the image reads the nearest border pixel, which on
# an image cropped to the foot is an outline pixel, so without the margin an atlas larger than the image would cost nothing.
FIT_PAD = 64


def oriented_box(mask):
    """The outline's box along its principal axes: corner (toe tip, medial edge), unit vectors toward the heel and
    toward the lateral side, length and width in px. It is the frame in which the atlas is averaged and the fit's start."""
    rows, cols = np.where(mask)
    center = np.array([rows.mean(), cols.mean()])
    _, vectors = np.linalg.eigh(np.cov(np.stack([rows, cols])))
    heel = vectors[:, 1] * np.sign(vectors[0, 1])                       # toes are at the top rows
    lateral = np.array([-heel[1], heel[0]])
    lateral *= np.sign(lateral[1])                                      # medial edge at low columns
    points = np.stack([rows, cols], 1)
    along, across = (points - center) @ heel, (points - center) @ lateral
    return center + along.min() * heel + across.min() * lateral, heel, lateral, np.ptp(along), np.ptp(across)


def mean_sole_outline(masks):
    """The 0.5 contour of the mean of the given masks, each sampled on its oriented box, in atlas coordinates."""
    u, v = np.meshgrid(np.linspace(0, 1, 128), np.linspace(0, 1, 48), indexing='ij')
    grid = np.stack([u.ravel(), v.ravel()], 1)
    mean = np.zeros(u.shape)
    for mask in masks:
        origin, heel, lateral, length, width = oriented_box(mask)
        basis = np.stack([length * heel, width * lateral])
        mean += ndimage.map_coordinates(mask.astype(float), (origin + grid @ basis).T, order=1).reshape(u.shape)
    contour = max(find_contours(np.pad(mean / len(masks), 1), 0.5), key=len) - 1     # padded: the sole touches the box
    return contour[::3] / np.array([127, 47])


def atlas_frame(mask, atlas, fit_pixel_mm):
    """Origin and basis of the atlas fitted to the outline: atlas point p lands at origin + p @ basis. The fit moves the
    oriented box by a shift, a rotation, and a log-scale of length and of width (Powell, from the box itself).
    fit_pixel_mm converts TRUNCATE_MM to pixels."""
    mask = ndimage.binary_fill_holes(mask)        # a hole that the outline leaves between toes is not foot shape
    origin, heel, _, length, width = oriented_box(mask)
    edge = mask ^ ndimage.binary_erosion(mask)
    to_edge, edge = ndimage.distance_transform_edt(~edge), np.argwhere(edge)
    cap = TRUNCATE_MM / fit_pixel_mm
    angle0 = np.arctan2(heel[1], heel[0])

    def basis(x):
        angle = angle0 + x[2]
        toward_heel = np.array([np.cos(angle), np.sin(angle)])
        toward_lateral = np.array([-toward_heel[1], toward_heel[0]]) * np.sign(np.cos(angle))
        return np.stack([length * np.exp(x[3]) * toward_heel, width * np.exp(x[4]) * toward_lateral])

    def cost(x):
        outline = origin + x[:2] + atlas @ basis(x)
        of_atlas = ndimage.map_coordinates(to_edge, outline.T, order=1, mode='nearest')
        of_foot = cdist(edge, outline).min(1)
        return sum((np.minimum(d, cap) ** 2).mean() for d in (of_atlas, of_foot))

    best = optimize.minimize(cost, np.zeros(5), method='Powell', options=dict(xtol=1e-3, ftol=1e-4))
    return origin + best.x[:2], basis(best.x)


def cell_points(outline, fit_pixel_mm):
    """Image coordinates of the centers of the GRID atlas cells of one foot outline, and the fitted basis."""
    origin, basis = atlas_frame(np.pad(outline, FIT_PAD), np.load(ATLAS_OUTLINE), fit_pixel_mm)
    origin = origin - FIT_PAD
    u, v = np.meshgrid((np.arange(GRID[0]) + 0.5) / GRID[0], (np.arange(GRID[1]) + 0.5) / GRID[1], indexing='ij')
    return origin + np.stack([u.ravel(), v.ravel()], 1) @ basis, basis


def cells_origin(cells):
    """The image point at which atlas coordinates (0, 0) land: the outer corner of the first of a foot's cell_points."""
    points, basis = cells
    return points[0] - np.array([0.5 / GRID[0], 0.5 / GRID[1]]) @ basis


def inaoe_outlines():
    """INAOE's given outlines (temperature above zero), both feet of every subject, the right foot mirrored."""
    return [load_foot(subject, side)[0] > 0 for subject in subjects() for side in 'LR']


if __name__ == '__main__':
    np.save(ATLAS_OUTLINE, mean_sole_outline(inaoe_outlines()))
