"""The atlas frame of one foot: INAOE's mean sole outline fitted to the foot's outline by position, angle, length and
width, so that 128 x 48 cells in atlas coordinates land on the same anatomy for every foot, camera and side.

Atlas coordinates run from the toe tip (u = 0) to the heel (u = 1) and from the medial edge (v = 0) to the lateral
edge (v = 1); every foot is read with left-foot geometry, the right foot mirrored first. The fit minimizes a
truncated chamfer cost: every atlas outline point is pulled toward the nearest outline pixel, and a point farther
than TRUNCATE_MM stops pulling, so a leak at the ankle, a cut toe or a ragged edge leaves the frame in place (N131).

    PYTHONPATH=. uv run python layer/atlas.py --out <npy>      # rebuild the mean sole outline from INAOE's 334 feet
"""
import argparse
import os
from pathlib import Path

import numpy as np
from scipy import ndimage, optimize
from skimage.measure import find_contours

from data.inaoe import GRID, INAOE, load_foot

INAOE_FEET = INAOE / 'extracted/ThermoDataBase'
# The mean sole outline as frozen with layer v2, sha256 pinned in the same folder (protocol addendum 7)
ATLAS_OUTLINE = Path(os.environ['RESEARCH_DATA_ROOT']) / 'experiments/plantar-thermal-reference/N151_layer_v2/inaoe_atlas_outline.npy'
TRUNCATE_MM = 6.0   # a chamfer distance beyond this stops pulling the fit: a leak or a cut toe is not foot shape
# px of empty margin around the outline for the fit: off-image atlas points read the nearest border pixel, and on an
# image cropped to the foot (INAOE) a scale-up that pushed the atlas past the border found near-zero distances (N144)
FIT_PAD = 64


def oriented_box(mask):
    """The outline's box along its principal axes: corner (toe tip, medial edge), unit vectors toward the heel and
    toward the lateral side, length and width in px. It is the frame in which the atlas is averaged and the fit's start."""
    rows, cols = np.where(mask)
    centre = np.array([rows.mean(), cols.mean()])
    _, vectors = np.linalg.eigh(np.cov(np.stack([rows, cols])))
    heel = vectors[:, 1] * np.sign(vectors[0, 1])                       # toes are at the top rows
    lateral = np.array([-heel[1], heel[0]])
    lateral *= np.sign(lateral[1])                                      # medial edge at low columns
    points = np.stack([rows, cols], 1)
    along, across = (points - centre) @ heel, (points - centre) @ lateral
    return centre + along.min() * heel + across.min() * lateral, heel, lateral, np.ptp(along), np.ptp(across)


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
    origin, heel, _, length, width = oriented_box(mask)
    edge = mask ^ ndimage.binary_erosion(mask)
    distance = ndimage.distance_transform_edt(~edge)
    cap = TRUNCATE_MM / fit_pixel_mm
    angle0 = np.arctan2(heel[1], heel[0])

    def basis(x):
        angle = angle0 + x[2]
        toward_heel = np.array([np.cos(angle), np.sin(angle)])
        toward_lateral = np.array([-toward_heel[1], toward_heel[0]]) * np.sign(np.cos(angle))
        return np.stack([length * np.exp(x[3]) * toward_heel, width * np.exp(x[4]) * toward_lateral])

    def cost(x):
        outline = origin + x[:2] + atlas @ basis(x)
        d = ndimage.map_coordinates(distance, outline.T, order=1, mode='nearest')
        return (np.minimum(d, cap) ** 2).mean()

    best = optimize.minimize(cost, np.zeros(5), method='Powell', options=dict(xtol=1e-3, ftol=1e-4))
    return origin + best.x[:2], basis(best.x)


def cell_points(outline, fit_pixel_mm):
    """Image coordinates of the centres of the GRID atlas cells of one foot outline, and the fitted basis."""
    origin, basis = atlas_frame(np.pad(outline, FIT_PAD), np.load(ATLAS_OUTLINE), fit_pixel_mm)
    origin = origin - FIT_PAD
    u, v = np.meshgrid((np.arange(GRID[0]) + 0.5) / GRID[0], (np.arange(GRID[1]) + 0.5) / GRID[1], indexing='ij')
    return origin + np.stack([u.ravel(), v.ravel()], 1) @ basis, basis


def inaoe_outlines():
    """INAOE's given outlines (temperature above zero), both feet of every subject, the right foot mirrored."""
    subjects = sorted(p for p in INAOE_FEET.glob('*/*') if p.is_dir())
    return [load_foot(subject, subject.name, side)[0] > 0 for subject in subjects for side in 'LR']


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    np.save(parser.parse_args().out, mean_sole_outline(inaoe_outlines()))
