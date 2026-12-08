"""The measurement layer: a foot's thermal image and outline become temperatures on the
128 x 48 atlas cells of data/layer/atlas.py. The cells are the same for every foot, camera and side, so the other foot of a
capture, mirrored, lands on the target's cells without registering one outline to the other.

  outline      the given outline trimmed of background-like pixels in its outer BAND_MM, never grown (trimmed_outline);
  frame        the atlas fitted to the trimmed outline (data.layer.atlas.cell_points);
  reliability  a pixel's weight rises from 0 at the outline to 1 at EDGE_MM inside, because blur and heat spread mix
               the rim with background, and is zero on a steep pixel more than GATE_DROP_C colder than its surround:
               toe gaps and rims are steep and cold, while a steep warm pixel is skin, so a lesion's bump passes;
  cells        each cell is the reliability-weighted mean of the pixels under a Gaussian of half a cell's width as
               sigma (normalized convolution), valid where the smoothed weight exceeds VALID_WEIGHT;
  reading      a detector reads the valid cells away from two places where a warm cell is anatomy or the outline and
               not the sole's skin (reading_region): the rim, and the skin folds beside a gap between toes.

Run as a stage, it writes the INAOE pairs that the model is trained on, each foot as the target against the other foot of
its person, as grid_pairs.npz and foot_scale.csv.
    OMP_NUM_THREADS=1 uv run python -m data.layer.cells --out <dir>
"""
import argparse
from functools import cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from data.layer.atlas import GRID, cell_points
from data.sets.inaoe import MM_PER_CSV_PIXEL, REPORTED, demographics, load_foot, subject_folds, subjects

BAND_MM = 6.0          # the outer band whose background-like pixels leave the outline
# A band pixel leaves below this share of the way from the background's level to the deep sole's: only a wide flat leak lies
# that low, so the edge does not follow the skin's temperature.
TRIM_FRACTION = 0.25
CORE_MM = 10.0         # the deep sole lies farther than this inside the outline
EDGE_MM = 4.0          # the reliability ramp's width
STEEP_PERCENTILE = 90  # steep: a smoothed gradient above this percentile of the deep sole's
SURROUND_MM = 5.0      # Gaussian sigma of the surround a steep pixel is compared with
GATE_DROP_C = 0.5      # cut only pixels this much colder than their surround: toes are a little colder, gaps and rims much
VALID_WEIGHT = 0.5
# The reading region leaves out the cells whose warmth is not the sole's: the rim, where the camera sees the foot's side
# obliquely and an outline drawn on the visible image can run past the foot, and the warm skin folds beside a gap between toes.
TOE_ROWS = 32          # atlas rows of the toes (row 0 at the toe tip; a quarter of the 128 rows)
RIM_CELLS = 2          # cells left out inside every edge of the valid cells
BODY_RIM_CELLS = 5     # the same below the toe rows, about 1 cm; the toes are too narrow for it
GAP_CLOSE_CELLS = 6    # a gap between toes: invalid cells that a closing of this many cells fills, above GAP_ROWS
GAP_ROWS = 44
GAP_CELLS = 5          # cells left out around a gap
# The atlas fit converts its 6 mm truncation to pixels with this pixel size, not with the capture's own: INAOE's
# 1.36 mm, and 1.2 mm for every capture of another camera.
INAOE_FIT_PIXEL_MM = MM_PER_CSV_PIXEL
EXTERNAL_FIT_PIXEL_MM = 1.2
DEVELOPMENT_SHARE, DEVELOPMENT_SEED = 0.2, 20261004
INAOE_CELLS = REPORTED / 'cells'     # the build (--out) that the model was trained on and every table reads


@cache
def person_folds():
    """The held-out fold of each INAOE pair's person, by pair row, which is the foot number of a lesions build."""
    pairs, _ = inaoe_pairs()
    return subject_folds(pairs['subject'], pairs['group'])


@cache
def development_feet(fold):
    """Whether each INAOE pair's person is among the fifth of a held-out fold's training people that its nets are not fitted on.
    Their lesion-free feet scale the nets' outputs. The model was chosen on lesions planted on them."""
    people = np.unique(inaoe_pairs()[0]['subject'][person_folds() != fold])
    return np.isin(inaoe_pairs()[0]['subject'], np.random.default_rng([DEVELOPMENT_SEED, fold]).choice(people, round(DEVELOPMENT_SHARE * len(people)), replace=False))


@cache
def inaoe_pairs():
    """The stored INAOE pairs and the size of each target's cells in cm (along the foot, across it), by pair row."""
    pairs = dict(np.load(INAOE_CELLS / 'grid_pairs.npz'))
    sizes = pd.read_csv(INAOE_CELLS / 'foot_scale.csv').set_index(['subject', 'side'])
    return pairs, np.array([sizes.loc[(s, d), ['grid_row_cm', 'grid_col_cm']].to_numpy() for s, d in zip(pairs['subject'], pairs['side'])])


def trimmed_outline(temp, mask, pixel_mm):
    """The outline without the pixels of its outer BAND_MM that lie less than TRIM_FRACTION of the way from the
    background level (median of a ring outside the outline) to the deep sole's level. Beyond the image the
    temperature is unknown, so on an image cropped to the foot the ring may hold no value and nothing is trimmed.
    Only a wide flat leak leaves; the edge does not follow skin temperature."""
    band = int(round(BAND_MM / pixel_mm))
    temp = np.pad(temp.astype(float), 2 * band, constant_values=np.nan)
    mask = np.pad(mask, 2 * band)
    inner = ndimage.binary_erosion(mask, iterations=band)
    outer = ndimage.binary_dilation(mask, iterations=band)
    ring = ndimage.binary_dilation(outer, iterations=band) & ~outer
    deep = ndimage.binary_erosion(mask, iterations=int(round(CORE_MM / pixel_mm)))
    skin_level = np.median(temp[deep if deep.any() else inner])
    background_level = np.nanmedian(temp[ring]) if np.isfinite(temp[ring]).any() else -np.inf
    background_like = temp < background_level + TRIM_FRACTION * (skin_level - background_level)
    trimmed = mask & ~(~inner & background_like)

    components, _ = ndimage.label(trimmed)
    keep = components == np.argmax(np.bincount(components.ravel(), weights=inner.ravel())[1:]) + 1 if inner.any() else trimmed
    return ndimage.binary_fill_holes(keep)[2 * band:-2 * band, 2 * band:-2 * band]


def reliability(temp, outline, pixel_mm, gate_drop_c=GATE_DROP_C):
    """gate_drop_c: the layer reads at GATE_DROP_C; lesion placement reads at 0, which also cuts a toe a little colder
    than its surround (lesions/planting/placement.py)."""
    inside = np.clip(ndimage.distance_transform_edt(outline) * pixel_mm / EDGE_MM, 0, 1)

    gradient = np.hypot(*np.gradient(ndimage.gaussian_filter(temp, 1)))          # smoothed over one pixel
    core = ndimage.binary_erosion(outline, iterations=int(round(CORE_MM / pixel_mm)))
    steep = gradient > np.percentile(gradient[core if core.any() else outline], STEEP_PERCENTILE)
    sigma = SURROUND_MM / pixel_mm
    surround = (ndimage.gaussian_filter(np.where(outline, temp, 0), sigma)
                / np.maximum(ndimage.gaussian_filter(outline.astype(float), sigma), 1e-6))
    return inside * ~(steep & (temp < surround - gate_drop_c))


def at_cells(image, points, order=1):
    """An image read at the points of a foot's cells."""
    return ndimage.map_coordinates(image, points.T, order=order).reshape(GRID)


def cell_temperatures(temp, outline, pixel_mm, cells):
    """(cell temperature, valid cells, cell size in cm along and across) of one foot, toes at row 0 and the medial
    edge at column 0; cells are the outline's cell_points."""
    points, basis = cells
    cell_px = np.linalg.norm(basis, axis=1) / np.array(GRID)
    weight = reliability(temp, outline, pixel_mm)
    sigma = cell_px.mean() / 2
    weighted = ndimage.gaussian_filter(np.where(outline, temp, 0) * weight, sigma)
    total = ndimage.gaussian_filter(weight, sigma)
    cell_weight = at_cells(total, points)
    cell_temp = at_cells(weighted, points) / np.maximum(cell_weight, 1e-6)
    valid = cell_weight > VALID_WEIGHT
    return np.where(valid, cell_temp, 0.0), valid, cell_px * pixel_mm / 10


def reading_region(valid):
    """The cells a detector reads, from the valid cells it could read (one foot's, or the cells both feet cover)."""
    toes = np.zeros_like(valid)
    toes[:TOE_ROWS] = True
    inside = np.where(toes, ndimage.binary_erosion(valid, iterations=RIM_CELLS), ndimage.binary_erosion(valid, iterations=BODY_RIM_CELLS))
    closed = ndimage.binary_closing(np.pad(valid, GAP_CLOSE_CELLS), iterations=GAP_CLOSE_CELLS)
    closed = closed[GAP_CLOSE_CELLS:-GAP_CLOSE_CELLS, GAP_CLOSE_CELLS:-GAP_CLOSE_CELLS]
    gap = closed & ~valid
    gap[GAP_ROWS:] = False
    return inside & ~ndimage.binary_dilation(gap, iterations=GAP_CELLS) if gap.any() else inside


def mean_offset(temp, mask, ref_temp, ref_mask):
    """How much warmer the target is than the other foot, on average over the cells both cover."""
    both = mask & ref_mask
    return temp[both].mean() - ref_temp[both].mean()


def foot_cells(temp, mask, pixel_mm, fit_pixel_mm):
    outline = trimmed_outline(temp, mask, pixel_mm)
    return cell_temperatures(temp, outline, pixel_mm, cell_points(outline, fit_pixel_mm))


def angiosome_cells(angiosomes, foot, valid):
    """INAOE's angiosome masks at a foot's valid cells (nearest pixel), on the atlas fitted to the image's foot untrimmed."""
    points, _ = cell_points(foot, INAOE_FIT_PIXEL_MM)
    return np.stack([at_cells(angiosome.astype(float), points, order=0) > 0.5 for angiosome in angiosomes]) & valid


def person_pairs(subject):
    """Each foot of an INAOE person as the target, against the other foot on the same cells; the outline is the image's
    foot (temperature above 0)."""
    images = {side: load_foot(subject, side) for side in 'LR'}
    cells = {side: foot_cells(temp, temp > 0, MM_PER_CSV_PIXEL, INAOE_FIT_PIXEL_MM) for side, (temp, _) in images.items()}
    pairs = []
    for side, other in [('L', 'R'), ('R', 'L')]:
        (temp, mask, cell_cm), (ref_temp, ref_mask, _), (image, angiosomes) = cells[side], cells[other], images[side]
        pairs.append(dict(subject=subject, side=side, temp=temp, mask=mask, angio=angiosome_cells(angiosomes, image > 0, mask),
                          ref_temp=ref_temp, ref_mask=ref_mask, cell_cm=cell_cm))
    return pairs


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with Pool(args.workers) as pool:
        pairs = [pair for of_person in pool.map(person_pairs, subjects()) for pair in of_person]

    info = demographics().loc[[pair['subject'].split('_')[0] for pair in pairs]]
    stacked = {key: np.stack([pair[key] for pair in pairs]) for key in ['subject', 'side', 'temp', 'mask', 'angio', 'ref_temp', 'ref_mask']}
    np.savez_compressed(args.out / 'grid_pairs.npz', group=info.group.to_numpy(str), age=info.age.to_numpy(float),
                        **stacked | {key: stacked[key].astype(np.float32) for key in ['temp', 'ref_temp']})
    sizes = [dict(subject=pair['subject'], side=pair['side'], grid_row_cm=pair['cell_cm'][0], grid_col_cm=pair['cell_cm'][1]) for pair in pairs]
    pd.DataFrame(sizes).to_csv(args.out / 'foot_scale.csv', index=False)
    print(len(pairs) // 2, 'people,', len(pairs), 'target feet')
