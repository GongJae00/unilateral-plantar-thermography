"""The measurement layer (v2, protocol addendum 7): a foot's thermal image and outline become temperatures on the
128 x 48 atlas cells of layer/atlas.py. The cells are the same for every foot, camera and side, so the other foot of a
capture, mirrored, lands on the target's cells without registering one outline to the other.

  outline      the given outline trimmed of background-like pixels in its outer BAND_MM, never grown (trimmed_outline);
  frame        the atlas fitted to the trimmed outline (layer.atlas.cell_points);
  reliability  a pixel's weight rises from 0 at the outline to 1 at EDGE_MM inside, because blur and heat spread mix
               the rim with background, and is zero on a steep pixel more than GATE_DROP_C colder than its surround:
               toe gaps and rims are steep and cold, while a steep warm pixel is skin, so a lesion's bump passes (N137);
  cells        each cell is the reliability-weighted mean of the pixels under a Gaussian of half a cell's width as
               sigma (normalized convolution), valid where the smoothed weight exceeds VALID_WEIGHT;
  reading      a detector reads the valid cells away from two places where a warm cell is anatomy or the outline and
               not the sole's skin (reading_region): the rim, and the skin folds beside a gap between toes.

    PYTHONPATH=. OMP_NUM_THREADS=1 uv run python layer/cells.py --out <dir>    # INAOE and external pairs
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import ndimage

from data.external import MIN_DICE, captures
from data.inaoe import GRID, MM_PER_CSV_PIXEL, demographics, load_foot
from layer.atlas import INAOE_FEET, cell_points

BAND_MM = 6.0          # the outer band whose background-like pixels leave the outline
# A band pixel leaves below this share of the way from background to deep sole; a midpoint rule that also grew the
# outline moved the edge with skin temperature (N144).
TRIM_FRACTION = 0.25
CORE_MM = 10.0         # the deep sole lies farther than this inside the outline
EDGE_MM = 4.0          # the reliability ramp's width
STEEP_PERCENTILE = 90  # steep: a smoothed gradient above this percentile of the deep sole's
SURROUND_MM = 5.0      # Gaussian sigma of the surround a steep pixel is compared with
GATE_DROP_C = 0.5      # cut only pixels this much colder than their surround: toes are a little colder, gaps and rims much (N146)
VALID_WEIGHT = 0.5
# The reading region (N189, N190). On other cameras a lesion-free foot's largest outputs sat on rim cells (the foot's
# side seen obliquely, an outline drawn on the visual image) and on the warm folds beside a toe gap (web spaces, the
# toe crease); INAOE's own alarms did not need those cells.
TOE_ROWS = 32          # atlas rows of the toes (row 0 at the toe tip; a quarter of the 128 rows)
RIM_CELLS = 2          # cells left out inside every edge of the valid cells
BODY_RIM_CELLS = 5     # the same below the toe rows, about 1 cm; the toes are too narrow for it
GAP_CLOSE_CELLS = 6    # a gap between toes: invalid cells that a closing of this many cells fills, above GAP_ROWS
GAP_ROWS = 44
GAP_CELLS = 5          # cells left out around a gap
# The atlas fit converts its 6 mm truncation to pixels with this pixel size, not with the capture's own: INAOE's
# 1.36 mm, and 1.2 mm for every IAC and malh12 capture, as the frozen v2 reads ran (lab/layer.py use_atlas).
INAOE_FIT_PIXEL_MM = MM_PER_CSV_PIXEL
EXTERNAL_FIT_PIXEL_MM = 1.2


def trimmed_outline(temp, mask, pixel_mm):
    """The outline without the pixels of its outer BAND_MM that lie less than TRIM_FRACTION of the way from the
    background level (median of a ring outside the outline) to the deep sole's level. Beyond the image the
    temperature is unknown, so on an image cropped to the foot the ring may hold no value and nothing is trimmed.
    Only a wide flat leak leaves; the edge does not follow skin temperature (N142, N144)."""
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
    than its surround (lesions/placement.py)."""
    inside = np.clip(ndimage.distance_transform_edt(outline) * pixel_mm / EDGE_MM, 0, 1)

    gradient = np.hypot(*np.gradient(ndimage.gaussian_filter(temp, 1)))          # smoothed over one pixel
    core = ndimage.binary_erosion(outline, iterations=int(round(CORE_MM / pixel_mm)))
    steep = gradient > np.percentile(gradient[core if core.any() else outline], STEEP_PERCENTILE)
    sigma = SURROUND_MM / pixel_mm
    surround = (ndimage.gaussian_filter(np.where(outline, temp, 0), sigma)
                / np.maximum(ndimage.gaussian_filter(outline.astype(float), sigma), 1e-6))
    return inside * ~(steep & (temp < surround - gate_drop_c))


def cell_temperatures(temp, outline, pixel_mm, cells):
    """(cell temperature, valid cells, cell size in cm along and across) of one foot, toes at row 0 and the medial
    edge at column 0; cells are the outline's cell_points."""
    points, basis = cells
    cell_px = np.linalg.norm(basis, axis=1) / np.array(GRID)
    weight = reliability(temp, outline, pixel_mm)
    sigma = cell_px.mean() / 2
    weighted = ndimage.gaussian_filter(np.where(outline, temp, 0) * weight, sigma)
    total = ndimage.gaussian_filter(weight, sigma)
    cell_weight = ndimage.map_coordinates(total, points.T, order=1).reshape(GRID)
    cell_temp = ndimage.map_coordinates(weighted, points.T, order=1).reshape(GRID) / np.maximum(cell_weight, 1e-6)
    valid = cell_weight > VALID_WEIGHT
    return np.where(valid, cell_temp, 0.0), valid, cell_px * pixel_mm / 10


def reading_region(valid):
    """The cells a detector reads, from the valid cells it could read (one foot's, or the cells both feet cover)."""
    toes = np.zeros_like(valid)
    toes[:TOE_ROWS] = True
    inside = np.where(toes, ndimage.binary_erosion(valid, iterations=RIM_CELLS), ndimage.binary_erosion(valid, iterations=BODY_RIM_CELLS))
    closed = ndimage.binary_closing(np.pad(valid, GAP_CLOSE_CELLS), iterations=GAP_CLOSE_CELLS)[GAP_CLOSE_CELLS:-GAP_CLOSE_CELLS, GAP_CLOSE_CELLS:-GAP_CLOSE_CELLS]
    gap = closed & ~valid
    gap[GAP_ROWS:] = False
    return inside & ~ndimage.binary_dilation(gap, iterations=GAP_CELLS) if gap.any() else inside


def foot_cells(temp, mask, pixel_mm, fit_pixel_mm):
    outline = trimmed_outline(temp, mask, pixel_mm)
    return cell_temperatures(temp, outline, pixel_mm, cell_points(outline, fit_pixel_mm))


def inaoe_feet(subject):
    """Both feet of one INAOE subject directory on the cells; the outline is the image's foot (temperature above 0)."""
    feet = {}
    for side in 'LR':
        temp, _ = load_foot(subject, subject.name, side)
        feet[side] = foot_cells(temp, temp > 0, MM_PER_CSV_PIXEL, INAOE_FIT_PIXEL_MM)
    return feet


def external_feet(capture):
    """Both feet of one data.external capture on the cells, each read on its consensus outline."""
    return {side: foot_cells(temp, outline, capture['pixel_mm'], EXTERNAL_FIT_PIXEL_MM) for side, (temp, outline) in capture['feet'].items()}


def foot_pairs(feet):
    """Each foot of a capture as the target, against the other foot on the same cells."""
    return [dict(side=side, temp=feet[side][0], mask=feet[side][1], cell_cm=feet[side][2], ref_temp=feet[other][0], ref_mask=feet[other][1])
            for side, other in [('L', 'R'), ('R', 'L')]]


def net_inputs(temp, mask, ref_temp, ref_mask, row_cm, col_cm):
    """The learned alarm's six input planes per pair, batch first: the target's deviation from its own mean over its
    valid cells, its valid cells, the other foot's deviation from its own mean, its valid cells, and the cell size in
    cm along and across (a small foot has small cells, so a lesion's size in cells depends on the foot)."""
    target_mask, other_mask = mask.float(), ref_mask.float()
    target = (temp - (temp * target_mask).sum((-2, -1), keepdim=True) / target_mask.sum((-2, -1), keepdim=True)) * target_mask
    other = (ref_temp - (ref_temp * other_mask).sum((-2, -1), keepdim=True) / other_mask.sum((-2, -1), keepdim=True)) * other_mask
    size = torch.ones_like(target_mask)
    return torch.stack([target, target_mask, other, other_mask, size * row_cm[:, None, None], size * col_cm[:, None, None]], 1)


def stacked(records):
    """Arrays of the pair records in data.inaoe's grid_pairs layout: temperatures float32, valid cells bool."""
    return dict(temp=np.stack([r['temp'] for r in records]).astype(np.float32), mask=np.stack([r['mask'] for r in records]),
                ref_temp=np.stack([r['ref_temp'] for r in records]).astype(np.float32), ref_mask=np.stack([r['ref_mask'] for r in records]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    subjects = sorted(p for p in INAOE_FEET.glob('*/*') if p.is_dir())
    kept = [c for c in captures() if c['agreement'] >= MIN_DICE]
    with Pool(12) as pool:
        inaoe = pool.map(inaoe_feet, subjects)
        external = pool.map(external_feet, kept)

    info = demographics(INAOE_FEET / 'Plantar Thermogram Database.xlsx')
    records = [dict(subject=s.name, **pair) for s, feet in zip(subjects, inaoe) for pair in foot_pairs(feet)]
    short = [r['subject'].split('_')[0] for r in records]
    np.savez_compressed(out / 'grid_pairs.npz', subject=np.array([r['subject'] for r in records]), side=np.array([r['side'] for r in records]),
                        group=np.array([info.loc[s, 'group'] for s in short]), age=np.array([info.loc[s, 'age'] for s in short], dtype=float),
                        **stacked(records))
    scale = [dict(subject=r['subject'], side=r['side'], grid_row_cm=r['cell_cm'][0], grid_col_cm=r['cell_cm'][1]) for r in records]
    pd.DataFrame(scale).to_csv(out / 'foot_scale.csv', index=False)

    records = [dict(dataset=c['dataset'], name=c['name'], person=c['person'], **pair) for c, feet in zip(kept, external) for pair in foot_pairs(feet)]
    np.savez_compressed(out / 'external_pairs.npz', **{k: np.array([r[k] for r in records]) for k in ('dataset', 'name', 'person', 'side', 'cell_cm')},
                        **stacked(records))
    print(len(subjects), 'INAOE subjects,', len(kept), 'external captures kept at Dice >=', MIN_DICE)
