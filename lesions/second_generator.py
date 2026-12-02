"""A second lesion generator, written independently of the first one (lesions/field.py, lesions/hotspots.py): the
alarm models are trained on warm spots of the first model's bioheat physics, so their lead over the clinical rules is
read again on lesions drawn from other laws, set in configs/lesions.json, 'second_generator'. The laws were fixed before
the first generator's build machinery was read. Only a lesion's centre is placed with the stage's zone machinery
(lesions.placement.draw on the lesion's own random stream [seed, dataset code, foot, zone, k], as lesions/build.py draws
it), so zones and ulcer weights stay comparable.

Generator laws (physical units; one lesion is one inflamed tissue volume under the sole)
  G1 Kernel. Steady Pennes bioheat in a half-space of tissue, k lap(theta) - w c theta + q = 0, with an insulated
     skin surface (image source): the surface rise from a point source of depth d at in-plane distance rho is
     g = exp(-R / Lp) / R, R = sqrt(rho^2 + d^2), Lp = sqrt(k / (w c)) the perfusion length. The surface is insulated
     because the Biot number h Lp / k, about 10 W/m2K * 0.01 m / 0.45 W/mK = 0.2, is far below 1. Lp is log-uniform
     over lp_mm, from k about 0.45 W/m/K and a volumetric perfusion heat w c of 2000-18000 W/m3/K, resting to
     hyperaemic tissue (textbook bioheat values, Pennes 1948; from memory, not checked against the source).
  G2 Depth. A lesion's depth scale d0 (depth_mm) is log-uniform over depth_mm and each sub-source's depth is
     max(min_depth_mm, d0 exp(N(0, depth_jitter^2))): callus plus dermis 1.5-3 mm at the shallow end, the plantar soft
     tissue between skin and a metatarsal head (6-12 mm in diabetic feet) at the deep end (anatomy from memory, not
     checked against the source). Depth sets the spread: a lone point source has its half-peak radius near
     sqrt(3) d when Lp >> d.
  G3 Extent and irregularity. K sub-sources (n_sources), K uniform on n_sources, with in-plane offsets
     N(0, diag(sa^2, sb^2)) rotated by phi uniform on (0, pi); sa log-uniform over spread_mm, aspect sa / sb uniform over
     aspect; sub-source weights log-normal with SD weight_sd, normalised to sum to 1. Sizes follow van Netten 2013's
     annotated ulcer and callus regions (1.2 cm2, 0.6-1.8 cm2, equivalent radius 4.4-7.6 mm), one callus spanning MTP2-4
     (elongated), and Oe 2017's warm area spreading beyond the callus (larger).
  G4 Peak. The rise theta = sum_i w_i g_i is kept on the skin only and scaled so that its maximum on the skin equals
     the target rise, amplitudes_c (1, 1.5, 2 and 3 degC). The skin is the stage's: the pixels of the outline that the
     layer's gate keeps (reliability above 0), where the first generator's warming also peaks at 1. There is no callus
     cooling and no geodesic fall-off along tissue; heat is cut only where the skin ends.

Every diabetic INAOE foot (244 feet of 122 persons) is the target against its stored other foot, as in lesions/build.py:
lesions_per_zone lesions in each of the nine zones, each added to the native image at each rise and read on the
cells of the lesion-free foot, its outline trimmed again on the lesioned image (lesions.build.read_on_cells). The
lesion's zone on the cells is where its rise reaches half its cell peak. The lesion's own draws (laws) come from
the stream [seed, foot, zone, k].

    PYTHONPATH=. OMP_NUM_THREADS=1 uv run python -m lesions.second_generator --out <dir> [--workers 6]
writes in <dir> the tables comparison.criteria reads: rows.csv (a lesion-free read per foot and one row per lesion
and rise, with its laws, centre, cell peak, zone size and the half-peak shape of its surface rise at +2 degC),
malh12_sessions.csv (empty: INAOE only) and cache/INAOE_<foot>.npz (as lesions/build.py). The rule statistics and the
net's readouts in both modes are then written by
    PYTHONPATH=. OMP_NUM_THREADS=1 uv run python -m comparison.rules --tables <dir>
    PYTHONPATH=. uv run python -m alarm.score --mode two_foot|one_foot --tables <dir> --device cpu
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from data.inaoe import GRID, INAOE_FEET, MM_PER_CSV_PIXEL, load, load_foot
from layer.atlas import cell_points
from layer.cells import FROZEN_V2, INAOE_FIT_PIXEL_MM, cell_temperatures, reliability, trimmed_outline
from lesions.build import read_on_cells, save
from lesions.field import CONFIG
from lesions.placement import ZONES, draw, foot_frame

SETTINGS = CONFIG['second_generator']
LAW_COLUMNS = ['n_sources', 'spread_mm', 'law_aspect', 'depth_mm', 'lp_mm']     # the laws rows.csv stores for each lesion
PIXEL_CM2 = (MM_PER_CSV_PIXEL / 10) ** 2
SHAPE_RISE_C = 2.0       # the rise at which the half-peak shape of a lesion is recorded


def log_uniform(rng, low, high):
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def draw_laws(rng):
    """One lesion's physical parameters (G1-G3), independent of the image: the sub-sources' offsets_mm, depths_mm and
    weights, and the lesion's own laws under the names rows.csv stores them by (depth_mm is the depth scale d0)."""
    n_sources = int(rng.integers(SETTINGS['n_sources'][0], SETTINGS['n_sources'][1] + 1))
    spread_mm = log_uniform(rng, *SETTINGS['spread_mm'])
    minor_spread_mm = spread_mm / rng.uniform(*SETTINGS['aspect'])
    angle = rng.uniform(0, np.pi)
    offsets = rng.normal(size=(n_sources, 2)) * [spread_mm, minor_spread_mm]
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    offsets = offsets @ rotation.T
    if n_sources == 1:
        offsets[:] = 0.0                       # a lone source sits at the drawn centre
    depth_mm = log_uniform(rng, *SETTINGS['depth_mm'])
    depths = np.maximum(SETTINGS['min_depth_mm'], depth_mm * np.exp(rng.normal(0, SETTINGS['depth_jitter'], n_sources)))
    weights = np.exp(rng.normal(0, SETTINGS['weight_sd'], n_sources))
    lp_mm = log_uniform(rng, *SETTINGS['lp_mm'])
    return dict(offsets_mm=offsets, depths_mm=depths, weights=weights / weights.sum(),
                n_sources=n_sources, spread_mm=spread_mm, law_aspect=spread_mm / minor_spread_mm, depth_mm=depth_mm, lp_mm=lp_mm)


def surface_rise(shape, centre, laws):
    """Unscaled surface rise (G1) on an image of `shape`; the sub-sources' offsets are (row, column) mm around the centre pixel."""
    rows, cols = np.mgrid[0:shape[0], 0:shape[1]]
    y = (rows - centre[0]) * MM_PER_CSV_PIXEL
    x = (cols - centre[1]) * MM_PER_CSV_PIXEL
    field = np.zeros(shape)
    for (dy, dx), depth, weight in zip(laws['offsets_mm'], laws['depths_mm'], laws['weights']):
        distance = np.sqrt((y - dy) ** 2 + (x - dx) ** 2 + depth ** 2)
        field += weight * np.exp(-distance / laws['lp_mm']) / distance
    return field


def lesion_field(skin, centre, laws, peak_c):
    """G4: the rise kept on the skin and scaled so that its maximum on the skin is peak_c."""
    field = np.where(skin, surface_rise(skin.shape, centre, laws), 0.0)
    return field * (peak_c / field[skin].max())


def shape_measures(added, skin):
    """Half-peak area (cm2), its aspect (from the second moments of its pixels, each a unit square), and the edge: the
    equivalent radius at a quarter of the peak minus that at three quarters, in mm and as a share of the half-peak
    radius (0.77 for a Gaussian, 1.73 for a lone shallow point source), of the added field on the skin."""
    peak = added[skin].max()
    above = {p: skin & (added >= p * peak) for p in (0.25, 0.5, 0.75)}
    radius_mm = {p: np.sqrt(a.sum() * PIXEL_CM2 / np.pi) * 10 for p, a in above.items()}
    rows, cols = np.nonzero(above[0.5])
    second_moments = np.cov(rows, cols, bias=True) + np.eye(2) / 12
    small, large = np.linalg.eigvalsh(second_moments)
    edge_mm = radius_mm[0.25] - radius_mm[0.75]
    return dict(half_peak_cm2=above[0.5].sum() * PIXEL_CM2, half_peak_aspect=float(np.sqrt(large / small)),
                edge_width_mm=edge_mm, edge_spread=edge_mm / radius_mm[0.5], added_peak_c=float(peak))


def zone_on_cells(field, cells):
    """The cells where the lesion's rise reaches half its cell peak, and that peak."""
    on_cells = ndimage.map_coordinates(field, cells[0].T, order=1).reshape(GRID)
    zone = on_cells >= 0.5 * on_cells.max() if on_cells.max() > 0 else np.zeros(GRID, bool)
    return zone, float(on_cells.max())


def inaoe_foot(i, subject, side, ref, cell_cm, cache):
    """One diabetic INAOE foot, row i of the frozen v2 pairs, against its stored other foot ref = (temp, mask): its
    lesion-free read and every lesion at every rise. Rows go to rows.csv, the reads to cache/INAOE_<i>.npz."""
    temp, _ = load_foot(next(INAOE_FEET.glob(f'*/{subject}')), subject, side)
    mask = temp > 0
    outline = trimmed_outline(temp, mask, MM_PER_CSV_PIXEL)
    cells = cell_points(outline, INAOE_FIT_PIXEL_MM)
    free = cell_temperatures(temp, outline, MM_PER_CSV_PIXEL, cells)
    frame = foot_frame(temp, mask, MM_PER_CSV_PIXEL)
    skin = (reliability(temp, mask, MM_PER_CSV_PIXEL) > 0) & mask

    base = dict(dataset='INAOE', unit=subject, name=subject, foot=i, side=side, outline='given', target='target')
    reads = [(free[0], free[1], np.ones(GRID, bool), cell_cm, 0)]
    rows = [dict(base, read='free', cache_row=0)]
    for z, zone in enumerate(ZONES):
        for k in range(CONFIG['lesions_per_zone']):
            stream = np.random.default_rng([CONFIG['seed'], CONFIG['dataset_codes']['INAOE'], i, z, k])
            centre, tries = draw(frame, zone, stream)
            if centre is None:
                rows.append(dict(base, read='lesion', zone=zone, k=k, tries=tries, placed=False))
                continue
            laws = draw_laws(np.random.default_rng([SETTINGS['seed'], i, z, k]))
            unit_rise = lesion_field(skin, centre, laws, 1.0)
            zone_cells, cell_peak = zone_on_cells(unit_rise, cells)
            lesion = dict(base, read='lesion', zone=zone, k=k, tries=tries, placed=True, **{law: laws[law] for law in LAW_COLUMNS},
                          centre_row=int(centre[0]), centre_col=int(centre[1]), cell_peak=cell_peak, zone_cells=int(zone_cells.sum()),
                          **shape_measures(SHAPE_RISE_C * unit_rise, skin))
            for amplitude in SETTINGS['amplitudes_c']:
                cell_temp, cell_valid, _ = read_on_cells(np.where(mask, temp + amplitude * unit_rise, 0), mask, MM_PER_CSV_PIXEL, cells)
                reads.append((cell_temp, cell_valid, zone_cells, cell_cm, 0))
                rows.append(lesion | dict(amplitude=amplitude, cache_row=len(reads) - 1))
    save(cache / f'INAOE_{i:03d}.npz', reads, [ref])
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    a = parser.parse_args()
    cache = a.out / 'cache'
    cache.mkdir(parents=True, exist_ok=True)

    pairs, scale = load(FROZEN_V2)
    feet = [(int(i), pairs['subject'][i], pairs['side'][i], (pairs['ref_temp'][i], pairs['ref_mask'][i]), scale[i], cache)
            for i in np.where(pairs['group'] == 'DM')[0]]
    with Pool(a.workers, maxtasksperchild=8) as pool:
        table = pd.DataFrame([row for rows in pool.starmap(inaoe_foot, feet, chunksize=1) for row in rows])
    # criteria.tables reads the first generator's size columns, which this generator does not have
    table.assign(diameter_cm=np.nan, aspect=np.nan, n_lobes=np.nan).to_csv(a.out / 'rows.csv', index=False)
    pd.DataFrame(dict(name=[], session=[])).to_csv(a.out / 'malh12_sessions.csv', index=False)
    print('wrote', a.out)
