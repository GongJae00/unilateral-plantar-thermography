"""The two angiosome estimators of INAOE's own group (Peregrina-Barreto et al. 2014), which read the sole by the four arterial
territories that INAOE's masks give each foot. Both read the layer's reading region, as the rules do (detectors/rules.py), and
each is one statistic with one threshold.

  angiosome_two_foot  their estimated temperature difference (ETD, eq. 4), signed: an angiosome's mean on the target foot minus
                      the same cells' mean on the other foot, minus the pair's mean offset, the largest of the four. It names
                      a territory, so it is located at that territory's largest target-minus-other difference.
  angiosome_one_foot  their hot spot estimator (HSE, eq. 6): a cell's temperature above the mean of its angiosome, the largest
                      over the foot.

Both are in the form that locates the most lesions: the paper leaves the pair's offset in, and represents an angiosome by the
mean of its modal 1 degC class and the two beside it.

    OMP_NUM_THREADS=1 uv run python -m detectors.angiosomes --out <folder> [--tables <lesions build>]
writes angiosomes_scores.csv, both statistics on the build's lesion-free reads and its lesion reads at RISE, at the lesion and
over the foot with the peak's distance to the lesion (_foot, _peak_cm).
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from data.inaoe import REPORTED
from detectors.rules import mean_offset
from layer.cells import inaoe_pairs, reading_region
from lesions.build import main_reads, stored_cells, stored_reads
from lesions.placement import map_peak, peak_distance

ANGIOSOME_DETECTORS = dict(angiosome_two_foot='two_foot', angiosome_one_foot='one_foot')     # the model's reading each is compared with


def territory_difference(temp, mask, ref_temp, ref_mask, angiosomes, zone, cm):
    region, difference = reading_region(mask & ref_mask), temp - ref_temp - mean_offset(temp, mask, ref_temp, ref_mask)
    territories = [(difference[cells].mean(), cells) for cells in angiosomes & region if cells.any()]
    warmest, cells = max(territories, key=lambda territory: territory[0])
    peak = np.unravel_index(np.where(cells, difference, -np.inf).argmax(), cells.shape)
    return dict(angiosome_two_foot=max((value for value, cells in territories if (cells & zone).any()), default=-np.inf),
                angiosome_two_foot_foot=warmest, angiosome_two_foot_peak_cm=peak_distance(peak, zone, cm))


def above_territory(temp, mask, angiosomes, zone, cm):
    above = np.full(temp.shape, -np.inf)
    for cells in angiosomes & reading_region(mask):
        if cells.any():
            above = np.where(cells, np.maximum(above, temp - temp[cells].mean()), above)
    foot, peak_cm = map_peak(above, zone, cm)
    return dict(angiosome_one_foot=above[zone].max(initial=-np.inf), angiosome_one_foot_foot=foot, angiosome_one_foot_peak_cm=peak_cm)


def foot_scores(directory, foot, rows, angiosomes):
    """Both statistics of the given cache rows of one INAOE foot; angiosomes: its four masks on the cells."""
    cells = stored_cells(directory, foot)
    ref_temp, ref_mask = cells['ref_temp'][0].astype(float), cells['ref_mask'][0]
    out = []
    for row in rows:
        temp, mask, zone, cm = (cells[name][row] for name in ('temp', 'mask', 'zone', 'cm'))
        temp = temp.astype(float)
        out.append(dict(dataset='INAOE', foot=foot, cache_row=row) | territory_difference(temp, mask, ref_temp, ref_mask, angiosomes, zone, cm)
                   | above_territory(temp, mask, angiosomes, zone, cm))
    return pd.DataFrame(out)


def angiosome_scores(directory, workers):
    masks = inaoe_pairs()[0]['angio']
    with Pool(workers) as pool:
        jobs = [(directory, foot, rows, masks[foot]) for foot, rows in main_reads(stored_reads(directory)).items()]
        return pd.concat(pool.starmap(foot_scores, jobs, chunksize=4), ignore_index=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--tables', type=Path, default=REPORTED / 'lesions')
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    angiosome_scores(args.tables, args.workers).to_csv(args.out / 'angiosomes_scores.csv', index=False)
    print('wrote', args.out / 'angiosomes_scores.csv')
