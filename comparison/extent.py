"""How wide a warming the model still reads. A uniform disc of RISE is added to the cells of INAOE's lesion-free feet with
diabetes, centered where the two-foot reading region is farthest from the foot's outline, once in the forefoot's rows and
once in the heel's, and the model's output at the center is read in each reading against the unwarmed foot's (its lift,
per degC of rise). A disc that outgrows the ring the model compares a spot with lifts it less, and one that covers much of
the foot also raises the mean that the model's inputs remove (alarm.net.pair_planes); `foot mean held` adds the same disc
after that centering, so the two causes separate.

Writes results/extent.json:
    OMP_NUM_THREADS=1 uv run python -m comparison.extent
"""
import json
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

from alarm.net import READINGS, alarm_map, foot_planes, scored_region
from alarm.score import WEIGHTS, fold_nets
from comparison import criteria as C
from comparison.references import BANDS
from data.inaoe import REPORTED
from layer.cells import person_folds
from lesions.build import RISE, main_reads, stored_cells, stored_reads

RESULTS = Path('results/extent.json')
DIAMETERS_CM = [1, 2, 3, 4, 5, 6, 7, 8]
SITES = ['forefoot', 'heel']


def disc_distances(region, mask, cm):
    """Per site, the center cell and every cell's distance from it in cm."""
    depth = ndimage.distance_transform_edt(np.pad(mask, 1), sampling=cm)[1:-1, 1:-1]     # background beyond the grid's edge too
    cells = np.indices(mask.shape)
    for site in SITES:
        band = np.zeros_like(region)
        band[BANDS[site]] = region[BANDS[site]]
        center = np.unravel_index(np.where(band, depth, -1).argmax(), mask.shape)
        yield center, np.hypot((cells[0] - center[0]) * cm[0], (cells[1] - center[1]) * cm[1])


def lifts(directory):
    """{reading: {step: lift per site and diameter}} with the disc added before the foot is centered and after."""
    models = {reading: fold_nets(WEIGHTS / reading, 'cpu') for reading in READINGS}
    out = {reading: {'disc on the foot': [], 'foot mean held': []} for reading in models}
    for foot, rows in main_reads(stored_reads(directory)).items():
        cache, fold = stored_cells(directory, foot), person_folds()[foot]
        temp, mask, cm = cache['temp'][rows[0]], cache['mask'][rows[0]], cache['cm'][rows[0]]
        ref_temp, ref_mask = cache['ref_temp'][0], cache['ref_mask'][0]
        for center, distance in disc_distances(scored_region(mask, ref_mask, reads_other_foot=True), mask, cm):
            discs = np.stack([RISE * (distance <= d / 2) * mask for d in [0, *DIAMETERS_CM]])
            discs[0] = 0
            for reading, (nets, populations) in models.items():
                planes = foot_planes(temp + discs, np.repeat(mask[None], len(discs), 0), ref_temp, ref_mask, cm, populations[fold], READINGS[reading])
                held = planes.clone()
                held[:, 0] = planes[0, 0] + torch.tensor(discs, dtype=torch.float32)
                for step, stack in (('disc on the foot', planes), ('foot mean held', held)):
                    output = alarm_map(nets[fold], stack)[(slice(None), *center)]
                    out[reading][step].append((output[1:] - output[0]) / RISE)
    return out


def extent_readouts(directory):
    quartiles = lambda values: {f'{d} cm': dict(zip(('q1', 'median', 'q3'), np.percentile(v, [25, 50, 75])))
                                for d, v in zip(DIAMETERS_CM, np.transpose(values))}
    read = lifts(directory)
    return dict(rise=RISE, sites=len(read['two_foot']['disc on the foot']),
                lift_per_degC={reading: {step: quartiles(values) for step, values in steps.items()} for reading, steps in read.items()})


if __name__ == '__main__':
    torch.set_num_threads(1)
    RESULTS.write_text(json.dumps(C.plain(extent_readouts(REPORTED / 'lesions')), indent=1) + '\n')
    print('wrote', RESULTS)
