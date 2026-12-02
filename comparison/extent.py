"""How wide a warming the model still reads. A uniform disc of RISE is added to the cells of each lesion-free INAOE foot
with diabetes, centred where the two-foot reading region is farthest from the foot's outline, once in the forefoot's rows
and once in the heel's, and the model's output at the centre is read in each mode against the unwarmed foot's (its lift,
per degC of rise). A disc that outgrows the ring the model compares a spot with lifts it less, and one that covers much of
the foot also raises the mean that the model's inputs remove (alarm.net.net_inputs); `foot mean held` adds the same disc
after that centring, so the two causes separate.

Reads the cells comparison.criteria's tables cache and the model's nets, and writes results/extent.json:
    OMP_NUM_THREADS=1 uv run python -m comparison.extent
"""
import json
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

from alarm.net import alarm_map, foot_planes, scored_region
from alarm.score import FOLDS, recipe_nets
from comparison import criteria as C
from comparison.filters import load_cache
from comparison.references import BANDS

RESULTS = Path('results/extent.json')
RISE = C.AMPLITUDE
DIAMETERS_CM = [1, 2, 3, 4, 5, 6, 7, 8]
SITES = ['forefoot', 'heel']


def disc_distances(region, mask, cm):
    """Per site, the centre cell and every cell's distance from it in cm."""
    depth = ndimage.distance_transform_edt(np.pad(mask, 1), sampling=cm)[1:-1, 1:-1]     # background beyond the grid's edge too
    cells = np.indices(mask.shape)
    for site in SITES:
        band = np.zeros_like(region)
        band[BANDS[site]] = region[BANDS[site]]
        centre = np.unravel_index(np.where(band, depth, -1).argmax(), mask.shape)
        yield centre, np.hypot((cells[0] - centre[0]) * cm[0], (cells[1] - centre[1]) * cm[1])


def lifts(directory, recipes=C.ALARM):
    """{mode: {step: lift per site and diameter}} with the disc added before the foot is centred and after."""
    table = C.tables(directory, recipes)
    free = table[(table.dataset == 'INAOE') & (table.read == 'free') & table.person.isin(C.free_units(table, 'INAOE').person)]
    models = {mode: recipe_nets(recipe, 'cpu') for mode, recipe in recipes.items()}
    out = {mode: {'disc on the foot': [], 'foot mean held': []} for mode in recipes}
    for read in free.itertuples():
        cache, fold = load_cache(int(read.foot), directory), FOLDS[int(read.foot)]
        row, ref = read.cache_row, cache['ref'][read.cache_row]
        temp, mask, cm = cache['temp'][row], cache['mask'][row], cache['cm'][row]
        ref_temp, ref_mask = cache['ref_temp'][ref], cache['ref_mask'][ref]
        for centre, distance in disc_distances(scored_region(mask, ref_mask, recipes['two_foot']), mask, cm):
            discs = np.stack([RISE * (distance <= d / 2) * mask for d in [0, *DIAMETERS_CM]])
            discs[0] = 0
            for mode, recipe in recipes.items():
                nets, populations = models[mode]
                planes = foot_planes(temp + discs, np.repeat(mask[None], len(discs), 0), ref_temp, ref_mask, cm, recipe, populations[fold])
                held = planes.clone()
                held[:, 0] = planes[0, 0] + torch.tensor(discs, dtype=torch.float32)
                for step, stack in (('disc on the foot', planes), ('foot mean held', held)):
                    output = alarm_map(nets[fold], stack)[(slice(None), *centre)]
                    out[mode][step].append((output[1:] - output[0]) / RISE)
    return out


def extent_readouts(directory):
    quartiles = lambda values: {f'{d} cm': dict(zip(('q1', 'median', 'q3'), np.percentile(v, [25, 50, 75]))) for d, v in zip(DIAMETERS_CM, np.transpose(values))}
    read = lifts(directory)
    return dict(rise=RISE, sites=len(read['two_foot']['disc on the foot']),
                lift_per_degC={mode: {step: quartiles(values) for step, values in steps.items()} for mode, steps in read.items()})


if __name__ == '__main__':
    torch.set_num_threads(1)
    RESULTS.write_text(json.dumps(C.plain(extent_readouts(C.TABLES)), indent=1) + '\n')
    print('wrote', RESULTS)
