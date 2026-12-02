"""The model's outputs on the lesion reads: every read in a lesions build's cache (lesions/build.py) under one of the two
readings, the largest output over the toe rows and over the rest of the reading region, inside the lesion's zone for a
lesion read (alarm.net.toe_body), and the same over the whole region with the distance from the cell where each output
peaks to the lesion's center (lesions.placement.peak_distance).

An INAOE foot is read by the seed nets of its own held-out fold, so no net has seen its person; another camera's foot by
every fold's nets (15). Each fold's nets are read against the lesion-free feet of that fold's training people. Writes
alarm_<reading>.csv beside rows.csv: dataset, foot, cache_row, toe, body, toe_foot, body_foot, toe_peak_cm, body_peak_cm.
    uv run python -m alarm.score --reading two_foot|one_foot --tables <lesions build> [--weights <folder>] [--device cuda]
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from alarm.net import READINGS, UNet, fold_alarm_map, foot_planes, load_nets, population_reference, scored_region, toe_body
from data.inaoe import N_FOLDS, REPORTED
from layer.cells import TOE_ROWS, inaoe_pairs, person_folds
from lesions.placement import peak_distance

WEIGHTS = REPORTED / 'weights'     # a folder of the fifteen seed nets per reading, scaled for it
COLUMNS = ['toe', 'body', 'toe_foot', 'body_foot', 'toe_peak_cm', 'body_peak_cm']


def fold_nets(folder, device, reader=UNet):
    """(seed nets per held-out fold, population reference per fold from its training feet) of a weights folder."""
    nets = {fold: load_nets(folder, fold, device, reader) for fold in range(N_FOLDS)}
    pairs, _ = inaoe_pairs()
    training = {fold: person_folds() != fold for fold in nets}
    return nets, {fold: population_reference(pairs['temp'][feet], pairs['mask'][feet], device) for fold, feet in training.items()}


def foot_peaks(output, region, zone, cm):
    """{toe_foot, toe_peak_cm, body_foot, body_peak_cm} of one read: each output's largest value over the whole scored
    region and the distance from its cell to the lesion's center, NaN for an output without cells."""
    toes = np.zeros_like(region)
    toes[:TOE_ROWS] = True
    out = {}
    for channel, cells in [('toe', region & toes), ('body', region & ~toes)]:
        values = np.where(cells, output, -np.inf)
        peak = np.unravel_index(values.argmax(), values.shape)
        out |= {f'{channel}_foot': values[peak], f'{channel}_peak_cm': peak_distance(peak, zone, cm) if cells.any() else np.nan}
    return out


def foot_scores(cache, folds, nets, populations, recipe, device):
    """{column: value per read} of every read of one foot's cache, read by the given folds' nets (COLUMNS)."""
    cache = dict(cache)   # an NpzFile decompresses a whole array on every access
    n = len(cache['temp'])
    out = {c: np.full(n, np.nan if c.endswith('_cm') else -np.inf) for c in COLUMNS}
    for ref in np.unique(cache['ref']):
        ref_temp, ref_mask = cache['ref_temp'][ref], cache['ref_mask'][ref]
        for cell_cm in np.unique(cache['cm'][cache['ref'] == ref], axis=0):
            pick = np.where((cache['ref'] == ref) & np.all(cache['cm'] == cell_cm, 1))[0]
            temp, mask = cache['temp'][pick], cache['mask'][pick]
            maps = fold_alarm_map({f: nets[f] for f in folds},
                                  {f: foot_planes(temp, mask, ref_temp, ref_mask, cell_cm, populations[f], recipe, device) for f in folds})
            for i, (output, row) in enumerate(zip(maps, pick)):
                region, zone = scored_region(mask[i], ref_mask, recipe['reads_other_foot']), cache['zone'][row]
                out['toe'][row], out['body'][row] = toe_body(output, region, zone)
                for column, value in foot_peaks(output, region, zone, cache['cm'][row]).items():
                    out[column][row] = value
    return out


def score(tables, reading, device, weights=WEIGHTS, feet=None):
    """The scores of every cached read (of the given (dataset, foot) only, when feet is set)."""
    nets, populations = fold_nets(weights / reading, device)
    out = []
    for path in sorted((tables / 'cache').glob('*.npz')):
        dataset, foot = path.stem.split('_')
        if feet is not None and (dataset, int(foot)) not in feet:
            continue
        folds = [person_folds()[int(foot)]] if dataset == 'INAOE' else list(nets)
        scores = foot_scores(np.load(path), folds, nets, populations, READINGS[reading], device)
        out.append(pd.DataFrame(dict(dataset=dataset, foot=int(foot), cache_row=np.arange(len(scores['toe'])), **scores)))
    return pd.concat(out, ignore_index=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--reading', choices=list(READINGS), required=True)
    parser.add_argument('--tables', type=Path, required=True)
    parser.add_argument('--weights', type=Path, default=WEIGHTS)
    parser.add_argument('--device', default='cuda')
    a = parser.parse_args()
    torch.set_num_threads(int(os.environ.get('TORCH_THREADS', 1)))
    torch.backends.cudnn.allow_tf32 = False     # float32 convolutions on cuda, as the CPU computes them (TF32 moves scores by up to 0.003)
    out = a.tables / f'alarm_{a.reading}.csv'
    score(a.tables, a.reading, a.device, a.weights).to_csv(out, index=False)
    print('wrote', out)
