"""The model's outputs on the lesion reads: every read in a lesions build's cache (lesions/build.py) under one of the two
readings: the largest output over the toe rows and over the rest of the reading region, inside the lesion's zone and
anywhere on the foot, with the distance from the cell where it peaks to the lesion's center (alarm.net.toe_body).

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
from layer.cells import inaoe_pairs, person_folds
from lesions.build import stored_cells

WEIGHTS = REPORTED / 'weights'     # a folder of the fifteen seed nets per reading, scaled for it
COLUMNS = ['toe', 'body', 'toe_foot', 'body_foot', 'toe_peak_cm', 'body_peak_cm']


def fold_nets(folder, device, reader=UNet, reference=population_reference):
    """(seed nets per held-out fold, population reference per fold from its training feet) of a weights folder."""
    nets = {fold: load_nets(folder, fold, device, reader) for fold in range(N_FOLDS)}
    pairs, _ = inaoe_pairs()
    training = {fold: person_folds() != fold for fold in nets}
    return nets, {fold: reference(pairs['temp'][feet], pairs['mask'][feet], device) for fold, feet in training.items()}


def foot_scores(cells, folds, nets, populations, recipe, device):
    """COLUMNS of every read of one foot's cells (lesions.build.stored_cells), read by the given folds' nets."""
    scores = np.empty((len(cells['temp']), len(COLUMNS)))
    for ref in np.unique(cells['ref']):
        ref_temp, ref_mask = cells['ref_temp'][ref], cells['ref_mask'][ref]
        for cm in np.unique(cells['cm'][cells['ref'] == ref], axis=0):
            reads = np.flatnonzero((cells['ref'] == ref) & np.all(cells['cm'] == cm, 1))
            temp, mask = cells['temp'][reads], cells['mask'][reads]
            maps = fold_alarm_map({f: nets[f] for f in folds},
                                  {f: foot_planes(temp, mask, ref_temp, ref_mask, cm, populations[f], recipe, device) for f in folds})
            for read, output, target_mask in zip(reads, maps, mask):
                outputs = toe_body(output, scored_region(target_mask, ref_mask, recipe['reads_other_foot']), cells['zone'][read], cm)
                scores[read] = [outputs[column] for column in COLUMNS]
    return pd.DataFrame(scores, columns=COLUMNS)


def read_scores(tables, dataset, foot, reading, model, device):
    """foot_scores of one foot of a lesions build under one reading; model is fold_nets' nets and populations."""
    nets, populations = model
    folds = [person_folds()[foot]] if dataset == 'INAOE' else list(nets)
    scores = foot_scores(stored_cells(tables, foot, dataset), folds, nets, populations, READINGS[reading], device)
    return scores.assign(dataset=dataset, foot=foot, cache_row=np.arange(len(scores)))[['dataset', 'foot', 'cache_row', *COLUMNS]]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--reading', choices=list(READINGS), required=True)
    parser.add_argument('--tables', type=Path, required=True)
    parser.add_argument('--weights', type=Path, default=WEIGHTS)
    parser.add_argument('--device', default='cuda')
    a = parser.parse_args()
    torch.set_num_threads(int(os.environ.get('TORCH_THREADS', 1)))
    torch.backends.cudnn.allow_tf32 = False     # float32 convolutions on cuda, as the CPU computes them (TF32 moves scores by up to 0.003)
    model = fold_nets(a.weights / a.reading, a.device)
    feet = [path.stem.split('_') for path in sorted((a.tables / 'cache').glob('*.npz'))]
    out = a.tables / f'alarm_{a.reading}.csv'
    pd.concat([read_scores(a.tables, dataset, int(foot), a.reading, model, a.device) for dataset, foot in feet]).to_csv(out, index=False)
    print('wrote', out)
