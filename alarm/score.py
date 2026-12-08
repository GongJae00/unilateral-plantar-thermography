"""The model's output on the lesion reads: for every read in a lesions build's cache (lesions/planting/build.py) and each of the two readings,
the largest output over the reading region with the distance from its cell to the lesion, and how much warmer the foot is as a whole
(alarm/whole_foot.py): with one foot than its own pattern leads one to expect, with both than the other foot.

An INAOE foot is read by the seed nets of its own held-out fold, so no net has seen its person; another camera's foot by
every fold's nets (15). Each fold's nets are read against the lesion-free feet of that fold's training people, and so is the foot's
pattern. Writes model.csv beside rows.csv: dataset, foot, cache_row, and <reading>, <reading>_cm and <reading>_whole_c for each reading.
    uv run python -m alarm.score --tables <lesions build> [--device cuda]
"""
import argparse
import os
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from alarm.net import READINGS, UNet, fold_alarm_map, foot_planes, load_nets, population_reference, scored_region
from alarm.whole_foot import above_other, above_pattern, pattern_reference
from data.layer.cells import inaoe_pairs, person_folds
from data.sets.inaoe import N_FOLDS, REPORTED
from lesions.planting.build import stored_cells
from lesions.planting.placement import map_peak

WEIGHTS = REPORTED / 'weights'     # a folder of the fifteen seed nets per reading, scaled for it


def fold_nets(folder, device, reader=UNet, reference=population_reference):
    """(seed nets per held-out fold, population reference per fold from its training feet) of a weights folder."""
    nets = {fold: load_nets(folder, fold, device, reader) for fold in range(N_FOLDS)}
    pairs, _ = inaoe_pairs()
    training = {fold: person_folds() != fold for fold in nets}
    return nets, {fold: reference(pairs['temp'][feet], pairs['mask'][feet], device) for fold, feet in training.items()}


def foot_scores(cells, folds, nets, populations, reading, device):
    """The largest output of every read of one foot's cells (lesions.planting.build.stored_cells) and its distance to the lesion in cm, in the
    columns <reading> and <reading>_cm, read by the given folds' nets."""
    recipe, scores = READINGS[reading], np.empty((len(cells['temp']), 2))
    for ref in np.unique(cells['ref']):
        ref_temp, ref_mask = cells['ref_temp'][ref], cells['ref_mask'][ref]
        for cm in np.unique(cells['cm'][cells['ref'] == ref], axis=0):
            reads = np.flatnonzero((cells['ref'] == ref) & np.all(cells['cm'] == cm, 1))
            temp, mask = cells['temp'][reads], cells['mask'][reads]
            maps = fold_alarm_map(nets, {f: foot_planes(temp, mask, ref_temp, ref_mask, cm, populations[f], recipe, device) for f in folds})
            for read, output, target_mask in zip(reads, maps, mask):
                region = scored_region(target_mask, ref_mask, recipe['reads_other_foot'])
                scores[read] = map_peak(np.where(region, output, -np.inf), cells['zone'][read], cm)
    return pd.DataFrame(scores, columns=[reading, f'{reading}_cm'])


@cache
def pattern_references():
    """alarm.whole_foot's reference of each fold, from the lesion-free feet of its training people."""
    pairs, _ = inaoe_pairs()
    return {fold: pattern_reference(pairs['temp'][feet], pairs['mask'][feet]) for fold in range(N_FOLDS) for feet in [person_folds() != fold]}


def whole_foot(cells, folds):
    """How much warmer the foot is as a whole in every read of one foot's cells, for each reading, in the columns <reading>_whole_c."""
    alone = np.mean([above_pattern(cells['temp'], cells['mask'], pattern_references()[fold]) for fold in folds], 0)
    return dict(one_foot_whole_c=alone, two_foot_whole_c=above_other(cells))


def read_scores(tables, dataset, foot, models, device):
    """One foot of a lesions build in every reading of `models`, {reading: fold_nets' nets and populations}."""
    cells = stored_cells(tables, foot, dataset)
    folds = [person_folds()[foot]] if dataset == 'INAOE' else range(N_FOLDS)
    keys = pd.DataFrame(dict(dataset=dataset, foot=foot, cache_row=np.arange(len(cells['temp']))) | whole_foot(cells, folds))
    return keys.join([foot_scores(cells, folds, *model, reading, device) for reading, model in models.items()])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tables', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    a = parser.parse_args()
    torch.set_num_threads(int(os.environ.get('TORCH_THREADS', 1)))
    torch.backends.cudnn.allow_tf32 = False     # float32 convolutions on cuda, as the CPU computes them (TF32 moves scores by up to 0.003)
    models = {reading: fold_nets(WEIGHTS / reading, a.device) for reading in READINGS}
    feet = [path.stem.split('_') for path in sorted((a.tables / 'cache').glob('*.npz'))]
    pd.concat([read_scores(a.tables, dataset, int(foot), models, a.device) for dataset, foot in feet]).to_csv(a.tables / 'model.csv', index=False)
    print('wrote', a.tables / 'model.csv')
