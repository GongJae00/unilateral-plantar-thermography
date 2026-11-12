"""The learned alarm's readout on the lesion reads (the net stage of lab/lesion_v3.py): every read in a lesions build's
cache (lesions/build.py) scored on a recipe's saved nets, the largest output over the toe rows and over the rest of the
alarm region, inside the lesion's zone for a lesion read (alarm.net.toe_body), and the same over the whole region with
the distance from the cell where each output peaks to the lesion's centre (comparison.rules.peak_distance).

An INAOE foot is read by the seed nets of its own held-out fold, so no net has seen it; an external capture by every
fold's nets (15). A population-reference recipe reads each fold's nets against the reference of that fold's training
feet and averages over the nets. Reads that share an other foot and a cell size are scored as one stack.
Writes net_<nets folder>.csv (a two-foot recipe) or net_<nets folder>_one_foot.csv beside rows.csv: dataset, foot,
cache_row, toe, body, toe_foot, body_foot, toe_peak_cm, body_peak_cm, the tables comparison/criteria.py reads.
    PYTHONPATH=. uv run python -m alarm.score --recipe two_foot|one_foot --tables <lesions build dir> [--device cuda]
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from alarm.net import READS_OTHER_FOOT, alarm_map, fold_alarm_map, foot_planes, load_nets, population_reference, scored_region, toe_body
from alarm.train import LAYER_V2
from comparison.rules import peak_distance
from data.inaoe import load
from detection.detector import RUNS
from layer.cells import TOE_ROWS

DATA = Path(os.environ['RESEARCH_DATA_ROOT'])
FOLDS = np.load(RUNS / 'null_maps.npz')['fold']     # the INAOE pairs' subject folds, by pair row (the cache's foot number)
COLUMNS = ['toe', 'body', 'toe_foot', 'body_foot', 'toe_peak_cm', 'body_peak_cm']


def recipe_nets(recipe, device):
    """(nets per fold, population reference per fold or None) of a recipe in configs/alarm.json."""
    nets = {fold: load_nets(DATA / recipe['nets'], fold, device) for fold in np.unique(FOLDS)}
    if recipe['other_foot'] != 'population':
        return nets, None
    pairs, _ = load(LAYER_V2)
    return nets, {fold: population_reference(pairs['temp'][FOLDS != fold], pairs['mask'][FOLDS != fold], device) for fold in nets}


def foot_peaks(output, region, zone, cm):
    """{toe_foot, toe_peak_cm, body_foot, body_peak_cm} of one read: each output's largest value over the whole scored
    region and the distance from its cell to the lesion's centre, NaN for an output without cells."""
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
            if populations is None:
                maps = alarm_map([n for f in folds for n in nets[f]], foot_planes(temp, mask, ref_temp, ref_mask, cell_cm, recipe, device=device))
            else:
                maps = fold_alarm_map({f: nets[f] for f in folds},
                                      {f: foot_planes(temp, mask, ref_temp, ref_mask, cell_cm, recipe, populations[f], device) for f in folds})
            for i, (output, row) in enumerate(zip(maps, pick)):
                region, zone = scored_region(mask[i], ref_mask, recipe), cache['zone'][row]
                out['toe'][row], out['body'][row] = toe_body(output, region, zone)
                for column, value in foot_peaks(output, region, zone, cache['cm'][row]).items():
                    out[column][row] = value
    return out


def score(tables, recipe, device, feet=None):
    """The scores of every cached read (of the given (dataset, foot) only, when feet is set)."""
    nets, populations = recipe_nets(recipe, device)
    out = []
    for path in sorted((tables / 'cache').glob('*.npz')):
        dataset, foot = path.stem.split('_')
        if feet is not None and (dataset, int(foot)) not in feet:
            continue
        folds = [FOLDS[int(foot)]] if dataset == 'INAOE' else list(nets)
        scores = foot_scores(np.load(path), folds, nets, populations, recipe, device)
        out.append(pd.DataFrame(dict(dataset=dataset, foot=int(foot), cache_row=np.arange(len(scores['toe'])), **scores)))
    return pd.concat(out, ignore_index=True)


def table_name(recipe):
    return f"net_{Path(recipe['nets']).parent.name}{'' if recipe['other_foot'] in READS_OTHER_FOOT else '_one_foot'}.csv"


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--recipe', choices=['two_foot', 'one_foot'], required=True)
    parser.add_argument('--tables', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    a = parser.parse_args()
    torch.set_num_threads(int(os.environ.get('TORCH_THREADS', 1)))
    recipe = json.loads(Path('configs/alarm.json').read_text())[a.recipe]
    score(a.tables, recipe, a.device).to_csv(a.tables / table_name(recipe), index=False)
    print('wrote', a.tables / table_name(recipe))
