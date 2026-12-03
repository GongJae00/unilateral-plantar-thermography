"""The model with one part taken away. Its recipe, folds, scaling and training draws are the model's (configs/alarm.json,
alarm/train.py), its zeroing of the other foot on half of each batch included, and one set of weights gives it the model's two readings.

  linear      without the nonlinearity: alarm.net.UNet's topology with the group normalizations and SiLUs removed and max pooling
              replaced by average pooling, so that the output is affine in the eight input planes (nearest upsampling and the skip
              concatenations are linear already). Such a product of linear maps has no normalization to hold its gain, and AdamW at
              the recipe's rate diverged on five of fifteen such fits, so the gradient's global norm is clipped (configs/detectors.json).
  no_people   without other people's lesion-free feet: the planes of their mean and SD are zero in training, in the scaling and in
              every read.

    uv run python -m detectors.ablations train linear|no_people --weights <folder> [--device cuda]
    OMP_NUM_THREADS=1 uv run python -m detectors.ablations score linear|no_people --out <folder> [--weights <folder>] [--tables <lesions build>]
`train` writes <folder>/two_foot and <folder>/one_foot, as alarm.train does. `score` writes <name>_scores.csv, the columns alarm/score.py
gives the model in each reading, on the build's lesion-free reads and its lesion reads at RISE, on the CPU.
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from alarm import score as S
from alarm.net import READINGS, UNet
from alarm.train import fit_fold
from data.inaoe import N_FOLDS, REPORTED
from layer.cells import inaoe_pairs, person_folds
from lesions.build import main_reads, stored_cells, stored_reads

READ_ARRAYS = ['temp', 'mask', 'zone', 'cm', 'ref']      # the stored arrays with one entry per read


class LinearUNet(UNet):
    """alarm.net.UNet, affine in its input."""
    pool = staticmethod(F.avg_pool2d)

    @staticmethod
    def block(in_ch, out_ch):
        return nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.Conv2d(out_ch, out_ch, 3, padding=1))


def no_people(temp, mask, device):
    """alarm.net.population_reference of nobody."""
    return torch.zeros(2, *temp.shape[1:], device=device).unbind()


ABLATIONS = dict(linear=dict(reader=LinearUNet), no_people=dict(reference=no_people))      # what each changes in training and in reading
TRAINING = dict(linear=json.loads(Path('configs/detectors.json').read_text())['linear_training'], no_people={})     # and in training alone


def train(name, out, device, folds=range(N_FOLDS)):
    """The recipe's seed nets of each held-out fold, saved in a folder of `out` per reading with that reading's scaling."""
    saved = {out / reading: recipe for reading, recipe in READINGS.items()}
    for folder in saved:
        folder.mkdir(parents=True, exist_ok=True)
    for fold in folds:
        fit_fold(fold, *inaoe_pairs(), person_folds(), READINGS['two_foot'], saved, device, **TRAINING[name], **ABLATIONS[name])


def hold_nets(name, weights):
    """Pool initializer: every scoring worker holds the nets once, not once per foot."""
    global MODELS
    MODELS = {reading: S.fold_nets(weights / reading, 'cpu', **ABLATIONS[name]) for reading in READINGS}


def foot_scores(name, directory, foot, rows):
    """The columns of alarm.score.foot_scores for the given cache rows of one INAOE foot, read by its own fold's nets."""
    cells = {array: values[rows] if array in READ_ARRAYS else values for array, values in stored_cells(directory, foot).items()}
    out = pd.DataFrame(dict(dataset='INAOE', foot=foot, cache_row=rows))
    for reading, recipe in READINGS.items():
        out = out.join(S.foot_scores(cells, [person_folds()[foot]], *MODELS[reading], recipe, 'cpu').add_prefix(f'{name}_{reading}_'))
    return out


def score(name, directory, reads, weights, workers):
    """The scores of the reads ({foot: cache rows}) of a lesions build, from the nets saved in `weights`."""
    with Pool(workers, initializer=hold_nets, initargs=(name, weights)) as pool:
        return pd.concat(pool.starmap(foot_scores, [(name, directory, foot, rows) for foot, rows in reads.items()], chunksize=1), ignore_index=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command', required=True)
    train_parser, score_parser = commands.add_parser('train'), commands.add_parser('score')
    for command in (train_parser, score_parser):
        command.add_argument('name', choices=list(ABLATIONS))
    train_parser.add_argument('--weights', type=Path, required=True)
    train_parser.add_argument('--device', default='cpu')
    score_parser.add_argument('--out', type=Path, required=True)
    score_parser.add_argument('--weights', type=Path)
    score_parser.add_argument('--tables', type=Path, default=REPORTED / 'lesions')
    score_parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == 'train':
        train(args.name, args.weights, args.device)
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        scores = score(args.name, args.tables, main_reads(stored_reads(args.tables)), args.weights or S.WEIGHTS / args.name, args.workers)
        scores.to_csv(args.out / f'{args.name}_scores.csv', index=False)
        print('wrote', args.out / f'{args.name}_scores.csv')
