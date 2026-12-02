"""The model made linear, read with one foot. Its recipe, folds, scaling and training draws are the model's
(configs/alarm.json, alarm/train.py), its zeroing of the other foot on half of each batch included. Only the reader
differs: alarm.net.UNet's topology with the group normalizations and SiLUs removed and max pooling replaced by average
pooling, so that the output is affine in the eight input planes (nearest upsampling and the skip concatenations are linear
already). Such a product of linear maps has no normalization to hold its gain, and AdamW at the recipe's rate diverged on
five of fifteen such fits, so the gradient's global norm is clipped at configs/detectors.json's clip_norm.

    uv run python -m detectors.linear train --weights <folder> [--device cuda]
    OMP_NUM_THREADS=1 uv run python -m detectors.linear score --out <folder> [--weights <folder>] [--tables <lesions build>]
`score` writes linear_scores.csv, the columns alarm/score.py gives the model, on the build's lesion-free reads and its
lesion reads at RISE, on the CPU.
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

CLIP_NORM = json.loads(Path('configs/detectors.json').read_text())['detectors']['linear']['clip_norm']
READ_ARRAYS = ['temp', 'mask', 'zone', 'cm', 'ref']      # the stored arrays with one entry per read


class LinearUNet(UNet):
    """alarm.net.UNet, affine in its input."""
    pool = staticmethod(F.avg_pool2d)

    @staticmethod
    def block(in_ch, out_ch):
        return nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.Conv2d(out_ch, out_ch, 3, padding=1))


def train(out, device, folds=range(N_FOLDS)):
    """The recipe's seed nets of each held-out fold, saved in `out` with the one-foot reading's scaling."""
    pairs, scale = inaoe_pairs()
    for fold in folds:
        fit_fold(fold, pairs, scale, person_folds(), READINGS['two_foot'], {out: READINGS['one_foot']}, device, LinearUNet, CLIP_NORM)


def hold_nets(weights):
    """Pool initializer: every scoring worker holds the nets once, not once per foot."""
    global NETS, POPULATIONS
    NETS, POPULATIONS = S.fold_nets(weights, 'cpu', LinearUNet)


def foot_scores(directory, foot, rows):
    """The columns of alarm.score.foot_scores for the given cache rows of one INAOE foot, read by its own fold's nets."""
    cells = {name: values[rows] if name in READ_ARRAYS else values for name, values in stored_cells(directory, foot).items()}
    scores = S.foot_scores(cells, [person_folds()[foot]], NETS, POPULATIONS, READINGS['one_foot'], 'cpu')
    return pd.DataFrame(dict(dataset='INAOE', foot=foot, cache_row=rows)).join(scores.add_prefix('linear_'))


def score(directory, reads, weights, workers):
    """The scores of the reads ({foot: cache rows}) of a lesions build, from the nets saved in `weights`."""
    with Pool(workers, initializer=hold_nets, initargs=(weights,)) as pool:
        return pd.concat(pool.starmap(foot_scores, [(directory, foot, rows) for foot, rows in reads.items()], chunksize=1), ignore_index=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command', required=True)
    train_parser, score_parser = commands.add_parser('train'), commands.add_parser('score')
    train_parser.add_argument('--weights', type=Path, required=True)
    train_parser.add_argument('--device', default='cpu')
    score_parser.add_argument('--out', type=Path, required=True)
    score_parser.add_argument('--weights', type=Path, default=S.WEIGHTS / 'linear')
    score_parser.add_argument('--tables', type=Path, default=REPORTED / 'lesions')
    score_parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == 'train':
        args.weights.mkdir(parents=True, exist_ok=True)
        train(args.weights, args.device)
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        score(args.tables, main_reads(stored_reads(args.tables)), args.weights, args.workers).to_csv(args.out / 'linear_scores.csv', index=False)
        print('wrote', args.out / 'linear_scores.csv')
