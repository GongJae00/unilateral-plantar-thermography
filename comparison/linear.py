"""The model made linear, read with one foot. The recipe, splits, scaling and training draws of the one net
(configs/alarm.json, alarm/train.py) are unchanged, its zeroing of the other foot on half of each batch included; only
the reader differs: alarm.net.UNet's topology with the group normalisations and SiLUs removed and max pooling replaced
by average pooling, so that the output is affine in the eight input planes (nearest upsampling and the skip
concatenations are linear already). Such a product of linear maps has no normalisation to hold its gain, and AdamW at
the recipe's rate diverged on five of fifteen such fits, so the gradient's global norm is clipped at CLIP_NORM before
each step.

The alarm of alarm.score reads the saved nets (the folder `train` wrote, net_fold<fold>_seed<seed>.pt) on the CPU, on
every lesion-free read and +2 degC lesion read of comparison.criteria.TABLES; the reads are scored as alarm.score scores
a lesions build, on the cache rows of the paper's comparisons alone.

    PYTHONPATH=. uv run python -m comparison.linear train --out <folder> [--device cuda]
    PYTHONPATH=. OMP_NUM_THREADS=1 uv run python -m comparison.linear score --weights <folder> --out <folder>

`score` writes linear_scores.csv, columns linear_toe, linear_body, linear_toe_foot, linear_body_foot,
linear_toe_peak_cm, linear_body_peak_cm; comparison.lesion_free compare reads it against the one-foot mode.
"""
import argparse
from multiprocessing import Pool
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim.optimizer import register_optimizer_step_pre_hook

import alarm.net
import alarm.train
from alarm import score as S
from comparison import criteria as C
from comparison.filters import foot_reads, load_cache
from data.inaoe import load
from layer.cells import FROZEN_V2, frozen_folds

CLIP_NORM = 1.0
READ_ARRAYS = ['temp', 'mask', 'zone', 'cm', 'ref']      # the cache's arrays with one entry per read
TRAINED, RECIPE = C.ALARM['two_foot'], C.ALARM['one_foot']     # trained as the one net is, scaled and read in its one-foot mode


class LinearUNet(nn.Module):
    """alarm.net.UNet's topology, affine in its input (linear, plus the response to zero input): two 3 x 3 convolutions per resolution, average pooling down,
    nearest upsampling with skip connections up, a 1 x 1 head."""

    def __init__(self, in_ch, width, out_ch):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.Conv2d(o, o, 3, padding=1))

        w = [width, width * 2, width * 4, width * 8]
        self.down = nn.ModuleList([block(in_ch, w[0]), block(w[0], w[1]), block(w[1], w[2]), block(w[2], w[3])])
        self.up = nn.ModuleList([block(w[3] + w[2], w[2]), block(w[2] + w[1], w[1]), block(w[1] + w[0], w[0])])
        self.head = nn.Conv2d(w[0], out_ch, 1)

    def forward(self, x):
        skips = []
        for i, b in enumerate(self.down):
            x = b(x if i == 0 else F.avg_pool2d(x, 2))
            skips.append(x)
        for b, s in zip(self.up, reversed(skips[:-1])):
            x = b(torch.cat([F.interpolate(x, size=s.shape[-2:], mode='nearest'), s], 1))
        return self.head(x).unbind(1)


def clip_gradient_norm(optimiser, args, kwargs):
    """Step pre-hook: the gradient's global norm is clipped at CLIP_NORM before the optimiser's step."""
    torch.nn.utils.clip_grad_norm_([p for group in optimiser.param_groups for p in group['params']], CLIP_NORM)


def train(out, device, recipe=TRAINED, folds=None):
    """The recipe's seed nets of each held-out fold, trained by alarm.train.fit_fold with the linear reader and the
    clipped gradient norm, both lent to alarm.train for the call, and saved in `out` with the one-foot mode's scaling."""
    pairs, scale = load(FROZEN_V2)
    fold_of_pair = frozen_folds()
    # the pinned modules take no net argument: alarm.train builds its net by the name UNet, alarm.net.load_nets (read_nets) too
    with mock.patch.object(alarm.train, 'UNet', LinearUNet), register_optimizer_step_pre_hook(clip_gradient_norm):
        for fold in np.unique(fold_of_pair) if folds is None else folds:
            alarm.train.fit_fold(fold, pairs, scale, fold_of_pair, recipe, {out: RECIPE}, device)


def read_nets(weights):
    """(nets per fold, population reference per fold or None) of the nets saved in `weights`; alarm.net.load_nets builds
    them by the name UNet, which is replaced for the call like alarm.train's."""
    with mock.patch.object(alarm.net, 'UNet', LinearUNet):
        return S.recipe_nets(RECIPE | {'nets': str(weights.resolve())}, 'cpu')   # recipe_nets reads RUNS / nets


def hold_nets(nets, populations):
    """Pool initializer: every scoring worker holds the nets once, not once per foot."""
    global NETS, POPULATIONS
    NETS, POPULATIONS = nets, populations


def foot_scores(foot, rows):
    """The alarm's columns for the given cache rows of one INAOE foot, read by the nets of the foot's own fold."""
    cache = load_cache(foot)
    reads = {key: values[rows] if key in READ_ARRAYS else values for key, values in cache.items()}
    scores = S.foot_scores(reads, [S.FOLDS[foot]], NETS, POPULATIONS, RECIPE, 'cpu')
    return pd.DataFrame(dict(dataset='INAOE', foot=foot, cache_row=rows, **{f'linear_{column}': values for column, values in scores.items()}))


def score(reads, weights, workers):
    """The scores of the reads ({foot: cache rows}) on the CPU, from the nets saved in `weights`."""
    nets, populations = read_nets(weights)
    with Pool(workers, initializer=hold_nets, initargs=(nets, populations)) as pool:
        return pd.concat(pool.starmap(foot_scores, reads.items(), chunksize=1), ignore_index=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command', required=True)
    train_parser = commands.add_parser('train')
    train_parser.add_argument('--out', type=Path, required=True)
    train_parser.add_argument('--device', default='cpu')
    score_parser = commands.add_parser('score')
    score_parser.add_argument('--weights', type=Path, required=True)
    score_parser.add_argument('--out', type=Path, required=True)
    score_parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == 'train':
        train(args.out, args.device)
    else:
        reads = {foot: rows for foot, (rows, _) in foot_reads(C.tables(C.TABLES)).items()}
        score(reads, args.weights, args.workers).to_csv(args.out / 'linear_scores.csv', index=False)
