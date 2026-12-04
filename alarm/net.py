"""The model on the measurement layer's cells. A U-Net reads the target foot's cells beside two references and returns at
every cell the rise in degC it attributes to a lesion, scaled by its own spread on held-out lesion-free feet. A foot
alarms when the largest output over its reading region reaches the threshold (comparison/criteria.py), and the cell of
that output is the mark.

Its eight input planes are the target's deviation from its own mean and its valid cells; the mirrored other foot's
deviation and valid cells; the per-cell mean and SD of that deviation over the lesion-free feet of the training folds;
and the cell size. In the toe rows the other foot is read as its largest valid cell within a window, because the layer
does not resolve single toes and a toe is compared with the other foot's toe wherever the atlas put it.

One set of weights gives two readings (configs/alarm.json): the two-foot reading takes the other foot's planes, the
one-foot reading sets them to zero. The model learns both because training zeroes them on a share of its items
(alarm/train.py). It is read over the layer's reading region (layer.cells.reading_region) of the cells both feet cover,
or with one foot of the target's own. With both feet it also alarms when the foot's mean is `whole_foot_c` above the other foot's.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from layer.cells import TOE_ROWS, reading_region

# The input planes by number: the target foot's deviation from its own mean (d) and its valid cells, the other foot's (r) and its valid cells, the
# mean and SD of other people's lesion-free feet (p), and the cell size in cm along and across the foot.
D, D_VALID, R, R_VALID, P_MEAN, P_SD, ROW_CM, COL_CM = range(8)
OTHER_FOOT, IN_PLANES = [R, R_VALID], 8
POPULATION_MIN_FEET = 20    # a cell enters the population reference only where this many feet cover it
CONFIG = json.loads(Path('configs/alarm.json').read_text())
READINGS = {reading: CONFIG['model'] | recipe for reading, recipe in CONFIG['readings'].items()}     # the recipe each is read by


def toe_tolerant(planes, window):
    """planes with the other foot read, in the toe rows, as its largest valid cell within window x window cells, and
    valid there wherever any cell of that window is."""
    other, other_valid = planes[:, R], planes[:, R_VALID] > 0
    largest = F.max_pool2d(torch.where(other_valid, other, torch.full_like(other, -1e3))[:, None], window, stride=1, padding=window // 2)[:, 0]
    near = F.max_pool2d(other_valid[:, None].float(), window, stride=1, padding=window // 2)[:, 0] > 0
    toes = torch.zeros_like(other_valid)
    toes[:, :TOE_ROWS] = True
    planes[:, R] = torch.where(toes & near, largest, other) * torch.where(toes, near, other_valid)
    planes[:, R_VALID] = torch.where(toes, near, other_valid).float()
    return planes


def population_reference(temp, mask, device):
    """(mean, SD) per cell of the deviation from each foot's own mean over the given feet' valid cells, zero on cells
    fewer than POPULATION_MIN_FEET feet cover."""
    temp = temp.astype(np.float64)
    deviation = np.where(mask, temp - (temp * mask).sum((1, 2), keepdims=True) / mask.sum((1, 2), keepdims=True), np.nan)
    covered = mask.sum(0) >= POPULATION_MIN_FEET
    mean, sd = np.nan_to_num(np.nanmean(deviation, 0)), np.nan_to_num(np.nanstd(deviation, 0))
    return tuple(torch.tensor(v * covered, dtype=torch.float32, device=device) for v in (mean, sd))


def pair_tensors(temp, mask, ref_temp, ref_mask, cell_cm, device='cpu'):
    """pair_planes' six arguments for a stack of reads of one target foot (numpy, n x cells) against one other foot and
    cell size."""
    n = len(temp)
    as_tensor = lambda v: torch.tensor(np.asarray(v, np.float32), device=device)
    return (as_tensor(temp), as_tensor(mask).bool(), as_tensor(np.repeat(ref_temp[None], n, 0)), as_tensor(np.repeat(ref_mask[None], n, 0)).bool(),
            as_tensor(np.full(n, cell_cm[0])), as_tensor(np.full(n, cell_cm[1])))


def foot_mean(values, valid):
    """The mean of a batch of maps over each foot's valid cells (1 and 0)."""
    return (values * valid).sum((-2, -1), keepdim=True) / valid.sum((-2, -1), keepdim=True)


def pair_planes(temp, mask, ref_temp, ref_mask, row_cm, col_cm):
    """Six planes per pair of feet, batch first: the target's deviation from its own mean over its valid cells, its valid
    cells, the other foot's deviation from its own mean, its valid cells, and the cell size in cm along and across (a
    small foot has small cells, so a lesion's size in cells depends on the foot)."""
    target_mask, other_mask = mask.float(), ref_mask.float()
    target, other = (temp - foot_mean(temp, target_mask)) * target_mask, (ref_temp - foot_mean(ref_temp, other_mask)) * other_mask
    size = torch.ones_like(target_mask)
    return torch.stack([target, target_mask, other, other_mask, size * row_cm[:, None, None], size * col_cm[:, None, None]], 1)


def alarm_planes(temp, mask, ref_temp, ref_mask, row_cm, col_cm, population, recipe):
    """The model's eight input planes of a batch of pairs (tensors, batch first) under one reading's recipe; population is
    population_reference's (mean, SD), read inside the target's valid cells."""
    planes = pair_planes(temp, mask, ref_temp, ref_mask, row_cm, col_cm)
    if recipe['reads_other_foot']:
        planes = toe_tolerant(planes, recipe['toe_window'])
    else:
        planes[:, OTHER_FOOT] = 0
    mean, sd = population
    d_valid = planes[:, D_VALID]
    return torch.cat([planes[:, :P_MEAN], (mean * d_valid)[:, None], (sd * d_valid)[:, None], planes[:, P_MEAN:]], 1)


def foot_planes(temp, mask, ref_temp, ref_mask, cell_cm, population, recipe, device='cpu'):
    """alarm_planes for a stack of reads of one target foot (numpy, n x cells) against one other foot and cell size."""
    return alarm_planes(*pair_tensors(temp, mask, ref_temp, ref_mask, cell_cm, device), population, recipe)


class UNet(nn.Module):
    """Four resolutions of two 3 x 3 convolutions each, with group normalization and SiLU, max pooling down and nearest
    upsampling with skip connections up; returns its output planes as a tuple."""
    pool = staticmethod(F.max_pool2d)

    @staticmethod
    def block(in_ch, out_ch):
        return nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.GroupNorm(8, out_ch), nn.SiLU(),
                             nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.GroupNorm(8, out_ch), nn.SiLU())

    def __init__(self, in_ch, width, out_ch):
        super().__init__()
        w = [width, width * 2, width * 4, width * 8]
        self.down = nn.ModuleList([self.block(in_ch, w[0]), self.block(w[0], w[1]), self.block(w[1], w[2]), self.block(w[2], w[3])])
        self.up = nn.ModuleList([self.block(w[3] + w[2], w[2]), self.block(w[2] + w[1], w[1]), self.block(w[1] + w[0], w[0])])
        self.head = nn.Conv2d(w[0], out_ch, 1)

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.down):
            x = block(x if i == 0 else self.pool(x, 2))
            skips.append(x)
        for block, skip in zip(self.up, reversed(skips[:-1])):
            x = block(torch.cat([F.interpolate(x, size=skip.shape[-2:], mode='nearest'), skip], 1))
        return self.head(x).unbind(1)


def load_nets(folder, fold, device, reader=UNet):
    """The seed nets of one fold in a weights folder: (net, scaling mean, scaling SD)."""
    nets = []
    for path in sorted(Path(folder).glob(f'net_fold{fold}_seed*.pt')):
        stored = torch.load(path, map_location=device, weights_only=False)
        net = reader(IN_PLANES, stored['weights']['head.weight'].shape[1], 1).to(device)
        net.load_state_dict(stored['weights'])
        nets.append((net.eval(), stored['mean'], stored['sd']))
    return nets


def predict(net, planes, chunk=128):
    return torch.cat([net(planes[k:k + chunk])[0] for k in range(0, len(planes), chunk)])


@torch.no_grad()
def alarm_map(nets, planes):
    """Seed-mean scaled output of nets on one stack of planes: (n, cells)."""
    return np.mean([((predict(net, planes) - mean) / sd).cpu().numpy() for net, mean, sd in nets], 0)


def fold_alarm_map(nets_by_fold, planes_by_fold):
    """alarm_map with each fold's nets reading its own planes (the population reference of its training folds), the
    folds weighted by their number of nets."""
    maps = [(alarm_map(nets_by_fold[fold], planes), len(nets_by_fold[fold])) for fold, planes in planes_by_fold.items()]
    return sum(m * k for m, k in maps) / sum(k for _, k in maps)


def scored_region(mask, ref_mask, reads_other_foot):
    return reading_region(mask & ref_mask if reads_other_foot else mask)
