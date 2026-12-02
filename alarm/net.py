"""The learned alarm on the measurement layer's cells. A U-Net reads the target foot's cells and a reference for them,
and returns at every cell the rise in degC it attributes to a hotspot, scaled by its own spread on held-out lesion-free
feet. A foot alarms when the largest output over its toe rows, or over the rest of its reading region, reaches that
output's threshold (alarm/thresholds.py): the toe cells are noisier and would otherwise raise the one threshold every
site shares.

The reference is a recipe's choice ('other_foot'). The alarm (configs/alarm.json) is one net read in two modes:
  kept          eight planes: toe_tolerant's six (below), with the population's mean and SD (as population gives them)
                inserted as planes 4-5; the two-foot mode, when the other foot is imaged;
  dropped       the same eight with the other foot's planes zero; the one-foot mode. The net learns both because
                training zeroes the other foot's planes on a share of its items (alarm/train.py).
The stock pair, the two nets the one net replaced and the rival detectors were built from (configs/alarm.json
'stock'), reads one each of:
  plain         the other foot on the same cells, as net_inputs gives it;
  toe_tolerant  the same, but in the toe rows the other foot is read as its warmest valid cell within a toe_window wide
                square, because the layer does not resolve single toes and a toe is compared with the other foot's
                toe wherever the atlas put it;
  zeroed        no other foot: its two planes are zero, for a patient with one foot;
  population    no other foot: its planes hold, per cell, the mean and SD of the deviation from the foot's own mean over
                the training folds' INAOE feet, inside the target's own valid cells.
The net is read over the layer's reading region (layer.cells.reading_region) of the target's own valid cells, or with
the other foot of the cells both feet cover; it was trained with its loss over the wider region of alarm/train.py.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from layer.cells import TOE_ROWS, reading_region

OTHER_FOOT = [2, 3]         # the input planes of the other foot: its deviation and its valid cells
MODES = ('kept', 'dropped')     # the one net's references: eight planes, the other foot's two kept or zeroed
READS_OTHER_FOOT = {'plain', 'toe_tolerant', 'kept'}
READS_POPULATION = {'population', *MODES}
POPULATION_MIN_FEET = 20    # a cell enters the population reference only where this many feet cover it
SEEDS = [0, 1, 2]
WIDTH = 16


def mode_recipes(config):
    """configs/alarm.json's two reading modes of the one net as complete recipes: the net's own recipe ('alarm') with
    each mode's keys (the other foot kept or dropped, the toe share, the folder of the weights scaled for the mode)."""
    return {mode: config['alarm'] | config[mode] for mode in ['two_foot', 'one_foot']}


def toe_tolerant(planes, window):
    """planes with the other foot read, in the toe rows, as its warmest valid cell within window x window cells, and
    valid there wherever any cell of that window is."""
    other, other_valid = planes[:, 2], planes[:, 3] > 0
    warmest = F.max_pool2d(torch.where(other_valid, other, torch.full_like(other, -1e3))[:, None], window, stride=1, padding=window // 2)[:, 0]
    near = F.max_pool2d(other_valid[:, None].float(), window, stride=1, padding=window // 2)[:, 0] > 0
    toes = torch.zeros_like(other_valid)
    toes[:, :TOE_ROWS] = True
    planes[:, 2] = torch.where(toes & near, warmest, other) * torch.where(toes, near, other_valid)
    planes[:, 3] = torch.where(toes, near, other_valid).float()
    return planes


def population_reference(temp, mask, device):
    """(mean, SD) per cell of the deviation from each foot's own mean over the given feet' valid cells, zero on cells
    fewer than POPULATION_MIN_FEET feet cover."""
    temp = temp.astype(np.float64)
    deviation = np.where(mask, temp - (temp * mask).sum((1, 2), keepdims=True) / mask.sum((1, 2), keepdims=True), np.nan)
    covered = mask.sum(0) >= POPULATION_MIN_FEET
    mean, sd = np.nan_to_num(np.nanmean(deviation, 0)), np.nan_to_num(np.nanstd(deviation, 0))
    return tuple(torch.tensor(v * covered, dtype=torch.float32, device=device) for v in (mean, sd))


def net_inputs(temp, mask, ref_temp, ref_mask, row_cm, col_cm):
    """The learned alarm's six input planes per pair, batch first: the target's deviation from its own mean over its
    valid cells, its valid cells, the other foot's deviation from its own mean, its valid cells, and the cell size in
    cm along and across (a small foot has small cells, so a lesion's size in cells depends on the foot)."""
    target_mask, other_mask = mask.float(), ref_mask.float()
    target = (temp - (temp * target_mask).sum((-2, -1), keepdim=True) / target_mask.sum((-2, -1), keepdim=True)) * target_mask
    other = (ref_temp - (ref_temp * other_mask).sum((-2, -1), keepdim=True) / other_mask.sum((-2, -1), keepdim=True)) * other_mask
    size = torch.ones_like(target_mask)
    return torch.stack([target, target_mask, other, other_mask, size * row_cm[:, None, None], size * col_cm[:, None, None]], 1)


def alarm_planes(temp, mask, ref_temp, ref_mask, row_cm, col_cm, recipe, population=None):
    """The input planes of a batch of pairs (tensors, batch first) under the recipe's reference."""
    planes = net_inputs(temp, mask, ref_temp, ref_mask, row_cm, col_cm)
    if recipe['other_foot'] in MODES:
        if recipe['other_foot'] == 'kept':
            planes = toe_tolerant(planes, recipe['toe_window'])
        else:
            planes[:, OTHER_FOOT] = 0
        mean, sd = population
        return torch.cat([planes[:, :4], (mean * planes[:, 1])[:, None], (sd * planes[:, 1])[:, None], planes[:, 4:]], 1)
    if recipe['other_foot'] == 'toe_tolerant':
        return toe_tolerant(planes, recipe['toe_window'])
    if recipe['other_foot'] == 'zeroed':
        planes[:, OTHER_FOOT] = 0
    if recipe['other_foot'] == 'population':
        mean, sd = population
        planes[:, 2], planes[:, 3] = mean * planes[:, 1], sd * planes[:, 1]
    return planes


def foot_planes(temp, mask, ref_temp, ref_mask, cell_cm, recipe, population=None, device='cpu'):
    """alarm_planes for a stack of reads of one target foot (numpy, n x cells) against one other foot and cell size."""
    n = len(temp)
    as_tensor = lambda v: torch.tensor(np.asarray(v, np.float32), device=device)
    return alarm_planes(as_tensor(temp), as_tensor(mask).bool(), as_tensor(np.repeat(ref_temp[None], n, 0)), as_tensor(np.repeat(ref_mask[None], n, 0)).bool(),
                        as_tensor(np.full(n, cell_cm[0])), as_tensor(np.full(n, cell_cm[1])), recipe, population)


class UNet(nn.Module):
    """Four resolutions of two 3 x 3 convolutions each, with group normalisation and SiLU, max pooling down and nearest
    upsampling with skip connections up; returns its output planes as a tuple."""

    def __init__(self, in_ch, width, out_ch):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU())
        w = [width, width * 2, width * 4, width * 8]
        self.down = nn.ModuleList([block(in_ch, w[0]), block(w[0], w[1]), block(w[1], w[2]), block(w[2], w[3])])
        self.up = nn.ModuleList([block(w[3] + w[2], w[2]), block(w[2] + w[1], w[1]), block(w[1] + w[0], w[0])])
        self.head = nn.Conv2d(w[0], out_ch, 1)

    def forward(self, x):
        skips = []
        for i, b in enumerate(self.down):
            x = b(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        for b, s in zip(self.up, reversed(skips[:-1])):
            x = b(torch.cat([F.interpolate(x, size=s.shape[-2:], mode='nearest'), s], 1))
        return self.head(x).unbind(1)


def load_nets(folder, fold, device):
    """The seed nets of one fold in a weights folder: (net, scaling mean, scaling SD). The input width is read from the
    first convolution."""
    nets = []
    for seed in SEEDS:
        stored = torch.load(Path(folder) / f'net_fold{fold}_seed{seed}.pt', map_location=device, weights_only=False)
        first = next(w for w in stored['weights'].values() if w.ndim == 4)
        net = UNet(in_ch=first.shape[1], width=WIDTH, out_ch=1).to(device)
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


def scored_region(mask, ref_mask, recipe):
    return reading_region(mask & ref_mask if recipe['other_foot'] in READS_OTHER_FOOT else mask)


def toe_body(output, region, zone=None):
    """The largest output over the toe rows and over the rest of the region (inside a lesion's zone when one is
    given): the alarm's two statistics."""
    toes = np.zeros_like(region)
    toes[:TOE_ROWS] = True
    keep = region if zone is None else region & zone
    return output[keep & toes].max(initial=-np.inf), output[keep & ~toes].max(initial=-np.inf)
