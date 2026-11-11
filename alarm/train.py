"""Training of the learned alarm (alarm/net.py): the N101 recipe of lab/trained_detector_fair.fit_fold as
lab/layer_net.train ran it on layer v2 (N149), under a recipe of configs/alarm.json.

Hotspots are inserted into real lesion-free feet, and the net regresses the inserted rise a * h in degC by squared error
over the alarm region, with cells where h > SIGNAL_FLOOR weighing SIGNAL_WEIGHT so that the many zero cells do not shrink
faint peaks. Each training foot gets SHAPES_PER_FOOT unit hotspots: Gaussian sources of TRAIN_SOURCES cm FWHM at
TRAIN_DEPTHS mm through the layered bioheat profiles of detection.insert, at random alarm-region cells. Half of each
batch of BATCH feet is warmed, with amplitudes log-uniform in AMPLITUDE_RANGE; the rest stay lesion-free. Both groups of
INAOE subjects are used: the premise that INAOE's feet carry no hotspot is also the calibration's.

Per held-out fold of INAOE's five subject folds, SCALING_SHARE of the training subjects are held out of training, the
same for every seed; each net's output is centred and divided by its mean and SD over those subjects' lesion-free
diabetic alarm-region cells, so the seeds and folds share one scale. Seeds change the initialisation and the training
draws. AdamW, cosine learning rate, STEPS steps.

With camera_augmentation (a recipe choice, N171), part of every batch is read as if by another camera: both feet's
deviations from their own means times one gain, blurred inside each mask, given white noise; the rise is added after,
so the label is unchanged.

With regional_pattern (N209-N211, N219), a smooth lesion-free field is added to the target foot before the rise: a
toe-level offset, a heel-to-toe slope and a medial-to-lateral slope across the grid. Each of the three is present on
REGION_P of a batch, drawn separately, with a size uniform within its REGION_C limit times the recipe's value. It stands for the regional differences between a person's feet and between a foot and
the population, which a hotspot must not be confused with. With toe_sites, that share of a foot's hotspots is drawn from
its toe rows alone and the rest from the whole region, toe rows included, where about half of ulcers arise and the region's cells are few.

The tests (tests/test_alarm.py) check that a recipe without regional_pattern and toe_sites draws the lab's hotspot bank and batches and reaches the lab's
weights after a few steps on the CPU; the full training is not rerun, since GPU training is not bit-reproducible.
    gpu_queue: PYTHONPATH=. uv run python alarm/train.py --recipe two_foot|one_foot --out <dir> [--folds 0 ...] [--seeds 0 ...]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from alarm.net import WIDTH, alarm_planes, population_reference, predict
from data.inaoe import INAOE, load
from detection.alarms import EROSION_PX, alarm_region
from detection.detector import RUNS
from detection.footprint import layer_of, unit_shape
from detection.insert import hotspot_profiles
from layer.cells import TOE_ROWS
from mechanism.forward_filter import SEED
from reference.unet import UNet

LAYER_V2 = INAOE / 'derived_layer_v2'      # the frozen layer v2 build of the INAOE pairs (layer/cells.py --out)
TRAIN_SOURCES, TRAIN_DEPTHS = [0.75, 1.0, 1.25, 1.75, 2.0, 2.5, 3.0, 3.5], [1.5, 3.0, 6.0]
SHAPES_PER_FOOT = 48
BATCH = 32
AMPLITUDE_RANGE = (0.15, 5.0)
SIGNAL_WEIGHT, SIGNAL_FLOOR = 10.0, 0.1
SCALING_SHARE = 0.2
LEARNING_RATE, WEIGHT_DECAY = 1e-3, 1e-4
CAMERA_P, CAMERA_GAIN, CAMERA_NOISE_C = 0.8, (0.8, 1.4), 0.08   # share of a batch, deviation gain, white noise SD (degC)
BLUR_P, BLUR_CELLS = 0.3, (0.3, 1.0)                              # a blurrier camera: probability per batch, sigma in cells
REGION_P, REGION_C = 0.8, dict(toes=2.5, length=2.0, width=1.0)   # share of a batch per component; limits (degC) of the toe offset and of each slope's end-to-end difference over the grid, half of it at each edge
TOE_EDGE_CELLS = 3                                                # the toe offset fades over this many rows at TOE_ROWS


def hotspot_bank(pairs, scale, regions, rng, toe_sites=0.0):
    """Per foot, SHAPES_PER_FOOT unit hotspots of random source and depth at random cells of its alarm region; a share
    toe_sites of them is drawn from the region's toe-row cells alone."""
    profiles = hotspot_profiles(TRAIN_SOURCES, TRAIN_DEPTHS)
    bank = np.zeros((len(regions), SHAPES_PER_FOOT, *regions[0].shape), np.float16)
    for i, region in enumerate(regions):
        cells = np.argwhere(region)
        toes = cells[cells[:, 0] < TOE_ROWS]
        row_cm, col_cm = scale[i]
        for k in range(SHAPES_PER_FOOT):
            pool = toes if toe_sites and len(toes) and rng.random() < toe_sites else cells
            centre = tuple(pool[rng.integers(len(pool))])
            source, depth = TRAIN_SOURCES[rng.integers(len(TRAIN_SOURCES))], TRAIN_DEPTHS[rng.integers(len(TRAIN_DEPTHS))]
            bank[i, k] = unit_shape(centre, source, depth, layer_of(centre, region.shape), row_cm, col_cm, pairs['mask'][i], profiles)
    return bank


def masked_blur(deviation, mask, sigma):
    r = int(np.ceil(3 * sigma))
    k = torch.exp(-torch.arange(-r, r + 1, device=deviation.device, dtype=torch.float32) ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    conv = lambda v: torch.nn.functional.conv2d(torch.nn.functional.conv2d(v[:, None], k[None, None, :, None], padding=(r, 0)),
                                                k[None, None, None, :], padding=(0, r))[:, 0]
    return conv(deviation * mask) / conv(mask).clamp_min(1e-3)


def camera_augmented(rng, temp, mask, ref_temp, ref_mask):
    """Both feet of a batch read as if by another camera, with probability CAMERA_P per pair."""
    n, device = len(temp), temp.device
    on = torch.tensor(rng.random(n) < CAMERA_P, device=device)[:, None, None]
    gain = torch.tensor(np.exp(rng.uniform(*np.log(CAMERA_GAIN), n)), dtype=torch.float32, device=device)[:, None, None]
    noise = torch.tensor(rng.uniform(0, CAMERA_NOISE_C, n), dtype=torch.float32, device=device)[:, None, None]
    sigma = rng.uniform(*BLUR_CELLS) if rng.random() < BLUR_P else 0.0
    feet = []
    for t, m in [(temp, mask), (ref_temp, ref_mask)]:
        valid = m.float()
        mean = (t * valid).sum((-2, -1), keepdim=True) / valid.sum((-2, -1), keepdim=True).clamp_min(1)
        deviation = (t - mean) * gain
        if sigma:
            deviation = masked_blur(deviation, valid, sigma)
        feet.append(torch.where(on, mean + deviation + noise * torch.randn_like(deviation), t))
    return feet[0], feet[1]


def regional_pattern(rng, target, size):
    """target with a smooth lesion-free field: each of REGION_C's components on REGION_P of the feet, its limit times size."""
    n, (height, width) = len(target), target.shape[-2:]
    draw = lambda limit: torch.tensor(rng.uniform(-limit, limit, n) * size * (rng.random(n) < REGION_P), dtype=torch.float32, device=target.device)[:, None, None]
    row = torch.arange(height, dtype=torch.float32, device=target.device)[None, :, None]
    col = torch.arange(width, dtype=torch.float32, device=target.device)[None, None, :]
    return (target + draw(REGION_C['toes']) * torch.sigmoid((TOE_ROWS - row) / TOE_EDGE_CELLS) + draw(REGION_C['length']) * (row / (height - 1) - 0.5)
            + draw(REGION_C['width']) * (col / (width - 1) - 0.5))


def training_batch(rng, tensors, bank, regions, fit_feet, recipe, population):
    """One batch: (input planes, inserted rise, loss weight, alarm region)."""
    temp, mask, ref_temp, ref_mask, row_cm, col_cm = tensors
    idx = rng.choice(fit_feet, BATCH)
    h = torch.tensor(bank[idx, rng.integers(SHAPES_PER_FOOT, size=BATCH)].astype(np.float32), device=temp.device)
    warm = rng.random(BATCH) < 0.5
    amplitude = np.where(warm, np.exp(rng.uniform(*np.log(AMPLITUDE_RANGE), BATCH)), 0.0)
    a = torch.tensor(amplitude, dtype=torch.float32, device=temp.device)[:, None, None]
    target, other = temp[idx], ref_temp[idx]
    if recipe['camera_augmentation']:
        target, other = camera_augmented(rng, target, mask[idx], other, ref_mask[idx])
    if recipe.get('regional_pattern'):
        target = regional_pattern(rng, target, recipe['regional_pattern'])
    rise = a * h
    planes = alarm_planes(target + rise, mask[idx], other, ref_mask[idx], row_cm[idx], col_cm[idx], recipe, population)
    weight = 1 + (SIGNAL_WEIGHT - 1) * ((h > SIGNAL_FLOOR) & (a > 0)).float()
    return planes, rise, weight, regions[idx]


def fit_net(tensors, bank, regions, fit_feet, recipe, population, rng):
    net = UNet(in_ch=6, width=WIDTH, out_ch=1).to(tensors[0].device)
    optimizer = torch.optim.AdamW(net.parameters(), LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    steps = recipe['steps']
    for step in range(steps):
        planes, rise, weight, region = training_batch(rng, tensors, bank, regions, fit_feet, recipe, population)
        loss = (weight * (net(planes)[0] - rise) ** 2)[region].sum() / weight[region].sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        for group in optimizer.param_groups:
            group['lr'] = LEARNING_RATE * 0.5 * (1 + np.cos(np.pi * (step + 1) / steps))
        if (step + 1) % 1000 == 0:
            print(f'  step {step + 1} loss {loss.item():.4f}', flush=True)
    return net.eval()


@torch.no_grad()
def scaling(net, tensors, scaling_diabetic, regions, recipe, population):
    """Mean and SD of the net's output over the scaling subjects' lesion-free diabetic alarm-region cells."""
    temp, mask, ref_temp, ref_mask, row_cm, col_cm = tensors
    values = []
    for i in scaling_diabetic:
        planes = alarm_planes(temp[[i]], mask[[i]], ref_temp[[i]], ref_mask[[i]], row_cm[[i]], col_cm[[i]], recipe, population)
        cells = np.argwhere(regions[i])
        values.append(predict(net, planes)[:, cells[:, 0], cells[:, 1]].cpu().numpy()[0])
    values = np.concatenate(values)
    return values.mean(), values.std()


def fit_fold(fold, pairs, scale, folds, recipe, out, device):
    """The recipe's seed nets for one held-out fold, saved as net_fold{fold}_seed{seed}.pt with their scaling."""
    regions = np.array([alarm_region(m, r, EROSION_PX) for m, r in zip(pairs['mask'], pairs['ref_mask'])])
    tensors = [torch.tensor(np.asarray(v), device=device) for v in
               [pairs['temp'], pairs['mask'], pairs['ref_temp'], pairs['ref_mask'], scale[:, 0].astype(np.float32), scale[:, 1].astype(np.float32)]]
    training = np.where(folds != fold)[0]
    subjects = np.unique(pairs['subject'][training])
    scaling_subjects = np.random.default_rng([SEED, int(fold)]).choice(subjects, int(round(SCALING_SHARE * len(subjects))), replace=False)
    held_for_scaling = np.isin(pairs['subject'][training], scaling_subjects)
    fit_feet = training[~held_for_scaling]
    scaling_diabetic = [i for i in training[held_for_scaling] if pairs['group'][i] == 'DM']
    population = population_reference(pairs['temp'][training], pairs['mask'][training], device) if recipe['other_foot'] == 'population' else None
    for seed in recipe['seeds']:
        rng = np.random.default_rng([SEED, seed, int(fold)])
        torch.manual_seed(SEED + 100 * seed + int(fold))
        bank = hotspot_bank(pairs, scale, regions, rng, recipe.get('toe_sites', 0.0))
        net = fit_net(tensors, bank, torch.tensor(regions, device=device), fit_feet, recipe, population, rng)
        mean, sd = scaling(net, tensors, scaling_diabetic, regions, recipe, population)
        torch.save(dict(weights=net.state_dict(), mean=mean, sd=sd), Path(out) / f'net_fold{fold}_seed{seed}.pt')
        print(f'fold {fold} seed {seed}: scaling mean {mean:+.3f} SD {sd:.3f}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--recipe', choices=['two_foot', 'one_foot'], required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--folds', type=int, nargs='+', help='held-out folds to train (default: all five)')
    parser.add_argument('--seeds', type=int, nargs='+', help="seeds to train (default: the recipe's)")
    a = parser.parse_args()
    recipe = json.loads(Path('configs/alarm.json').read_text())[a.recipe]
    recipe['seeds'] = a.seeds or recipe['seeds']
    a.out.mkdir(parents=True, exist_ok=True)
    pairs, scale = load(LAYER_V2)
    folds = np.load(RUNS / 'null_maps.npz')['fold']
    for fold in a.folds or np.unique(folds):
        fit_fold(fold, pairs, scale, folds, recipe, a.out, a.device)
