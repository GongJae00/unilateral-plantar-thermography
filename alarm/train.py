"""Training of the model (alarm/net.py) on the measurement layer's INAOE cells, under configs/alarm.json.

Pre-ulcerative lesions of lesions/law.py are planted into real lesion-free feet (the training build of lesions/build.py), each at a
fresh peak rise, log-uniform over the build's range, every time it is drawn, so that faint and strong lesions of every shape are
equally common. The net regresses the lesion's warmth in degC at every cell. The squared error is taken over the alarm region, every
cell weighing 1, and the cells where the warmth exceeds SIGNAL_FLOOR of its peak share LESION_WEIGHT more. A lesion thus weighs the
same whichever its area, and the many cells without warmth do not shrink faint or small peaks.
Half of each batch of BATCH feet is warmed. The cooling of a lesion's callus stays on the other half, so that a cool patch is no sign
of a lesion. INAOE's people with and without diabetes are both used.

One set of weights gives two readings (alarm/net.py). On other_foot_dropout of each batch's items the other foot's two
planes are zero, so that the weights read a foot with or without its pair (ModDrop, Neverova et al. 2016), and those items are
trained over the target foot's own cells. Each reading gets its own scaling and file.

Part of every batch is read as if by another camera (CAMERA_*): both feet's deviations from their own means times one
gain, blurred inside each mask, given white noise; the rise is added after, so the label is unchanged. A smooth
lesion-free field is added to the target foot before the rise (REGION_*): a toe-level offset, a heel-to-toe slope and a
medial-to-lateral slope, each on REGION_P of a batch and uniform within its limit. It stands for the regional differences
between a person's feet and between a foot and other people's, which a lesion must not be confused with. After the rise, what lies
behind a foot is let in at its outline on EDGE_P of a batch (surroundings_let_in), since a camera's blur and an outline a few
millimeters off make a warm or cold rim that is no lesion.

Per held-out fold of INAOE's five folds of people, the development people (layer.cells.development_feet) are held out of
training, the same for every seed; each net's output is centered and divided by its mean and SD over the lesion-free
alarm-region cells of those people who have diabetes, so the seeds and folds share one scale. Seeds change the initialization
and the training draws. AdamW, cosine learning rate.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from alarm.net import IN_PLANES, OTHER_FOOT, READINGS, UNet, alarm_planes, population_reference, predict
from data.inaoe import N_FOLDS, REPORTED
from layer.cells import TOE_ROWS, development_feet, inaoe_pairs, person_folds
from lesions.build import TRAINING

SEED = 20261004
DROPOUT_STREAM = 347                       # the other-foot dropout generator's key beside SEED
EROSION_CELLS = 2                          # the alarm region: the cells this many cells inside the feet's edge
BATCH = 32
LESION_WEIGHT, SIGNAL_FLOOR = 3600.0, 0.1   # in cells; the share of a lesion's peak that its cells exceed
LEARNING_RATE, WEIGHT_DECAY = 1e-3, 1e-4
CAMERA_P, CAMERA_GAIN, CAMERA_NOISE_C = 0.8, (0.8, 1.4), 0.08   # share of a batch, deviation gain, white noise SD (degC)
BLUR_P, BLUR_CELLS = 0.3, (0.3, 1.0)                              # a blurrier camera: probability per batch, sigma in cells
REGION_P, REGION_C = 0.8, dict(toes=2.5, length=2.0, width=1.0)   # share of a batch per component; limits (degC) of the toe offset
                                                                  # and of each slope's end-to-end difference over the grid
TOE_EDGE_CELLS = 3                                                # the toe offset fades over this many rows at TOE_ROWS
EDGE_P, SURROUND_C, EDGE_CELLS, EDGE_SOFT = 0.5, (18.0, 36.0), (-2.5, 2.0), (0.3, 0.8)   # share of a batch whose outlines let the surroundings in: their
                                                                    # temperature, how far in they reach (cells) and over how many cells they fade


def alarm_regions(mask, ref_mask):
    """The cells trained on, with the other foot (those both feet cover) and without it, per foot."""
    inside = lambda valid: np.array([ndimage.binary_erosion(v, iterations=EROSION_CELLS) for v in valid])
    return inside(mask & ref_mask), inside(mask)


def masked_blur(deviation, mask, sigma):
    r = int(np.ceil(3 * sigma))
    k = torch.exp(-torch.arange(-r, r + 1, device=deviation.device, dtype=torch.float32) ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    conv = lambda v: F.conv2d(F.conv2d(v[:, None], k[None, None, :, None], padding=(r, 0)), k[None, None, None, :], padding=(0, r))[:, 0]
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


def regional_pattern(rng, target):
    """target with a smooth lesion-free field: each of REGION_C's components on REGION_P of the feet."""
    n, (height, width) = len(target), target.shape[-2:]
    draw = lambda limit: torch.tensor(rng.uniform(-limit, limit, n) * (rng.random(n) < REGION_P), dtype=torch.float32, device=target.device)[:, None, None]
    row = torch.arange(height, dtype=torch.float32, device=target.device)[None, :, None]
    col = torch.arange(width, dtype=torch.float32, device=target.device)[None, None, :]
    return (target + draw(REGION_C['toes']) * torch.sigmoid((TOE_ROWS - row) / TOE_EDGE_CELLS) + draw(REGION_C['length']) * (row / (height - 1) - 0.5)
            + draw(REGION_C['width']) * (col / (width - 1) - 0.5))


def surroundings_let_in(rng, temp, mask, *other):
    """The outermost cells of each foot mixed with what lies behind it, as a camera's blur and an outline a few millimeters off mix them: an
    ankle warmer than a cold foot on one side, a cold background on another. The surroundings' temperature and how far in they reach vary
    smoothly along the outline; on about half of it they do not reach the foot."""
    n, rows, cols = temp.shape
    draw = lambda *size: torch.tensor(rng.random(size, dtype=np.float32), device=temp.device)
    between = lambda u, limits: limits[0] + (limits[1] - limits[0]) * u
    along = lambda limits: F.interpolate(between(draw(n, 1, 6, 3), limits), size=(rows, cols), mode='bilinear', align_corners=True)[:, 0]
    let_in, soft, out = (draw(n) < EDGE_P).float()[:, None, None], between(draw(n, 1, 1), EDGE_SOFT), []
    for foot, valid in ((temp, mask), *zip(other[::2], other[1::2])):
        inside, depth = valid.float()[:, None], torch.zeros_like(foot)
        for _ in range(int(EDGE_CELLS[1]) + 4):                      # cells from the outline, 1 for the outermost
            depth, inside = depth + inside[:, 0], -F.max_pool2d(F.pad(-inside, (1, 1, 1, 1)), 3, 1)
        out.append(foot + let_in * torch.sigmoid((along(EDGE_CELLS) + 0.5 - depth) / soft) * (along(SURROUND_C) - foot))
    return out


def training_batch(rng, dropout_rng, tensors, lesions, fit_feet, recipe, population):
    """One batch: (input planes, the lesions' warmth, loss weight, alarm region)."""
    temp, mask, ref_temp, ref_mask, row_cm, col_cm, region, own_region = tensors
    device = temp.device
    idx = rng.choice(fit_feet, BATCH)
    k = rng.integers(lesions['warmth'].shape[1], size=BATCH)
    warmth, cooling = (torch.tensor(lesions[name][idx, k].astype(np.float32), device=device) for name in ('warmth', 'cooling'))
    rise = np.exp(rng.uniform(*np.log(TRAINING['rise_c']), BATCH)) * (rng.random(BATCH) < 0.5)
    warmth = warmth * (torch.tensor(rise, dtype=torch.float32, device=device)[:, None, None] / warmth.amax((1, 2), keepdim=True))

    target, target_mask, other, other_mask = temp[idx], mask[idx], ref_temp[idx], ref_mask[idx]
    target, other = camera_augmented(rng, target, target_mask, other, other_mask)
    target = regional_pattern(rng, target)
    target = target + cooling + warmth
    target, other = surroundings_let_in(rng, target, target_mask, other, other_mask)
    planes = alarm_planes(target, target_mask, other, other_mask, row_cm[idx], col_cm[idx], population, recipe)
    kept = torch.tensor(dropout_rng.random(BATCH) >= recipe['other_foot_dropout'], device=device)
    planes[:, OTHER_FOOT] *= kept[:, None, None, None].float()
    lesion = warmth > SIGNAL_FLOOR * warmth.amax((-2, -1), keepdim=True)
    weight = 1 + LESION_WEIGHT * lesion / lesion.sum((-2, -1), keepdim=True).clamp_min(1)
    return planes, warmth, weight, torch.where(kept[:, None, None], region[idx], own_region[idx])


def fit_net(tensors, lesions, fit_feet, recipe, population, rng, dropout_rng, reader, clip_norm):
    net = reader(IN_PLANES, recipe['width'], 1).to(tensors[0].device)
    optimizer = torch.optim.AdamW(net.parameters(), LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    steps = recipe['steps']
    for step in range(steps):
        planes, warmth, weight, region = training_batch(rng, dropout_rng, tensors, lesions, fit_feet, recipe, population)
        loss = (weight * (net(planes)[0] - warmth) ** 2)[region].sum() / weight[region].sum()
        optimizer.zero_grad()
        loss.backward()
        if clip_norm:
            torch.nn.utils.clip_grad_norm_(net.parameters(), clip_norm)
        optimizer.step()
        for group in optimizer.param_groups:
            group['lr'] = LEARNING_RATE * 0.5 * (1 + np.cos(np.pi * (step + 1) / steps))
        if (step + 1) % 1000 == 0:
            print(f'  step {step + 1} loss {loss.item():.4f}', flush=True)
    return net.eval()


@torch.no_grad()
def scaling(net, tensors, scaling_feet, recipe, population):
    """Mean and SD of the net's output over the lesion-free alarm-region cells of the development people who have diabetes."""
    temp, mask, ref_temp, ref_mask, row_cm, col_cm, region, own_region = tensors
    regions = region if recipe['reads_other_foot'] else own_region
    planes = alarm_planes(temp[scaling_feet], mask[scaling_feet], ref_temp[scaling_feet], ref_mask[scaling_feet], row_cm[scaling_feet], col_cm[scaling_feet],
                          population, recipe)
    values = predict(net, planes)[regions[scaling_feet]].double()
    return values.mean().item(), values.std().item()


def training_lesions():
    """The training build's warmth and cooling of every lesion, feet x lesions x cells."""
    return dict(np.load(REPORTED / 'training/training.npz'))


def fit_fold(fold, pairs, scale, folds, recipe, saved, device, lesions, reader=UNet, clip_norm=None, reference=population_reference):
    """The recipe's seed nets for one held-out fold, saved as net_fold{fold}_seed{seed}.pt in each folder of `saved`
    with the scaling of the reading it maps to ({folder: that reading's recipe}). reader builds the net; clip_norm bounds
    the gradient's global norm; reference gives the mean and SD of the training feet."""
    regions = alarm_regions(pairs['mask'], pairs['ref_mask'])
    tensors = [torch.tensor(np.asarray(v), device=device) for v in
               [pairs['temp'], pairs['mask'], pairs['ref_temp'], pairs['ref_mask'], scale[:, 0].astype(np.float32), scale[:, 1].astype(np.float32), *regions]]
    training, development = folds != fold, development_feet(fold)
    fit_feet, scaling_feet = np.flatnonzero(training & ~development), np.flatnonzero(development & (pairs['group'] == 'DM'))
    population = reference(pairs['temp'][training], pairs['mask'][training], device)
    for seed in recipe['seeds']:
        rng = np.random.default_rng([SEED, seed, fold])
        dropout_rng = np.random.default_rng([SEED, DROPOUT_STREAM, seed, fold])
        torch.manual_seed(SEED + 100 * seed + fold)
        net = fit_net(tensors, lesions, fit_feet, recipe, population, rng, dropout_rng, reader, clip_norm)
        for folder, read in saved.items():
            mean, sd = scaling(net, tensors, scaling_feet, read, population)
            folder.mkdir(parents=True, exist_ok=True)
            torch.save(dict(weights=net.state_dict(), mean=mean, sd=sd), folder / f'net_fold{fold}_seed{seed}.pt')
            print(f'fold {fold} seed {seed} {folder.name}: scaling mean {mean:+.3f} SD {sd:.3f}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True, help='writes <out>/two_foot and <out>/one_foot, one file per net in each')
    parser.add_argument('--device', default='cuda')
    a = parser.parse_args()
    saved = {a.out / reading: recipe for reading, recipe in READINGS.items()}
    for fold in range(N_FOLDS):      # trained on the two-foot planes, the other foot's zeroed at the dropout rate
        fit_fold(fold, *inaoe_pairs(), person_folds(), READINGS['two_foot'], saved, a.device, training_lesions())
