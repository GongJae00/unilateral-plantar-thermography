"""Training of the model (alarm/net.py) on the measurement layer's INAOE cells, under configs/alarm.json.

Pre-ulcerative lesions of lesions/simulation/law.py are planted into real lesion-free feet (the training build of lesions/planting/build.py), each at a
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

Per held-out fold of INAOE's five folds of people, the development people (data.layer.cells.development_feet) are held out of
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

from alarm.net import IN_PLANES, OTHER_FOOT, READINGS, UNet, alarm_planes, foot_mean, population_reference, predict
from data.layer.cells import TOE_ROWS, development_feet, inaoe_pairs, person_folds
from data.sets.inaoe import N_FOLDS, REPORTED
from lesions.planting.build import TRAINING

SEED = 20261004
DROPOUT_STREAM = 347                       # the other-foot dropout generator's key beside SEED
EROSION_CELLS = 2                          # the alarm region: the cells this many cells inside the feet's edge
BATCH = 32
LESION_WEIGHT, SIGNAL_FLOOR = 3600.0, 0.1   # in cells; the share of a lesion's peak that its cells exceed
LEARNING_RATE, WEIGHT_DECAY = 1e-3, 1e-4
GRADIENT_NORM = 1.0                        # the gradient's global norm is clipped here, without which some of the linear version's fits diverge
CAMERA_P, CAMERA_GAIN, CAMERA_NOISE_C = 0.8, (0.8, 1.4), 0.08   # share of a batch, deviation gain, white noise SD (degC)
BLUR_P, BLUR_CELLS = 0.3, (0.3, 1.0)                              # a blurrier camera: probability per batch, sigma in cells
REGION_P, REGION_C = 0.8, dict(toes=2.5, length=2.0, width=1.0)   # share of a batch per component; limits (degC) of the toe offset
                                                                  # and of each slope's end-to-end difference over the grid
TOE_EDGE_CELLS = 3                                                # the toe offset fades over this many rows at TOE_ROWS
# Share of a batch whose outlines let the surroundings in, their temperature, how far in they reach (cells) and over how many cells they fade.
EDGE_P, SURROUND_C, EDGE_CELLS, EDGE_SOFT = 0.5, (18.0, 36.0), (-2.5, 2.0), (0.3, 0.8)
EDGE_DEPTH = 6                                                    # cells from the outline at which the depth stops counting


def alarm_regions(mask, ref_mask):
    """The cells trained on, with the other foot (those both feet cover) and without it, per foot."""
    inside = lambda valid: np.array([ndimage.binary_erosion(v, iterations=EROSION_CELLS) for v in valid])
    return inside(mask & ref_mask), inside(mask)


def outline_depth(mask):
    """How many cells from the outline each cell of the feet lies, 1 for the outermost and at most EDGE_DEPTH, 0 off the foot."""
    return np.minimum([ndimage.distance_transform_cdt(np.pad(valid, 1), 'chessboard')[1:-1, 1:-1] for valid in mask], EDGE_DEPTH).astype(np.float32)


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
        mean = foot_mean(t, valid)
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


def surroundings_let_in(rng, temp, depth, other, other_depth):
    """The outermost cells of each foot mixed with what lies behind it, as a camera's blur and an outline a few millimeters off mix them: an
    ankle warmer than a cold foot on one side, a cold background on another. The surroundings' temperature and how far in they reach vary
    smoothly along the outline; on about half of it they do not reach the foot."""
    n, rows, cols = temp.shape
    draw = lambda *size: torch.tensor(rng.random(size, dtype=np.float32), device=temp.device)
    between = lambda u, limits: limits[0] + (limits[1] - limits[0]) * u
    along = lambda limits: F.interpolate(between(draw(n, 1, 6, 3), limits), size=(rows, cols), mode='bilinear', align_corners=True)[:, 0]
    let_in, soft = (draw(n) < EDGE_P).float()[:, None, None], between(draw(n, 1, 1), EDGE_SOFT)
    return [foot + let_in * torch.sigmoid((along(EDGE_CELLS) + 0.5 - from_outline) / soft) * (along(SURROUND_C) - foot)
            for foot, from_outline in ((temp, depth), (other, other_depth))]


def training_batch(rng, dropout_rng, tensors, lesions, fit_feet, recipe, population):
    """One batch: (input planes, the lesions' warmth, loss weight, alarm region)."""
    device = tensors[0].device
    idx = torch.tensor(rng.choice(fit_feet, BATCH), device=device)
    k = torch.tensor(rng.integers(lesions['warmth'].shape[1], size=BATCH), device=device)
    warmth, cooling = (lesions[name][idx, k].float() for name in ('warmth', 'cooling'))
    rise = np.exp(rng.uniform(*np.log(TRAINING['rise_c']), BATCH)) * (rng.random(BATCH) < 0.5)
    warmth = warmth * (torch.tensor(rise, dtype=torch.float32, device=device)[:, None, None] / warmth.amax((1, 2), keepdim=True))

    target, target_mask, other, other_mask, row_cm, col_cm, region, own_region, depth, other_depth = (t[idx] for t in tensors)
    target, other = camera_augmented(rng, target, target_mask, other, other_mask)
    target = regional_pattern(rng, target) + cooling + warmth
    target, other = surroundings_let_in(rng, target, depth, other, other_depth)
    planes = alarm_planes(target, target_mask, other, other_mask, row_cm, col_cm, population, recipe)
    kept = torch.tensor(dropout_rng.random(BATCH) >= recipe['other_foot_dropout'], device=device)
    planes[:, OTHER_FOOT] *= kept[:, None, None, None].float()
    lesion = warmth > SIGNAL_FLOOR * warmth.amax((-2, -1), keepdim=True)
    weight = 1 + LESION_WEIGHT * lesion / lesion.sum((-2, -1), keepdim=True).clamp_min(1)
    return planes, warmth, weight, torch.where(kept[:, None, None], region, own_region)


def fit_net(tensors, lesions, fit_feet, recipe, population, rng, dropout_rng, reader):
    net = reader(IN_PLANES, recipe['width'], 1).to(tensors[0].device)
    optimizer = torch.optim.AdamW(net.parameters(), LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    steps = recipe['steps']
    for step in range(steps):
        planes, warmth, weight, region = training_batch(rng, dropout_rng, tensors, lesions, fit_feet, recipe, population)
        loss = (weight * (net(planes)[0] - warmth) ** 2)[region].sum() / weight[region].sum()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), GRADIENT_NORM)
        optimizer.step()
        for group in optimizer.param_groups:
            group['lr'] = LEARNING_RATE * 0.5 * (1 + np.cos(np.pi * (step + 1) / steps))
        if (step + 1) % 1000 == 0:
            print(f'  step {step + 1} loss {loss.item():.4f}', flush=True)
    return net.eval()


@torch.no_grad()
def scaling(net, tensors, scaling_feet, recipe, population):
    """Mean and SD of the net's output over the lesion-free alarm-region cells of the development people who have diabetes."""
    *foot, region, own_region, _, _ = (t[scaling_feet] for t in tensors)
    values = predict(net, alarm_planes(*foot, population, recipe))[region if recipe['reads_other_foot'] else own_region].double()
    return values.mean().item(), values.std().item()


def training_feet(device):
    """What a batch reads of each INAOE foot, by pair row: its temperatures and valid cells, the other foot's, its cell size along and across,
    its alarm region with the other foot and without it, and both feet's outline_depth."""
    pairs, scale = inaoe_pairs()
    mask, ref_mask = pairs['mask'], pairs['ref_mask']
    return [torch.tensor(np.asarray(v), device=device) for v in (pairs['temp'], mask, pairs['ref_temp'], ref_mask, *scale.T.astype(np.float32),
                                                                 *alarm_regions(mask, ref_mask), outline_depth(mask), outline_depth(ref_mask))]


def training_lesions(device):
    """The training build's warmth and cooling of every lesion, feet x lesions x cells."""
    return {name: torch.tensor(values, device=device) for name, values in np.load(REPORTED / 'training/training.npz').items()}


def train(out, device, folds=range(N_FOLDS), reader=UNet, reference=population_reference):
    """The seed nets of each held-out fold, saved as net_fold{fold}_seed{seed}.pt in a folder of `out` per reading, with that reading's scaling.
    They are trained on the planes of both feet, the other foot's zeroed at the dropout rate. reader builds a net; reference gives the mean
    and SD of the training feet."""
    recipe, pairs, tensors, lesions = READINGS['two_foot'], inaoe_pairs()[0], training_feet(device), training_lesions(device)
    for fold in folds:
        training, development = person_folds() != fold, development_feet(fold)
        fit_feet, scaling_feet = np.flatnonzero(training & ~development), np.flatnonzero(development & (pairs['group'] == 'DM'))
        population = reference(pairs['temp'][training], pairs['mask'][training], device)
        for seed in recipe['seeds']:
            rng, dropout_rng = np.random.default_rng([SEED, seed, fold]), np.random.default_rng([SEED, DROPOUT_STREAM, seed, fold])
            torch.manual_seed(SEED + 100 * seed + fold)
            net = fit_net(tensors, lesions, fit_feet, recipe, population, rng, dropout_rng, reader)
            for reading, read in READINGS.items():
                mean, sd = scaling(net, tensors, scaling_feet, read, population)
                (out / reading).mkdir(parents=True, exist_ok=True)
                torch.save(dict(weights=net.state_dict(), mean=mean, sd=sd), out / reading / f'net_fold{fold}_seed{seed}.pt')
                print(f'fold {fold} seed {seed} {reading}: scaling mean {mean:+.3f} SD {sd:.3f}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True, help='writes <out>/two_foot and <out>/one_foot, one file per net in each')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    train(args.out, args.device)
