"""The detectors learned from lesion-free feet alone, which never see a lesion, each compared with the reading of the model
whose images and reading region it takes. Their settings are in configs/detectors.json:

  patchcore           PatchCore (arXiv 2106.08265): a frozen ImageNet ResNet-50 reads the standardized foot z; a patch is scored
                      by its distance to the nearest of a greedy k-center coreset of the lesion-free patches.
  padim               PaDiM (arXiv 2011.08785): the same on DINOv2-small's patch tokens; a patch is scored by its Mahalanobis
                      distance to the Gaussian of lesion-free features at its grid position.
  inpainting          Normative inpainting: a U-Net sees z with discs hidden and predicts each hidden cell's mean and variance
                      from the rest of the foot; the deviation (z - mean) / sd, the larger of two disc radii per cell, is
                      read by the Gaussian matched filter.
  denoising_one_foot  A denoising autoencoder of the one-foot signal, trained to remove coarse noise; the residual
                      z - reconstruction is read by the matched filter.
  denoising_two_foot  The same on the difference between the feet.

z is the signal (the target's deviation from its own mean over its valid cells, or with both feet that minus the other
foot's on the cells both cover) minus its per-cell mean over the training feet, over its per-cell SD floored at
sd_floor_degc, on the cells at least alarm.net.POPULATION_MIN_FEET training feet cover. Every detector is fitted on the
lesion-free INAOE feet outside a read's fold and returns a map over the cells, whose toe and body outputs and peaks are
read as detectors/filters.py reads its filters'. The feature detectors fit without weights; the two kinds of trained net
are trained once (`train`) and read from their weights (`score`).

    OMP_NUM_THREADS=1 uv run python -m detectors.lesion_free train <name> --weights <folder> [--device cuda]
    OMP_NUM_THREADS=1 uv run python -m detectors.lesion_free score <name> --out <folder> [--weights <folder>] [--tables <lesions build>]
`score` writes <name>_scores.csv, the detector's columns on the build's lesion-free reads and its lesion reads at RISE.
"""
import argparse
import functools
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision
import transformers
from scipy import ndimage

from alarm import score as S
from alarm.net import UNet, scored_region
from data.inaoe import N_FOLDS, REPORTED
from detectors.filters import (FWHM_PER_SIGMA, correlate, covered_mean, kernel_1d, pair_signals, read_columns, read_signals,
                               reads_other_foot)
from layer.cells import inaoe_pairs, person_folds
from lesions.build import main_reads, stored_cells, stored_reads

CONFIG = json.loads(Path('configs/detectors.json').read_text())
KINDS = ['patchcore', 'padim', 'inpainting', 'denoising']
DETECTORS = {name: spec for name, spec in CONFIG['detectors'].items() if spec['kind'] in KINDS}
SD_FLOOR_DEGC = CONFIG['sd_floor_degc']      # the SD below which a cell is not trusted
FEATURE_BATCH = 64
NETS = {'inpainting': lambda spec: UNet(3, spec['width'], 2),     # z, valid and hidden cells in; mean and variance out
            'denoising': lambda spec: UNet(2, spec['width'], 1)}      # z and valid cells in; the reconstruction out
VARIANCE_FLOOR = 1e-3                        # of the inpainting net's predicted variance
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_SD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def fit_standardization(pairs, scale, fold, other_foot):
    """Per-cell mean and SD of the signal over the lesion-free feet outside `fold`, on the cells at least
    POPULATION_MIN_FEET of them cover."""
    signal, valid = pair_signals(pairs, scale, np.flatnonzero(person_folds() != fold), other_foot)
    count, covered, mean = covered_mean(signal, valid)
    centered = np.where(valid & covered, signal - mean, 0.0)
    sd = np.sqrt((centered ** 2).sum(0) / np.maximum(count, 1))
    return dict(covered=covered, mean=mean, sd=np.maximum(sd, SD_FLOOR_DEGC))


def standardized(signal, w, fit):
    return np.where(w, (signal - fit['mean']) / fit['sd'], 0.0)


def standardized_feet(pairs, scale, fit, other_foot):
    """(z float32, w) of every pair under a standardization; w the valid, covered cells."""
    signal, valid = pair_signals(pairs, scale, np.arange(len(scale)), other_foot)
    w = valid & fit['covered']
    return standardized(signal, w, fit).astype(np.float32), w


def matched_maps(deviation, w, cell_cm, fwhm_cm):
    """The Gaussian matched filter's likelihood-ratio maps of deviations (reads x rows x cols) over the valid cells w."""
    g_rows, g_cols = (kernel_1d(fwhm_cm / FWHM_PER_SIGMA / c) for c in cell_cm)
    numerator, denominator = correlate(deviation, g_rows, g_cols), correlate(w.astype(float), g_rows ** 2, g_cols ** 2)
    return np.where(denominator > 1e-9, numerator / np.sqrt(np.maximum(denominator, 1e-9)), -np.inf)


@functools.cache
def resnet50(weights):
    return torchvision.models.resnet50(weights=weights).eval()


@functools.cache
def dinov2_small(repo, revision):
    return transformers.AutoModel.from_pretrained(repo, revision=revision, local_files_only=True).eval()


def backbone_maps(spec, image):
    """The two feature maps (n, C, 32, 12) of the frozen backbone: ResNet-50's layer2 and layer3 (upsampled to layer2's
    grid), or DINOv2's patch tokens after the two blocks of the spec."""
    x = (F.interpolate(image, size=spec['image_size'], mode='bilinear', align_corners=False) - IMAGENET_MEAN) / IMAGENET_SD
    if spec['backbone'] == 'resnet50':
        resnet = resnet50(spec['weights'])
        x = resnet.maxpool(resnet.relu(resnet.bn1(resnet.conv1(x))))
        layer2 = resnet.layer2(resnet.layer1(x))
        layer3 = resnet.layer3(layer2)
        return layer2, F.interpolate(layer3, size=layer2.shape[-2:], mode='bilinear', align_corners=False)
    hidden = dinov2_small(spec['repo'], spec['revision'])(pixel_values=x, output_hidden_states=True).hidden_states
    rows, cols = (side // spec['patch_pixels'] for side in spec['image_size'])
    return tuple(hidden[block][:, 1:].reshape(len(x), rows, cols, -1).permute(0, 3, 1, 2) for block in spec['blocks'])


@torch.no_grad()
def patch_features(spec, z):
    """The backbone's features (n, 32, 12, channels) of standardized maps z (n, 128, 48): z mapped to [0, 1] over
    [-3, 3], repeated over three channels, each map averaged over 3 x 3 neighbors (PatchCore's local aggregation)."""
    image = torch.tensor(np.clip((z + 3) / 6, 0, 1), dtype=torch.float32)[:, None].repeat(1, 3, 1, 1)
    return torch.cat([F.avg_pool2d(f, 3, 1, 1) for f in backbone_maps(spec, image)], 1).permute(0, 2, 3, 1)


def batched_features(spec, z):
    """patch_features of z in batches of FEATURE_BATCH maps."""
    return torch.cat([patch_features(spec, z[i:i + FEATURE_BATCH]) for i in range(0, len(z), FEATURE_BATCH)])


def patchcore_features(spec, z):
    """(n, 32, 12, patchcore_dims): the features averaged down to patchcore_dims channels."""
    features = batched_features(spec, z)
    return F.adaptive_avg_pool1d(features.reshape(-1, 1, features.shape[-1]), spec['patchcore_dims']).view(*features.shape[:3], -1).numpy()


def padim_features(spec, z):
    """(n, 32, 12, channels): `channels` of the features, drawn at random once."""
    features = batched_features(spec, z)
    return features[..., np.random.default_rng(spec['seed']).choice(features.shape[-1], spec['channels'], replace=False)].numpy()


def on_foot(w, shape):
    """Positions of the 32 x 12 feature grid whose block of cells is at least half valid."""
    return F.adaptive_avg_pool2d(torch.tensor(w, dtype=torch.float32)[:, None], shape)[:, 0].numpy() >= 0.5


def coreset(spec, memory):
    """Greedy k-center selection of coreset_share of the memory, distances in a random projection (PatchCore section 3.3)."""
    projected = memory @ np.random.default_rng(spec['seed']).normal(size=(memory.shape[1], spec['projection_dims'])).astype(np.float32)
    buffer = np.empty_like(projected)

    def distance_to(point):
        np.subtract(projected, point, out=buffer)
        np.multiply(buffer, buffer, out=buffer)
        return np.sqrt(np.add.reduce(buffer, axis=1))

    chosen = [0]
    distance = distance_to(projected[0])
    for _ in range(int(spec['coreset_share'] * len(memory)) - 1):
        chosen.append(int(distance.argmax()))
        distance = np.minimum(distance, distance_to(projected[chosen[-1]]))
    return memory[chosen]


def nearest_distance(queries, memory, chunk=4096):
    squared_memory = (memory ** 2).sum(1)
    out = np.empty(len(queries), np.float32)
    for i in range(0, len(queries), chunk):
        q = queries[i:i + chunk]
        out[i:i + chunk] = np.sqrt(np.maximum((q ** 2).sum(1)[:, None] - 2 * q @ memory.T + squared_memory[None], 0).min(1))
    return out


def fit_patchcore(spec, z, w):
    """The memory: the coreset of the lesion-free patches on the foot."""
    features = patchcore_features(spec, z)
    return coreset(spec, features[on_foot(w, features.shape[1:3])])


def fit_padim(spec, z, w):
    """Per grid position, the mean and inverse covariance (plus ridge times the identity) of the lesion-free features, at
    the positions on the foot in at least min_feet training feet."""
    features = padim_features(spec, z)
    valid = on_foot(w, features.shape[1:3])
    count = valid.sum(0)
    mean = np.where(valid[..., None], features, 0).sum(0) / np.maximum(count, 1)[..., None]
    centered = np.where(valid[..., None], features - mean, 0)
    covariance = np.einsum('nhwi,nhwj->hwij', centered, centered) / np.maximum(count - 1, 1)[..., None, None]
    return dict(mean=mean, precision=np.linalg.inv(covariance + spec['ridge'] * np.eye(spec['channels'])), modeled=count >= spec['min_feet'])


def smoothed_map(spec, coarse, shape):
    """A patch score map (n, 32, 12) upsampled to the cell grid and smoothed with a Gaussian of smoothing_cells."""
    fine = F.interpolate(torch.tensor(coarse, dtype=torch.float32)[:, None], size=shape, mode='bilinear', align_corners=False)[:, 0].numpy()
    return ndimage.gaussian_filter(fine, (0, spec['smoothing_cells'], spec['smoothing_cells']))


def patchcore_maps(spec, model, z, w, cell_cm):
    features = patchcore_features(spec, z)
    nearest = nearest_distance(features.reshape(-1, features.shape[-1]), model).reshape(features.shape[:3])
    return smoothed_map(spec, nearest, z.shape[1:])


def padim_maps(spec, model, z, w, cell_cm):
    centered = padim_features(spec, z) - model['mean']
    mahalanobis = np.sqrt(np.maximum(np.einsum('nhwi,hwij,nhwj->nhw', centered, model['precision'], centered), 0))
    return smoothed_map(spec, np.where(model['modeled'], mahalanobis, 0.0), z.shape[1:])


def predict_hidden(net, z, visible, hidden):
    """The inpainting net's mean and variance (floored) of every cell: it reads z on the visible cells, the visible
    flag and the hidden flag."""
    mean, raw = net(torch.stack([torch.where(visible, z, 0.0), visible.float(), hidden.float()], 1))
    return mean, F.softplus(raw) + VARIANCE_FLOOR


def training_discs(spec, valid, cell_cm, rng):
    """1 to most_discs discs per foot, centered on valid cells, radius uniform in train_radii_cm, kept on valid cells."""
    count, rows, cols = valid.shape
    r, c = np.mgrid[:rows, :cols]
    hidden = np.zeros_like(valid)
    for b in range(count):
        cells = np.flatnonzero(valid[b])
        for _ in range(rng.integers(1, spec['most_discs'] + 1)):
            r0, c0 = divmod(rng.choice(cells), cols)
            hidden[b] |= ((r - r0) * cell_cm[b, 0]) ** 2 + ((c - c0) * cell_cm[b, 1]) ** 2 <= rng.uniform(*spec['train_radii_cm']) ** 2
    return hidden & valid


def train_inpainting(spec, z, w, scale, fold, device):
    """One net per fold on the lesion-free feet outside it, by the Gaussian negative log-likelihood on the hidden cells."""
    torch.manual_seed(spec['seed'])
    rng = np.random.default_rng(spec['seed'])
    train = np.flatnonzero(person_folds() != fold)
    net = NETS['inpainting'](spec).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=spec['learning_rate'])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, spec['steps'])
    for _ in range(spec['steps']):
        batch = rng.choice(train, spec['batch'])
        hidden = torch.tensor(training_discs(spec, w[batch], scale[batch], rng), device=device)
        clean, valid = torch.tensor(z[batch], device=device), torch.tensor(w[batch], device=device)
        mean, variance = predict_hidden(net, clean, valid & ~hidden, hidden)
        loss = (0.5 * (torch.log(variance) + (clean - mean) ** 2 / variance))[hidden].mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    return net.cpu().eval()


def lattice(spec, shape, cell_cm, radius_cm):
    """The passes' hidden discs of radius_cm on a lattice and, per cell, the pass whose disc center is nearest to it (always
    inside it): lattice_passes x lattice_passes passes, the discs of one pass four radii apart."""
    rows, cols = shape
    passes = spec['lattice_passes']
    step = radius_cm / np.asarray(cell_cm)
    centers = [np.arange(step[k] / 2, shape[k] + step[k] / 2, step[k]) for k in range(2)]
    r, c = np.mgrid[:rows, :cols]
    nearest = [np.clip(np.round((grid - step[k] / 2) / step[k]), 0, len(centers[k]) - 1).astype(int) for k, grid in enumerate([r, c])]
    owner = (nearest[0] % passes) * passes + nearest[1] % passes
    hidden = np.zeros((passes ** 2, rows, cols), bool)
    for a, r0 in enumerate(centers[0]):
        for b, c0 in enumerate(centers[1]):
            hidden[(a % passes) * passes + b % passes] |= ((r - r0) * cell_cm[0]) ** 2 + ((c - c0) * cell_cm[1]) ** 2 <= radius_cm ** 2
    return hidden, owner


@torch.no_grad()
def inpainting_deviation(spec, net, z, valid, cell_cm, radius_cm):
    """e = (z - predicted mean) / predicted sd on the valid cells, each cell predicted in the pass whose disc hides it; zero elsewhere."""
    hidden, owner = lattice(spec, z.shape[1:], cell_cm, radius_cm)
    passes = len(hidden)
    zs, vs = torch.tensor(z).repeat_interleave(passes, 0), torch.tensor(valid).repeat_interleave(passes, 0)
    hs = torch.tensor(hidden).repeat(len(z), 1, 1) & vs
    mean, variance = predict_hidden(net, zs, vs & ~hs, hs)
    pick = torch.tensor(owner).expand(len(z), -1, -1).unsqueeze(1)
    mean = mean.view(len(z), passes, *z.shape[1:]).gather(1, pick)[:, 0].numpy()
    sd = variance.view(len(z), passes, *z.shape[1:]).gather(1, pick)[:, 0].sqrt().numpy()
    return np.where(valid, (z - mean) / sd, 0.0)


def inpainting_maps(spec, model, z, w, cell_cm):
    larger = np.maximum.reduce([inpainting_deviation(spec, model, z, w, cell_cm, radius) for radius in spec['hidden_radii_cm']])
    return matched_maps(larger, w, cell_cm, spec['fwhm_cm'])


def reconstruct(net, z, valid):
    return net(torch.stack([torch.where(valid, z, 0.0), valid.float()], 1))[0]


def train_denoising(spec, z, w, scale, fold, device):
    """One net per fold on the lesion-free feet outside it: the squared error of the reconstruction of z plus coarse
    Gaussian noise (drawn on a noise_grid and upsampled bilinearly) to the clean z on the valid cells."""
    torch.manual_seed(spec['seed'])
    generator = torch.Generator().manual_seed(spec['seed'])
    rng = np.random.default_rng(spec['seed'])
    train = np.flatnonzero(person_folds() != fold)
    net = NETS['denoising'](spec).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=spec['learning_rate'])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, spec['steps'])
    for _ in range(spec['steps']):
        batch = rng.choice(train, spec['batch'])
        clean, valid = torch.tensor(z[batch], device=device), torch.tensor(w[batch], device=device)
        coarse = torch.randn(spec['batch'], 1, *spec['noise_grid'], generator=generator) * spec['noise_sd']
        noise = F.interpolate(coarse, size=clean.shape[1:], mode='bilinear', align_corners=False)[:, 0]
        loss = ((reconstruct(net, clean + noise.to(device) * valid, valid) - clean) ** 2)[valid].mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    return net.cpu().eval()


def denoising_maps(spec, model, z, w, cell_cm):
    with torch.no_grad():
        residual = np.where(w, z - reconstruct(model, torch.tensor(z), torch.tensor(w)).numpy(), 0.0)
    return matched_maps(residual, w, cell_cm, spec['fwhm_cm'])


FIT = {'patchcore': fit_patchcore, 'padim': fit_padim}
TRAIN = {'inpainting': train_inpainting, 'denoising': train_denoising}
MAPS = {'patchcore': patchcore_maps, 'padim': padim_maps, 'inpainting': inpainting_maps, 'denoising': denoising_maps}


def foot_scores(name, spec, model, fit, directory, foot, rows):
    """The detector's toe and body outputs, whole-region maxima and peak distances (columns <name>_toe, _body, _toe_foot,
    _toe_peak_cm, _body_foot, _body_peak_cm) for the given cache rows of one INAOE foot."""
    cells = stored_cells(directory, foot)
    temp, mask, zone, cell_cm = cells['temp'][rows], cells['mask'][rows], cells['zone'][rows], cells['cm'][rows]
    ref_temp, ref_mask = cells['ref_temp'][0], cells['ref_mask'][0]
    signal, valid = read_signals(spec, temp, mask, ref_temp, ref_mask, cell_cm[0])
    w = valid & fit['covered']
    z = standardized(signal, w, fit).astype(np.float32)
    maps = MAPS[spec['kind']](spec, model, z, w, cell_cm[0])
    reads = [read_columns(name, statistic_map, scored_region(m, ref_mask, reads_other_foot(spec)), lesion_zone, c)
             for statistic_map, m, lesion_zone, c in zip(maps, mask, zone, cell_cm)]
    return pd.DataFrame(dict(dataset='INAOE', foot=foot, cache_row=rows)).join(pd.DataFrame(reads))


def fold_inputs(spec, fold):
    """The INAOE pairs, their cell sizes, and the standardization fitted on the lesion-free feet outside `fold`."""
    pairs, scale = inaoe_pairs()
    return pairs, scale, fit_standardization(pairs, scale, fold, reads_other_foot(spec))


def fold_scores(name, fold, weights, directory, reads):
    """The detector's scores for the reads of the feet of one fold, from a model fitted on the feet outside it (the feature
    detectors) or read from weights/fold<fold>.pt (the nets)."""
    spec = DETECTORS[name]
    pairs, scale, fit = fold_inputs(spec, fold)
    if spec['kind'] in FIT:
        z, w = standardized_feet(pairs, scale, fit, reads_other_foot(spec))
        train = np.flatnonzero(person_folds() != fold)
        model = FIT[spec['kind']](spec, z[train], w[train])
    else:
        model = NETS[spec['kind']](spec)
        model.load_state_dict(torch.load(weights / f'fold{fold}.pt'))
        model.eval()
    feet = [foot for foot in sorted(reads) if person_folds()[foot] == fold]
    return pd.concat([foot_scores(name, spec, model, fit, directory, foot, reads[foot]) for foot in feet], ignore_index=True)


def train_fold(name, fold, weights, device):
    spec = DETECTORS[name]
    pairs, scale, fit = fold_inputs(spec, fold)
    z, w = standardized_feet(pairs, scale, fit, reads_other_foot(spec))
    net = TRAIN[spec['kind']](spec, z, w, scale, fold, device)
    torch.save(net.state_dict(), weights / f'fold{fold}.pt')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command', required=True)
    train = commands.add_parser('train')
    train.add_argument('name', choices=[name for name, spec in DETECTORS.items() if spec['kind'] in TRAIN])
    train.add_argument('--weights', type=Path, required=True)
    train.add_argument('--device', default='cpu')
    score = commands.add_parser('score')
    score.add_argument('name', choices=list(DETECTORS))
    score.add_argument('--weights', type=Path, help='the folds\' nets of a trained detector (default: the reported ones)')
    score.add_argument('--out', type=Path, required=True)
    score.add_argument('--tables', type=Path, default=REPORTED / 'lesions')
    score.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    scoring_threads = 4   # the stored scores' thread count: fold 3's greedy coreset has a near-tie (1-2 float32 eps at
                          # step 1074 of 7823) whose winner flips with the summation order of another thread count
    if args.command == 'train':
        args.weights.mkdir(parents=True, exist_ok=True)
        for fold in range(N_FOLDS):
            train_fold(args.name, fold, args.weights, args.device)
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        reads = main_reads(stored_reads(args.tables))
        folds = [(args.name, fold, args.weights or S.WEIGHTS / args.name, args.tables, reads) for fold in range(N_FOLDS)]
        with Pool(args.workers, initializer=torch.set_num_threads, initargs=(scoring_threads,)) as pool:
            scores = pd.concat(pool.starmap(fold_scores, folds), ignore_index=True)
        scores.to_csv(args.out / f'{args.name}_scores.csv', index=False)
        print('wrote', args.out / f'{args.name}_scores.csv')
