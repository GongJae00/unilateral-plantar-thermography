"""The detectors learned from lesion-free feet alone, which never see a lesion, set against the learned alarm on INAOE's
+2 degC planted lesions with located credit (comparison.criteria). Their settings are configs/lesion_free.json: the SD
floor and one entry per row of the paper's comparison:

  patchcore_resnet   PatchCore (arXiv 2106.08265): a frozen ImageNet ResNet-50 reads the standardised foot z; a patch is
                     scored by its distance to the nearest of a greedy k-centre coreset of the lesion-free patches.
  padim_dinov2       PaDiM (arXiv 2011.08785): the same on DINOv2-small's patch tokens; a patch is scored by its
                     Mahalanobis distance to the Gaussian of lesion-free features at its grid position.
  multi_f1           Normative inpainting: a U-Net sees z with discs hidden and predicts each hidden cell's mean and
                     variance from the rest of the foot; the deviation (z - mean) / sd, the larger of two disc radii per
                     cell, is read by the Gaussian matched filter.
  sd2_f1             A denoising autoencoder of the one-foot signal, trained to remove coarse noise; the residual
                     z - reconstruction is read by the matched filter.
  two_denoising_f2   The same on the left-right difference, with both feet read, and the two-foot net's reading region.

z is the signal (the target's deviation from its own mean over its valid cells, or for the rows that shadow the two-foot
net that minus the other foot's on the cells both cover) minus its per-cell mean over the training feet, over its per-cell
SD floored at sd_floor_degc, on the cells at least alarm.net.POPULATION_MIN_FEET training feet cover. Every detector is
fitted on the lesion-free INAOE feet outside a read's fold and returns a map over the cells; a read's outputs are the
largest map value over the net's reading region in the toe rows and in the rest, inside the lesion's zone for a lesion
read (alarm.net.toe_body), and over the whole region with the distance from the peak to the lesion's centre
(alarm.score.foot_peaks). The feature detectors fit without weights; the two trained nets are trained once (`train`) and
read from their weights (`score`).

    PYTHONPATH=. OMP_NUM_THREADS=1 uv run python -m comparison.lesion_free train <row> --weights <folder> [--device cuda]
    PYTHONPATH=. OMP_NUM_THREADS=1 uv run python -m comparison.lesion_free score <row> --out <folder> [--weights <folder>] [--tables <build>]
    PYTHONPATH=. OMP_NUM_THREADS=1 uv run python -m comparison.lesion_free compare <name> --net one_net --scores <csv> --out <folder> [--tables <build>]

`score` writes <row>_scores.csv (every lesion-free read and +2 degC lesion read of a lesions build, comparison.criteria.TABLES unless --tables, columns
<row>_toe, _body, _toe_foot, _toe_peak_cm, _body_foot, _body_peak_cm) and <row>_comparison.csv, by lesion group the
located sensitivity of the net it shadows (method) and of the row (best) and their difference (gap) with its interval,
on the paired person resampling of comparison.criteria. `compare` writes the comparison of any scores file whose columns
carry the name, such as comparison.linear's.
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
from alarm.net import UNet, foot_planes, scored_region
from comparison import criteria as C
from comparison.filters import (FOLDS, FWHM_PER_SIGMA, NET_RECIPE, PLAIN, correlate, covered_mean, foot_reads, kernel_1d, load_cache,
                                pair_signals, read_columns, reads_other_foot, signal_and_validity, units_and_lesions)
from data.inaoe import load
from layer.cells import FROZEN_V2
from lesions.placement import TOE_ZONES

CONFIG = json.loads(Path('configs/lesion_free.json').read_text())
ROWS = CONFIG['rows']
SD_FLOOR_DEGC = CONFIG['sd_floor_degc']      # the SD below which a cell is not trusted
FEATURE_BATCH = 64
NETS = {'inpainting': lambda spec: UNet(3, spec['width'], 2),     # z, valid and hidden cells in; mean and variance out
            'denoising': lambda spec: UNet(2, spec['width'], 1)}      # z and valid cells in; the reconstruction out
VARIANCE_FLOOR = 1e-3                        # of the inpainting net's predicted variance
LESION_SIZES_CM = [(0, 1.2), (1.2, 2.0), (2.0, 3.0), (3.0, 9.0)]
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_SD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def fit_standardisation(pairs, scale, fold, other_foot):
    """Per-cell mean and SD of the signal over the lesion-free feet outside `fold`, on the cells at least
    POPULATION_MIN_FEET of them cover."""
    signal, valid = pair_signals(pairs, scale, np.flatnonzero(S.FOLDS != fold), other_foot)
    count, covered, mean = covered_mean(signal, valid)
    centred = np.where(valid & covered, signal - mean, 0.0)
    sd = np.sqrt((centred ** 2).sum(0) / np.maximum(count, 1))
    return dict(covered=covered, mean=mean, sd=np.maximum(sd, SD_FLOOR_DEGC))


def standardised(signal, w, fit):
    return np.where(w, (signal - fit['mean']) / fit['sd'], 0.0)


def standardised_feet(pairs, scale, fit, other_foot):
    """(z float32, w) of every pair under a standardisation; w the valid, covered cells."""
    signal, valid = pair_signals(pairs, scale, np.arange(len(scale)), other_foot)
    w = valid & fit['covered']
    return standardised(signal, w, fit).astype(np.float32), w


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
    """The backbone's features (n, 32, 12, channels) of standardised maps z (n, 128, 48): z mapped to [0, 1] over
    [-3, 3], repeated over three channels, each map averaged over 3 x 3 neighbours (PatchCore's local aggregation)."""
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
    """Greedy k-centre selection of coreset_share of the memory, distances in a random projection (PatchCore section 3.3)."""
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
    centred = np.where(valid[..., None], features - mean, 0)
    covariance = np.einsum('nhwi,nhwj->hwij', centred, centred) / np.maximum(count - 1, 1)[..., None, None]
    return dict(mean=mean, precision=np.linalg.inv(covariance + spec['ridge'] * np.eye(spec['channels'])), modelled=count >= spec['min_feet'])


def smoothed_map(spec, coarse, shape):
    """A patch score map (n, 32, 12) upsampled to the cell grid and smoothed with a Gaussian of smoothing_cells."""
    fine = F.interpolate(torch.tensor(coarse, dtype=torch.float32)[:, None], size=shape, mode='bilinear', align_corners=False)[:, 0].numpy()
    return ndimage.gaussian_filter(fine, (0, spec['smoothing_cells'], spec['smoothing_cells']))


def patchcore_maps(spec, model, z, w, cell_cm):
    features = patchcore_features(spec, z)
    nearest = nearest_distance(features.reshape(-1, features.shape[-1]), model).reshape(features.shape[:3])
    return smoothed_map(spec, nearest, z.shape[1:])


def padim_maps(spec, model, z, w, cell_cm):
    centred = padim_features(spec, z) - model['mean']
    mahalanobis = np.sqrt(np.maximum(np.einsum('nhwi,hwij,nhwj->nhw', centred, model['precision'], centred), 0))
    return smoothed_map(spec, np.where(model['modelled'], mahalanobis, 0.0), z.shape[1:])


def predict_hidden(net, z, visible, hidden):
    """The inpainting net's mean and variance (floored) of every cell: it reads z on the visible cells, the visible
    flag and the hidden flag."""
    mean, raw = net(torch.stack([torch.where(visible, z, 0.0), visible.float(), hidden.float()], 1))
    return mean, F.softplus(raw) + VARIANCE_FLOOR


def training_discs(spec, valid, cell_cm, rng):
    """1 to most_discs discs per foot, centred on valid cells, radius uniform in train_radii_cm, kept on valid cells."""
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
    train = np.flatnonzero(S.FOLDS != fold)
    net = NETS['inpainting'](spec).to(device)
    optimiser = torch.optim.AdamW(net.parameters(), lr=spec['learning_rate'])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, spec['steps'])
    for _ in range(spec['steps']):
        batch = rng.choice(train, spec['batch'])
        hidden = torch.tensor(training_discs(spec, w[batch], scale[batch], rng), device=device)
        clean, valid = torch.tensor(z[batch], device=device), torch.tensor(w[batch], device=device)
        mean, variance = predict_hidden(net, clean, valid & ~hidden, hidden)
        loss = (0.5 * (torch.log(variance) + (clean - mean) ** 2 / variance))[hidden].mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()
    return net.cpu().eval()


def lattice(spec, shape, cell_cm, radius_cm):
    """The passes' hidden discs of radius_cm on a lattice and, per cell, the pass whose disc centre is nearest to it (always
    inside it): lattice_passes x lattice_passes passes, the discs of one pass four radii apart."""
    rows, cols = shape
    passes = spec['lattice_passes']
    step = radius_cm / np.asarray(cell_cm)
    centres = [np.arange(step[k] / 2, shape[k] + step[k] / 2, step[k]) for k in range(2)]
    r, c = np.mgrid[:rows, :cols]
    nearest = [np.clip(np.round((grid - step[k] / 2) / step[k]), 0, len(centres[k]) - 1).astype(int) for k, grid in enumerate([r, c])]
    owner = (nearest[0] % passes) * passes + nearest[1] % passes
    hidden = np.zeros((passes ** 2, rows, cols), bool)
    for a, r0 in enumerate(centres[0]):
        for b, c0 in enumerate(centres[1]):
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
    train = np.flatnonzero(S.FOLDS != fold)
    net = NETS['denoising'](spec).to(device)
    optimiser = torch.optim.AdamW(net.parameters(), lr=spec['learning_rate'])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, spec['steps'])
    for _ in range(spec['steps']):
        batch = rng.choice(train, spec['batch'])
        clean, valid = torch.tensor(z[batch], device=device), torch.tensor(w[batch], device=device)
        coarse = torch.randn(spec['batch'], 1, *spec['noise_grid'], generator=generator) * spec['noise_sd']
        noise = F.interpolate(coarse, size=clean.shape[1:], mode='bilinear', align_corners=False)[:, 0]
        loss = ((reconstruct(net, clean + noise.to(device) * valid, valid) - clean) ** 2)[valid].mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()
    return net.cpu().eval()


def denoising_maps(spec, model, z, w, cell_cm):
    with torch.no_grad():
        residual = np.where(w, z - reconstruct(model, torch.tensor(z), torch.tensor(w)).numpy(), 0.0)
    return matched_maps(residual, w, cell_cm, spec['fwhm_cm'])


FIT = {'patchcore': fit_patchcore, 'padim': fit_padim}
TRAIN = {'inpainting': train_inpainting, 'denoising': train_denoising}
MAPS = {'patchcore': patchcore_maps, 'padim': padim_maps, 'inpainting': inpainting_maps, 'denoising': denoising_maps}


def foot_scores(name, spec, model, fit, foot, rows, tables):
    """The row's toe and body outputs, whole-region maxima and peak distances (columns <row>_toe, _body, _toe_foot,
    _toe_peak_cm, _body_foot, _body_peak_cm) for the given cache rows of one INAOE foot."""
    cache = load_cache(foot, tables)
    temp, mask, zone, cell_cm = cache['temp'][rows], cache['mask'][rows], cache['zone'][rows], cache['cm'][rows]
    ref_temp, ref_mask = cache['ref_temp'][0], cache['ref_mask'][0]
    planes = foot_planes(temp, mask, ref_temp, ref_mask, cell_cm[0], PLAIN).numpy().astype(np.float64)
    signal, valid = signal_and_validity(planes, reads_other_foot(spec))
    w = valid & fit['covered']
    z = standardised(signal, w, fit).astype(np.float32)
    maps = MAPS[spec['detector']](spec, model, z, w, cell_cm[0])
    reads = [read_columns(name, statistic_map, scored_region(m, ref_mask, NET_RECIPE[spec['net']]), lesion_zone, c)
             for statistic_map, m, lesion_zone, c in zip(maps, mask, zone, cell_cm)]
    return pd.DataFrame(dict(dataset='INAOE', foot=foot, cache_row=rows)).join(pd.DataFrame(reads))


def fold_inputs(spec, fold):
    """The INAOE pairs, their cell sizes, and the standardisation fitted on the lesion-free feet outside `fold`."""
    pairs, scale = load(FROZEN_V2)
    return pairs, scale, fit_standardisation(pairs, scale, fold, reads_other_foot(spec))


def fold_scores(name, fold, weights, reads, tables):
    """The row's scores for the reads of the feet of one fold, from a model fitted on the feet outside it (the feature
    detectors) or read from weights/fold<fold>.pt (the nets)."""
    spec = ROWS[name]
    pairs, scale, fit = fold_inputs(spec, fold)
    if spec['detector'] in FIT:
        z, w = standardised_feet(pairs, scale, fit, reads_other_foot(spec))
        train = np.flatnonzero(S.FOLDS != fold)
        model = FIT[spec['detector']](spec, z[train], w[train])
    else:
        model = NETS[spec['detector']](spec)
        model.load_state_dict(torch.load(weights / f'fold{fold}.pt'))
        model.eval()
    feet = [foot for foot in sorted(reads) if S.FOLDS[foot] == fold]
    return pd.concat([foot_scores(name, spec, model, fit, foot, reads[foot], tables) for foot in feet], ignore_index=True)


def train_fold(name, fold, weights, device):
    spec = ROWS[name]
    pairs, scale, fit = fold_inputs(spec, fold)
    z, w = standardised_feet(pairs, scale, fit, reads_other_foot(spec))
    net = TRAIN[spec['detector']](spec, z, w, scale, fold, device)
    torch.save(net.state_dict(), weights / f'fold{fold}.pt')


def lesion_groups(lesions):
    """All lesions, the toe and sole lesions, and the diameter bins."""
    diameter = lesions.diameter_cm
    toes = lesions.zone.isin(list(TOE_ZONES)).to_numpy()
    return {'all': np.ones(len(lesions), bool), 'toes': toes, 'sole': ~toes,
            **{f'{lo:g}-{hi:g} cm': ((diameter >= lo) & (diameter < hi)).to_numpy() for lo, hi in LESION_SIZES_CM}}


def against_net(official, scores, name, net):
    """By lesion group, the located sensitivity of the net (method) and of the row (best), their difference (gap) and its
    interval, from comparison.criteria.comparison. The row is registered as a net is: split between its toe and body
    outputs at the toe share of the net it shadows."""
    free, lesions = units_and_lesions(official, scores, {name: net})
    groups = lesion_groups(lesions)
    result = C.comparison(free, lesions, lambda units: C.SHARE, groups, net, [name], credit='located')
    return pd.DataFrame([dict(row=name, versus=net, group=g, lesions=int(groups[g].sum()), **r) for g, r in result.items()])


def write_comparison(official, scores, name, net, out):
    comparison = against_net(official, scores, name, net)
    comparison.to_csv(out / f'{name}_comparison.csv', index=False)
    print(comparison.round(3).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command', required=True)
    train = commands.add_parser('train')
    train.add_argument('row', choices=[row for row, spec in ROWS.items() if spec['detector'] in TRAIN])
    train.add_argument('--weights', type=Path, required=True)
    train.add_argument('--device', default='cpu')
    score = commands.add_parser('score')
    score.add_argument('row', choices=list(ROWS))
    score.add_argument('--weights', type=Path)
    score.add_argument('--out', type=Path, required=True)
    score.add_argument('--tables', type=Path, default=C.TABLES)
    score.add_argument('--workers', type=int, default=1)
    compare = commands.add_parser('compare')
    compare.add_argument('row')
    compare.add_argument('--net', choices=list(NET_RECIPE), required=True)
    compare.add_argument('--scores', type=Path, required=True)
    compare.add_argument('--out', type=Path, required=True)
    compare.add_argument('--tables', type=Path, default=C.TABLES)
    args = parser.parse_args()
    torch.set_num_threads(1)
    scoring_threads = 4   # the stored scores' thread count: fold 3's greedy coreset has a near-tie (1-2 float32 eps at
                          # step 1074 of 7823) whose winner flips with the summation order of another thread count
    if args.command == 'train':
        args.weights.mkdir(parents=True, exist_ok=True)
        for fold in FOLDS:
            train_fold(args.row, fold, args.weights, args.device)
    elif args.command == 'score':
        official = C.tables(args.tables)
        reads = {foot: rows for foot, (rows, _) in foot_reads(official).items()}
        with Pool(args.workers, initializer=torch.set_num_threads, initargs=(scoring_threads,)) as pool:
            scores = pd.concat(pool.starmap(fold_scores, [(args.row, fold, args.weights, reads, args.tables) for fold in FOLDS]), ignore_index=True)
        args.out.mkdir(parents=True, exist_ok=True)
        scores.to_csv(args.out / f'{args.row}_scores.csv', index=False)
        write_comparison(official, scores, args.row, ROWS[args.row]['net'], args.out)
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        write_comparison(C.tables(args.tables), pd.read_csv(args.scores), args.row, args.net, args.out)
