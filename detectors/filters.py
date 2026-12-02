"""The detectors on the measurement layer that are not trained, each compared with the reading of the model whose images
and reading region it takes. Their settings are in configs/detectors.json.

  whitened_matched_filter  the signal e is the target's deviation from its own mean, or with both feet that deviation
                 minus the other foot's on the cells both cover. Fitted on the lesion-free INAOE feet outside a read's
                 fold, e has a mean mu per cell (cells covered by POPULATION_MIN_FEET feet or more) and a background
                 covariance V diag(variance) V^T + diag(D) over the valid cells: V the leading `components` principal
                 components of e - mu, D the per-cell variance of what they leave, floored at sd_floor_degc squared. The
                 statistic at x is the likelihood ratio for a rise of Gaussian shape k (FWHM fwhm_cm) centered there,
                 s_x^T C^-1 (e - mu) / sqrt(s_x^T C^-1 s_x), s_x = k(x - .), by the Woodbury identity.
  center_surround  a map is read inside the reading region, from the target's own temperatures (own_temperature) or from
                 its tolerant difference to the other foot (tolerant_difference, detectors/rules.py), through the bank of
                 Gaussian centers minus their surround (a Gaussian of `surround` times the width), or without it. It is
                 standardized by the lesion-free feet outside the read's fold, either by one SD per bank scale ('scale')
                 or per cell ('cell', where null_min_feet feet or more hold it), and the statistic of a cell is the
                 largest standardized value over the bank's scales.

A read's two outputs are the largest statistic over the reading region in the toe rows and in the rest, inside the
lesion's zone for a lesion read (alarm.net.toe_body); each is also read over the whole region with the distance from its
peak to the lesion's center (alarm.score.foot_peaks).

    OMP_NUM_THREADS=1 uv run python -m detectors.filters --out <folder> [--tables <lesions build>]
writes filters_scores.csv, every filter's columns on the build's lesion-free reads and its lesion reads at RISE.
"""
import argparse
import json
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import ndimage

from alarm import score as S
from alarm.net import POPULATION_MIN_FEET, pair_planes, pair_tensors, scored_region, toe_body
from data.inaoe import N_FOLDS, REPORTED
from detectors.rules import TOLERANCE_CM, tolerant_difference
from layer.cells import inaoe_pairs, person_folds
from lesions.build import main_reads, stored_cells, stored_reads

CONFIG = json.loads(Path('configs/detectors.json').read_text())
BANK = CONFIG['bank']
WHITENED = {name: spec for name, spec in CONFIG['detectors'].items() if spec['kind'] == 'whitened_matched_filter'}
CENTER_SURROUND = {name: spec for name, spec in CONFIG['detectors'].items() if spec['kind'] == 'center_surround'}
FILTERS = WHITENED | CENTER_SURROUND
FWHM_PER_SIGMA = 2 * np.sqrt(2 * np.log(2))
ROUNDED_FWHM_PER_SIGMA = 2.355               # the bank's


def reads_other_foot(spec):
    return spec['reading'] == 'two_foot'


def kernel_1d(sigma):
    """The Gaussian template along one axis, truncated at three sigma, height 1."""
    radius = int(np.ceil(3 * sigma))
    return np.exp(-np.arange(-radius, radius + 1) ** 2 / (2 * sigma ** 2))


def correlate(maps, g_rows, g_cols):
    """Maps correlated with the separable template g_rows x g_cols, nothing beyond the grid."""
    return ndimage.correlate1d(ndimage.correlate1d(maps, g_rows, axis=-2, mode='constant'), g_cols, axis=-1, mode='constant')


def signal_and_validity(planes, other_foot):
    """The whitened filter's signal and its valid cells from a batch of alarm.net.pair_planes (numpy, float64)."""
    valid = planes[:, 1] > 0
    signal = planes[:, 0]
    if other_foot:
        valid = valid & (planes[:, 3] > 0)
        signal = signal - planes[:, 2]
    return signal * valid, valid


def pair_signals(pairs, scale, rows, other_foot):
    """The signal and its valid cells (float64) of the INAOE pairs at `rows`, on the layer's cells."""
    planes = pair_planes(*(torch.tensor(pairs[name][rows]) for name in ('temp', 'mask', 'ref_temp', 'ref_mask')),
                         *torch.tensor(scale[rows].T.astype(np.float32)))
    return signal_and_validity(planes.numpy().astype(np.float64), other_foot)


def read_signals(spec, temp, mask, ref_temp, ref_mask, cell_cm):
    """The signal and its valid cells (float64) of the reads of one target foot against one other foot and cell size."""
    planes = pair_planes(*pair_tensors(temp, mask, ref_temp, ref_mask, cell_cm))
    return signal_and_validity(planes.numpy().astype(np.float64), reads_other_foot(spec))


def covered_mean(signal, valid):
    """The number of feet that cover each cell, whether at least POPULATION_MIN_FEET do, and the mean of the signal over
    them on the covered cells (0 elsewhere)."""
    count = valid.sum(0)
    covered = count >= POPULATION_MIN_FEET
    return count, covered, np.where(covered, signal.sum(0) / np.maximum(count, 1), 0.0)


def fit_background(pairs, scale, fold, spec):
    """The whitened filter's background on the lesion-free INAOE feet outside `fold`, every pair of those folds, of
    people with and without diabetes: per-cell mean of the signal over the cells at least POPULATION_MIN_FEET feet cover, the leading
    principal components of the signal minus it with their variances, and the per-cell variance left after projecting
    them out."""
    train = np.where(person_folds() != fold)[0]
    signal, valid = pair_signals(pairs, scale, train, reads_other_foot(spec))
    count, covered, mean = covered_mean(signal, valid)
    centered = np.where(valid & covered, signal - mean, 0.0).reshape(len(train), -1)
    _, singular, rows = np.linalg.svd(centered, full_matrices=False)
    components = spec['components']
    loadings = rows[:components].T
    left = centered - centered @ loadings @ loadings.T
    residual = (left ** 2 * valid.reshape(len(train), -1)).sum(0) / np.maximum(count.reshape(-1), 1)
    return dict(covered=covered, mean=mean, loadings=loadings, variance=singular[:components] ** 2 / len(train),
                residual=np.maximum(residual, spec['sd_floor_degc'] ** 2).reshape(covered.shape))


def whitened_statistic(signal, valid, fit, g_rows, g_cols):
    """The likelihood-ratio map of one read for the template g_rows x g_cols, -inf where its denominator vanishes.
    With P = diag(w / D) on the valid, covered cells w: s^T C^-1 r = s^T P r - (s^T P V) M^-1 (V^T P r) and
    s^T C^-1 s = s^T P s - (s^T P V) M^-1 (V^T P s), M = diag(1 / variance) + V^T P V; s^T P V is the template
    correlated with P V."""
    w = valid & fit['covered']
    r = np.where(w, signal - fit['mean'], 0.0)
    precision = w / fit['residual']
    weighted = precision.reshape(-1, 1) * fit['loadings']
    inverse = np.linalg.inv(np.diag(1 / fit['variance']) + weighted.T @ fit['loadings'])
    smoothed = correlate(weighted.T.reshape(len(fit['variance']), *w.shape), g_rows, g_cols)
    numerator = correlate(precision * r, g_rows, g_cols) - np.einsum('jxy,j->xy', smoothed, inverse @ (weighted.T @ r.reshape(-1)))
    denominator = correlate(precision, g_rows ** 2, g_cols ** 2) - np.einsum('jxy,jl,lxy->xy', smoothed, inverse, smoothed)
    return np.where(denominator > 1e-9, numerator / np.sqrt(np.maximum(denominator, 1e-9)), -np.inf)


def whitened_maps(spec, fit, temp, mask, ref_temp, ref_mask, cell_cm):
    """The whitened filter's statistic map of each read of one target foot (reads x rows x cols) against one other foot
    and one cell size."""
    signal, valid = read_signals(spec, temp, mask, ref_temp, ref_mask, cell_cm)
    g_rows, g_cols = (kernel_1d(spec['fwhm_cm'] / FWHM_PER_SIGMA / cm) for cm in cell_cm)
    return [whitened_statistic(s, v, fit, g_rows, g_cols) for s, v in zip(signal, valid)]


def normalized_smoothing(values, valid, sigma):
    weighted = ndimage.gaussian_filter(np.where(valid, values, 0.0), sigma, mode='constant')
    weight = ndimage.gaussian_filter(valid.astype(float), sigma, mode='constant')
    return weighted / np.maximum(weight, 1e-6)


def center_surround_bank(values, valid, cell_cm):
    """(scale, row, col) center-minus-surround maps of the values over the valid cells; NaN off them."""
    maps = []
    for fwhm in BANK['fwhm_cm']:
        sigma = fwhm / ROUNDED_FWHM_PER_SIGMA / np.asarray(cell_cm)
        maps.append(normalized_smoothing(values, valid, sigma) - normalized_smoothing(values, valid, BANK['surround'] * sigma))
    return np.where(valid, np.stack(maps), np.nan)


def reading(spec, temp, mask, ref_temp, ref_mask, cell_cm, region):
    """One read's map before standardizing, NaN outside the region: the target's own temperatures on its mask, or its
    tolerant difference to the other foot minus the mean difference over the cells both cover, on the region; through
    the bank when the filter has one."""
    if spec['source'] == 'tolerant_difference':
        overlap = mask & ref_mask
        values = tolerant_difference(temp, ref_temp, ref_mask, TOLERANCE_CM, *cell_cm) - (temp[overlap].mean() - ref_temp[overlap].mean())
        valid = region
    else:
        values, valid = temp, mask
    mapped = center_surround_bank(values, valid, cell_cm) if spec['bank'] else np.where(valid, values, np.nan)
    return np.where(region, mapped, np.nan)


def reading_key(spec):
    """What a reading depends on: the filters that share it share its computation."""
    return spec['reading'], spec['source'], spec['bank']


def scored_regions(mask, ref_mask):
    """{reading: the scored region of each read} for the reads' masks against one other foot's."""
    return {reading: [scored_region(m, ref_mask, reading == 'two_foot') for m in mask] for reading in ('two_foot', 'one_foot')}


def center_surround_readings(temp, mask, ref_temp, ref_mask, cell_cm, regions):
    """{filter: its reading of each read before standardizing} of the center-surround filters; filters that share their
    images, source and bank share one reading per read."""
    specs = {reading_key(spec): spec for spec in CENTER_SURROUND.values()}
    shared = {key: [reading(spec, t, m, ref_temp, ref_mask, c, r) for t, m, c, r in zip(temp, mask, cell_cm, regions[spec['reading']])]
              for key, spec in specs.items()}
    return {name: shared[reading_key(spec)] for name, spec in CENTER_SURROUND.items()}


def fit_null(spec, readings):
    """The standardization of a center-surround filter from the lesion-free readings of its feet (float32, in foot order)."""
    stack = np.stack(readings).astype(float)
    if spec['standardized_by'] == 'scale':
        return dict(sd=np.array([np.nanstd(stack[:, s]) for s in range(len(BANK['fwhm_cm']))]))
    enough = np.isfinite(stack).sum(0) >= spec['null_min_feet']
    return dict(mean=np.nanmean(stack, 0), sd=np.where(enough, np.nanstd(stack, 0), np.nan))


def standardized_statistic(spec, null, raw):
    """A read's (row, col) statistic map: the standardized reading, the largest over the bank's scales, -inf where it is undefined."""
    z = raw / null['sd'][:, None, None] if spec['standardized_by'] == 'scale' else (raw - null['mean']) / null['sd']
    z = np.where(np.isnan(z), -np.inf, z)
    return z.max(0) if spec['bank'] else z


def free_readings(directory, foot, row):
    """{filter: the lesion-free read of one foot before standardizing, float32} of the center-surround filters."""
    cells = stored_cells(directory, foot)
    temp, mask, cell_cm = cells['temp'][[row]], cells['mask'][[row]], cells['cm'][[row]]
    ref_temp, ref_mask = cells['ref_temp'][0], cells['ref_mask'][0]
    readings = center_surround_readings(temp, mask, ref_temp, ref_mask, cell_cm, scored_regions(mask, ref_mask))
    return {name: read[0].astype(np.float32) for name, read in readings.items()}


def lesion_free_readings(directory, reads, workers):
    """{foot: free_readings} of every foot of reads ({foot: cache rows, the lesion-free read's first})."""
    with Pool(workers) as pool:
        return dict(zip(reads, pool.starmap(free_readings, [(directory, foot, rows[0]) for foot, rows in reads.items()])))


def fit_fold(fold, pairs, scale, readings):
    """{filter: fit} for the reads of one fold, fitted on the lesion-free feet outside it: the whitened filters'
    backgrounds on the pairs, the center-surround filters' standardizations on the readings."""
    outside = [readings[foot] for foot in sorted(readings) if person_folds()[foot] != fold]
    return {name: fit_background(pairs, scale, fold, spec) for name, spec in WHITENED.items()} | \
           {name: fit_null(spec, [reading[name] for reading in outside]) for name, spec in CENTER_SURROUND.items()}


def read_columns(name, statistic_map, region, zone, cell_cm):
    """One read's columns of a detector: the largest statistic over the region in the toe rows and in the rest (inside the
    lesion's zone), and each output's largest value over the whole region with its peak distance (<name>_toe, _body,
    _toe_foot, _toe_peak_cm, _body_foot, _body_peak_cm)."""
    toe, body = toe_body(statistic_map, region, zone)
    return {f'{name}_toe': toe, f'{name}_body': body} | {f'{name}_{k}': v for k, v in S.foot_peaks(statistic_map, region, zone, cell_cm).items()}


def foot_scores(directory, foot, rows, fits):
    """Every filter's at-lesion toe and body statistics, whole-region maxima and peak distances (columns <filter>_toe,
    _body, _toe_foot, _toe_peak_cm, _body_foot, _body_peak_cm) for the given cache rows of one INAOE foot."""
    cells = stored_cells(directory, foot)
    temp, mask, zone, cell_cm = cells['temp'][rows], cells['mask'][rows], cells['zone'][rows], cells['cm'][rows]
    ref_temp, ref_mask = cells['ref_temp'][0], cells['ref_mask'][0]
    regions = scored_regions(mask, ref_mask)
    readings = center_surround_readings(temp, mask, ref_temp, ref_mask, cell_cm, regions)
    columns = [pd.DataFrame(dict(dataset='INAOE', foot=foot, cache_row=rows))]
    for name, spec in FILTERS.items():
        if name in WHITENED:
            maps = whitened_maps(spec, fits[name], temp, mask, ref_temp, ref_mask, cell_cm[0])
        else:
            maps = [standardized_statistic(spec, fits[name], raw) for raw in readings[name]]
        columns.append(pd.DataFrame([read_columns(name, m, r, z, c) for m, r, z, c in zip(maps, regions[spec['reading']], zone, cell_cm)]))
    return pd.concat(columns, axis=1)


def filter_scores(directory, workers):
    """foot_scores of every INAOE foot of a lesions build, each read with the fits of its own fold."""
    reads = main_reads(stored_reads(directory))
    readings = lesion_free_readings(directory, reads, workers)
    pairs, scale = inaoe_pairs()
    fits = {fold: fit_fold(fold, pairs, scale, readings) for fold in range(N_FOLDS)}
    with Pool(workers) as pool:
        return pd.concat(pool.starmap(foot_scores, [(directory, foot, rows, fits[person_folds()[foot]]) for foot, rows in reads.items()], chunksize=1),
                         ignore_index=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--tables', type=Path, default=REPORTED / 'lesions')
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore', category=RuntimeWarning)     # cells no foot covers
    args.out.mkdir(parents=True, exist_ok=True)
    filter_scores(args.tables, args.workers).to_csv(args.out / 'filters_scores.csv', index=False)
    print('wrote', args.out / 'filters_scores.csv')
