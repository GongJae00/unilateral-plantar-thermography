"""The detectors on the measurement layer that are not trained, set against the learned alarm and the clinical rules on
INAOE's +2 degC planted lesions with located credit (comparison.criteria): the whitened matched filter and the
centre-surround filters of protocol addendum 11(e), each shadowing the net whose reading region and toe share it takes.
Their settings are configs/detectors.json: 'filters', and the 'banks' they name.

  whitened_matched_filter  the signal e is the target's deviation from its own mean, or that deviation minus the other
                 foot's on the cells both cover (for the filters that shadow the two-foot net). Fitted on the lesion-free
                 INAOE feet outside a read's fold, e has a mean mu per cell (cells covered by POPULATION_MIN_FEET feet or
                 more) and a background covariance V diag(variance) V^T + diag(D) over the valid cells: V the leading
                 `components` principal components of e - mu, D the per-cell variance of what they leave, floored at
                 sd_floor_degc squared. The statistic at x is the likelihood ratio for a rise of Gaussian shape k (FWHM
                 fwhm_cm) centred there, s_x^T C^-1 (e - mu) / sqrt(s_x^T C^-1 s_x), s_x = k(x - .), by the Woodbury
                 identity.
  centre_surround  a map is read inside the shadowed net's reading region, from the target's own temperatures
                 (own_temperature) or from its tolerant difference to the other foot (tolerant_difference,
                 comparison.rules), through a bank of Gaussian centres minus their surround (a Gaussian of surround
                 times the width) at the bank's FWHMs, or without one. It is standardised by the lesion-free feet
                 outside the read's fold, either by one SD per bank scale ('scale') or per cell ('cell', where
                 null_min_feet feet or more hold it), and the statistic of a cell is the largest standardised value over
                 the bank's scales.

A read's two outputs are the largest statistic over the shadowed net's reading region in the toe rows and in the rest,
inside the lesion's zone for a lesion read (alarm.net.toe_body); each is also read over the whole region with the
distance from its peak to the lesion's centre (alarm.score.foot_peaks), as comparison.criteria credits located
sensitivity. Each filter is compared as a net is: against the net it shadows, against that net's rules, and by the share
of the net's located lead over its rules that it recovers, on comparison.criteria's paired resampling of persons.

    PYTHONPATH=. OMP_NUM_THREADS=1 uv run python -m comparison.filters --out <folder>

writes located_scores.csv (every lesion-free read and +2 degC lesion read of comparison.criteria.TABLES with each
filter's columns), comparisons.csv, and null_all_folds.npz, the standardisations of every lesion-free INAOE foot pooled,
which a real-lesion read standardises by.
"""
import argparse
import json
import time
import warnings
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import ndimage

from alarm import score as S
from alarm.net import POPULATION_MIN_FEET, alarm_planes, foot_planes, scored_region, toe_body
from comparison import criteria as C
from comparison.real_lesions import DECIDABLE_HALF_WIDTH
from comparison.rules import TOLERANCE_CM, tolerant_difference
from data.inaoe import load
from layer.cells import FROZEN_V2

CONFIG = json.loads(Path('configs/detectors.json').read_text())
BANKS = CONFIG['banks']
FILTERS = CONFIG['filters']
WHITENED = {name: spec for name, spec in FILTERS.items() if spec['detector'] == 'whitened_matched_filter'}
CENTRE_SURROUND = {name: spec for name, spec in FILTERS.items() if spec['detector'] == 'centre_surround'}
NET_OF = {name: spec['net'] for name, spec in FILTERS.items()}
NET_RECIPE = {'final': C.STOCK['two_foot'], 'one_net': C.STOCK['one_foot']}
RULES_OF = {'final': C.RULES, 'one_net': C.PLACED_RULES}
FAMILY = {'final': 'two', 'one_net': 'one'}
PLAIN = {'other_foot': 'plain'}              # the other foot as net_inputs gives it
FOLDS = np.unique(S.FOLDS)
KEY = ['dataset', 'foot', 'cache_row']
FWHM_PER_SIGMA = 2 * np.sqrt(2 * np.log(2))
ROUNDED_FWHM_PER_SIGMA = 2.355               # the bank's, as N184 set it


def reads_other_foot(spec):
    """Whether a detector's signal is the target's deviation minus the other foot's: it is for those that shadow the two-foot net."""
    return spec['net'] == 'final'


def kernel_1d(sigma):
    """The Gaussian template along one axis, truncated at three sigma, height 1."""
    radius = int(np.ceil(3 * sigma))
    return np.exp(-np.arange(-radius, radius + 1) ** 2 / (2 * sigma ** 2))


def correlate(maps, g_rows, g_cols):
    """Maps correlated with the separable template g_rows x g_cols, nothing beyond the grid."""
    return ndimage.correlate1d(ndimage.correlate1d(maps, g_rows, axis=-2, mode='constant'), g_cols, axis=-1, mode='constant')


def signal_and_validity(planes, other_foot):
    """The whitened filter's signal and its valid cells from a batch of the nets' input planes (numpy, float64)."""
    valid = planes[:, 1] > 0
    signal = planes[:, 0]
    if other_foot:
        valid = valid & (planes[:, 3] > 0)
        signal = signal - planes[:, 2]
    return signal * valid, valid


def pair_signals(pairs, scale, rows, other_foot):
    """The signal and its valid cells (float64) of the INAOE pairs at `rows`, on the layer's cells."""
    planes = alarm_planes(torch.tensor(pairs['temp'][rows]), torch.tensor(pairs['mask'][rows]), torch.tensor(pairs['ref_temp'][rows]),
                          torch.tensor(pairs['ref_mask'][rows]), torch.tensor(scale[rows, 0].astype(np.float32)),
                          torch.tensor(scale[rows, 1].astype(np.float32)), PLAIN)
    return signal_and_validity(planes.numpy().astype(np.float64), other_foot)


def covered_mean(signal, valid):
    """The number of feet that cover each cell, whether at least POPULATION_MIN_FEET do, and the mean of the signal over
    them on the covered cells (0 elsewhere)."""
    count = valid.sum(0)
    covered = count >= POPULATION_MIN_FEET
    return count, covered, np.where(covered, signal.sum(0) / np.maximum(count, 1), 0.0)


def fit_background(pairs, scale, fold, spec):
    """The whitened filter's background on the lesion-free INAOE feet outside `fold`, every pair of those folds, control
    and diabetic: per-cell mean of the signal over the cells at least POPULATION_MIN_FEET feet cover, the leading
    principal components of the signal minus it with their variances, and the per-cell variance left after projecting
    them out."""
    train = np.where(S.FOLDS != fold)[0]
    signal, valid = pair_signals(pairs, scale, train, reads_other_foot(spec))
    count, covered, mean = covered_mean(signal, valid)
    centred = np.where(valid & covered, signal - mean, 0.0).reshape(len(train), -1)
    _, singular, rows = np.linalg.svd(centred, full_matrices=False)
    components = spec['components']
    loadings = rows[:components].T
    left = centred - centred @ loadings @ loadings.T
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
    planes = foot_planes(temp, mask, ref_temp, ref_mask, cell_cm, PLAIN).numpy().astype(np.float64)
    signal, valid = signal_and_validity(planes, reads_other_foot(spec))
    g_rows, g_cols = (kernel_1d(spec['fwhm_cm'] / FWHM_PER_SIGMA / cm) for cm in cell_cm)
    return [whitened_statistic(s, v, fit, g_rows, g_cols) for s, v in zip(signal, valid)]


def normalised_smoothing(values, valid, sigma):
    weighted = ndimage.gaussian_filter(np.where(valid, values, 0.0), sigma, mode='constant')
    weight = ndimage.gaussian_filter(valid.astype(float), sigma, mode='constant')
    return weighted / np.maximum(weight, 1e-6)


def centre_surround_bank(values, valid, cell_cm, bank):
    """(scale, row, col) centre-minus-surround maps of the values over the valid cells; NaN off them."""
    maps = []
    for fwhm in bank['fwhm_cm']:
        sigma = fwhm / ROUNDED_FWHM_PER_SIGMA / np.asarray(cell_cm)
        maps.append(normalised_smoothing(values, valid, sigma) - normalised_smoothing(values, valid, bank['surround'] * sigma))
    return np.where(valid, np.stack(maps), np.nan)


def reading(spec, temp, mask, ref_temp, ref_mask, cell_cm, region):
    """One read's map before standardising, NaN outside the region: the target's own temperatures on its mask, or its
    tolerant difference to the other foot minus the mean difference over the cells both cover, on the region; through
    the bank when the filter has one."""
    if spec['source'] == 'tolerant_difference':
        overlap = mask & ref_mask
        values = tolerant_difference(temp, ref_temp, ref_mask, TOLERANCE_CM, *cell_cm) - (temp[overlap].mean() - ref_temp[overlap].mean())
        valid = region
    else:
        values, valid = temp, mask
    mapped = centre_surround_bank(values, valid, cell_cm, BANKS[spec['bank']]) if spec['bank'] else np.where(valid, values, np.nan)
    return np.where(region, mapped, np.nan)


def reading_key(spec):
    """What a reading depends on: the filters that share it share its computation."""
    return spec['net'], spec['source'], spec['bank']


def regions_by_net(mask, ref_mask):
    """{net: the scored region of each read} for the reads' masks against one other foot's."""
    return {net: [scored_region(m, ref_mask, recipe) for m in mask] for net, recipe in NET_RECIPE.items()}


def centre_surround_readings(temp, mask, ref_temp, ref_mask, cell_cm, regions):
    """{filter: its reading of each read before standardising} of the centre-surround filters; filters that share their net,
    source and bank share one reading per read."""
    specs = {reading_key(spec): spec for spec in CENTRE_SURROUND.values()}
    shared = {key: [reading(spec, t, m, ref_temp, ref_mask, c, r) for t, m, c, r in zip(temp, mask, cell_cm, regions[spec['net']])]
              for key, spec in specs.items()}
    return {name: shared[reading_key(spec)] for name, spec in CENTRE_SURROUND.items()}


def fit_null(spec, readings):
    """The standardisation of a centre-surround filter from the lesion-free readings of its feet (float32, in foot order)."""
    stack = np.stack(readings).astype(float)
    if spec['standardised_by'] == 'scale':
        return dict(sd=np.array([np.nanstd(stack[:, s]) for s in range(len(BANKS[spec['bank']]['fwhm_cm']))]))
    enough = np.isfinite(stack).sum(0) >= spec['null_min_feet']
    return dict(mean=np.nanmean(stack, 0), sd=np.where(enough, np.nanstd(stack, 0), np.nan))


def standardised_statistic(spec, null, raw):
    """A read's (row, col) statistic map: the standardised reading, the largest over the bank's scales, -inf where it is undefined."""
    z = raw / null['sd'][:, None, None] if spec['standardised_by'] == 'scale' else (raw - null['mean']) / null['sd']
    z = np.where(np.isnan(z), -np.inf, z)
    return z.max(0) if spec['bank'] else z


def load_cache(foot, directory=C.TABLES):
    """An INAOE foot's reads. Every read of a foot pairs with one other foot, cache row 0's, and one cell size."""
    return dict(np.load(directory / 'cache' / f'INAOE_{foot:03d}.npz'))


def foot_reads(official):
    """{foot: (cache rows of its lesion-free reads and +2 degC lesion reads, cache row of its last lesion-free read)}."""
    part = official[(official.dataset == 'INAOE') & ((official.read == 'free') | (official.amplitude == C.AMPLITUDE))]
    return {int(foot): (np.sort(rows.cache_row.to_numpy()), int(rows[rows.read == 'free'].cache_row.iloc[-1])) for foot, rows in part.groupby('foot')}


def free_readings(foot, row):
    """{filter: the lesion-free read of one foot before standardising, float32} of the centre-surround filters."""
    cache = load_cache(foot)
    temp, mask, cell_cm = cache['temp'][[row]], cache['mask'][[row]], cache['cm'][[row]]
    ref_temp, ref_mask = cache['ref_temp'][0], cache['ref_mask'][0]
    readings = centre_surround_readings(temp, mask, ref_temp, ref_mask, cell_cm, regions_by_net(mask, ref_mask))
    return {name: read[0].astype(np.float32) for name, read in readings.items()}


def lesion_free_readings(reads, workers):
    """{foot: free_readings} of every foot of reads."""
    with Pool(workers) as pool:
        return dict(zip(reads, pool.starmap(free_readings, [(foot, free_row) for foot, (_, free_row) in reads.items()])))


def fit_pooled_null(readings):
    """{filter: standardisation} of every foot of readings together, as a real-lesion read uses them."""
    return {name: fit_null(spec, [readings[foot][name] for foot in sorted(readings)]) for name, spec in CENTRE_SURROUND.items()}


def fit_fold(fold, pairs, scale, readings):
    """{filter: fit} for the reads of one fold, fitted on the lesion-free feet outside it: the whitened filters'
    backgrounds on the pairs, the centre-surround filters' standardisations on the readings."""
    outside = {foot: r for foot, r in readings.items() if S.FOLDS[foot] != fold}
    return {name: fit_background(pairs, scale, fold, spec) for name, spec in WHITENED.items()} | fit_pooled_null(outside)


def read_columns(name, statistic_map, region, zone, cell_cm):
    """One read's columns of a detector: the largest statistic over the region in the toe rows and in the rest (inside the
    lesion's zone), and each output's largest value over the whole region with its peak distance (<name>_toe, _body,
    _toe_foot, _toe_peak_cm, _body_foot, _body_peak_cm)."""
    toe, body = toe_body(statistic_map, region, zone)
    return {f'{name}_toe': toe, f'{name}_body': body} | {f'{name}_{k}': v for k, v in S.foot_peaks(statistic_map, region, zone, cell_cm).items()}


def foot_scores(foot, rows, fits):
    """Every filter's at-lesion toe and body statistics, whole-region maxima and peak distances (columns <filter>_toe,
    _body, _toe_foot, _toe_peak_cm, _body_foot, _body_peak_cm) for the given cache rows of one INAOE foot."""
    cache = load_cache(foot)
    temp, mask, zone, cell_cm = cache['temp'][rows], cache['mask'][rows], cache['zone'][rows], cache['cm'][rows]
    ref_temp, ref_mask = cache['ref_temp'][0], cache['ref_mask'][0]
    regions = regions_by_net(mask, ref_mask)
    readings = centre_surround_readings(temp, mask, ref_temp, ref_mask, cell_cm, regions)
    columns = [pd.DataFrame(dict(dataset='INAOE', foot=foot, cache_row=rows))]
    for name, spec in FILTERS.items():
        if name in WHITENED:
            maps = whitened_maps(spec, fits[name], temp, mask, ref_temp, ref_mask, cell_cm[0])
        else:
            maps = [standardised_statistic(spec, fits[name], raw) for raw in readings[name]]
        columns.append(pd.DataFrame([read_columns(name, m, r, z, c) for m, r, z, c in zip(maps, regions[spec['net']], zone, cell_cm)]))
    return pd.concat(columns, axis=1)


def located_scores(reads, fits, workers):
    """foot_scores of every foot of reads, each foot read with the fits of its own fold."""
    with Pool(workers) as pool:
        return pd.concat(pool.starmap(foot_scores, [(foot, rows, fits[S.FOLDS[foot]]) for foot, (rows, _) in reads.items()], chunksize=1), ignore_index=True)


def register(nets):
    """Each detector in `nets` ({detector: the net it shadows}) registered in comparison.criteria (SPLIT, TOE_SHARE) as a
    net is: split between its toe and body outputs at the toe share of the net it shadows."""
    for name, net in nets.items():
        C.SPLIT[name] = name
        C.TOE_SHARE[name] = C.TOE_SHARE[net]


def units_and_lesions(official, scores, nets):
    """INAOE's lesion-free units and its +2 degC lesion reads with the columns of the detectors in `nets` ({detector: the
    net it shadows}), registered, as comparison.criteria reads them."""
    register(nets)
    table = official[official.dataset == 'INAOE'].merge(scores, on=KEY, how='left')
    columns = [*C.DETECTOR_COLUMNS, *[f'{name}_{part}' for name in nets for part in ['toe', 'body']]]
    free = table[table.read == 'free'].groupby('unit').agg({**{c: 'max' for c in columns}, 'person': 'first'}).reset_index()
    return free, C.lesion_reads(table, 'INAOE')


def lead_share(free, lesions, filter_name, net, rules):
    """The share of the net's located lead over its best rule that a filter recovers, (filter - best rule) / (net - best
    rule): its point value and 2.5-97.5 percentiles over the same paired person draws as comparison.criteria.comparison."""
    persons = free.person.unique()
    free_rows = {p: np.where(free.person.to_numpy() == p)[0] for p in persons}

    def share_of_lead(units, weights):
        alarms = C.alarms(units, lesions, C.SHARE, [filter_name, net, *rules], credit='located')
        sensitivity = {d: (alarms[d][1] * weights).sum() / weights.sum() for d in [filter_name, net, *rules]}
        best = max(sensitivity[r] for r in rules)
        return (sensitivity[filter_name] - best) / (sensitivity[net] - best)

    point = share_of_lead(free, np.ones(len(lesions)))
    rng = np.random.default_rng(C.SEED)
    draws = []
    for _ in range(C.DRAWS):
        drawn = rng.choice(persons, len(persons))
        weights = lesions.person.map(pd.Series(drawn).value_counts()).fillna(0).to_numpy()
        draws.append(share_of_lead(free.iloc[np.concatenate([free_rows[p] for p in drawn])], weights))
    return point, np.percentile(draws, 2.5), np.percentile(draws, 97.5)


def comparison_task(free, lesions, task):
    kind, net, method = task
    if kind == 'share':
        return lead_share(free, lesions, method, net, RULES_OF[net])
    against = [net] if kind == 'net' else RULES_OF[net]
    return C.comparison(free, lesions, lambda units: C.SHARE, {'all': np.ones(len(lesions), bool)}, method, against, credit='located')['all']


def comparisons(free, lesions, workers):
    """Per net, its located lead over its best rule, then each filter it shadows against the net, against the rules, and
    by its share of that lead (rows of comparisons.csv)."""
    tasks = [('rules', net, net) for net in RULES_OF] + [(kind, net, name) for name, net in NET_OF.items() for kind in ['net', 'rules', 'share']]
    with Pool(workers, initializer=register, initargs=(NET_OF,)) as pool:   # workers started by spawn or forkserver
        results = dict(zip(tasks, pool.map(partial(comparison_task, free, lesions), tasks, chunksize=1)))
    records = []
    for net, family in FAMILY.items():
        records.append(dict(family=family, detector=net, against='best rule', **results[('rules', net, net)]))
        for name in [n for n, shadowed in NET_OF.items() if shadowed == net]:
            versus_net, versus_rules = results[('net', net, name)], results[('rules', net, name)]
            share, share_low, share_high = results[('share', net, name)]
            decidable = (versus_net['high'] - versus_net['low']) / 2 < DECIDABLE_HALF_WIDTH
            records += [dict(family=family, detector=name, against=net, **versus_net, decidable=decidable, reaches_net=bool(decidable and versus_net['high'] >= 0)),
                        dict(family=family, detector=name, against='best rule', **versus_rules, share_of_net_lead=share, share_low=share_low, share_high=share_high)]
    return pd.DataFrame(records)


def store_pooled_null(path, pooled):
    arrays = {f'{name}_{key}': values for name, null in pooled.items() for key, values in null.items()}
    np.savez_compressed(path, **arrays)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(1)
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    official = C.tables(C.TABLES, C.STOCK)
    reads = foot_reads(official)
    readings = lesion_free_readings(reads, args.workers)
    pairs, scale = load(FROZEN_V2)
    fits = {fold: fit_fold(fold, pairs, scale, readings) for fold in FOLDS}
    store_pooled_null(args.out / 'null_all_folds.npz', fit_pooled_null(readings))
    scores = located_scores(reads, fits, args.workers)
    scores.to_csv(args.out / 'located_scores.csv', index=False)
    print(f'scored {len(reads)} feet, {len(scores)} reads in {time.time() - started:.0f} s')

    free, lesions = units_and_lesions(official, scores, NET_OF)
    table = comparisons(free, lesions, args.workers)
    table.to_csv(args.out / 'comparisons.csv', index=False)
    print(table.to_string(float_format=lambda x: f'{x:.4f}'))
    print(f'wrote {args.out} in {time.time() - started:.0f} s')
