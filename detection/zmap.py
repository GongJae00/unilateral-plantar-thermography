"""z-maps: each reference's residual at every lattice centre and hole radius, standardised by a variance map.

A detector cell is a mean reference (a, b1, b2, c, d; the variants l and r) and a variance map:
  global    residual SD per radius, from out-of-fold feet;
  template  residual SD per lattice location and radius, from out-of-fold feet,
            falling back to global where a location has under two feet;
  adaptive  sqrt(template^2 + (JITTER_CM * |grad contralateral| per cm)^2);
  learned   (U-Nets only) the predictive distribution's probability integral transform
            (mixture over seeds) as a normal quantile.
The radius-matched reference dr takes d's prediction at the smallest hole and the leak-robust r's at the larger holes
(records/radius_matched_spec.json). The single-seed references cs1-cs3 and ds1-ds3 are one seed of c or d alone
(records/seed_spec.json).
Every z is then divided by the SD of that radius's z on out-of-fold control feet (records/s5_spec.json).
"""

import numpy as np
import pandas as pd

from detection.alarms import EROSION_PX, alarm_region
from reference.crossfit import SEEDS
from reference.unet import predictive_z

SINGLE_SEEDS = {f'{m}s{k + 1}': (m, k) for m in ['c', 'd'] for k in range(len(SEEDS))}
MEANS = ['a', 'b1', 'b2', 'c', 'd', 'l', 'r', 'dr', *SINGLE_SEEDS]
PREDICTIVE = ['c', 'd', 'l', 'r', 'dr', *SINGLE_SEEDS]  # a predictive distribution per seed: <m>_mean, <m>_var, <m>_df
CELLS = [(m, v) for m in MEANS for v in ['global', 'template', 'adaptive', 'learned'] if v != 'learned' or m in PREDICTIVE]
JITTER_CM = 0.1
SMALL_HOLE_CM = 1.5   # dr uses d up to this hole radius and r above it


def with_radius_matched(pred, radius):
    """The prediction table with dr added, when both d and r are in it."""
    if 'd_mean' not in pred or 'r_mean' not in pred:
        return pred
    small = (radius <= SMALL_HOLE_CM)[:, None]
    return {**pred, **{f'dr_{q}': np.where(small, pred[f'd_{q}'], pred[f'r_{q}']) for q in ['mean', 'var', 'df']}}


def with_single_seeds(pred):
    """The prediction table with each seed of c and d as a reference of its own."""
    return {**pred, **{f'{name}_{q}': pred[f'{m}_{q}'][:, [k]] for name, (m, k) in SINGLE_SEEDS.items()
                       for q in ['mean', 'var', 'df'] if f'{m}_{q}' in pred}}


def residual(target, pred, mean):
    return target - (pred[f'{mean}_mean'].mean(1) if mean in PREDICTIVE else pred[mean])


def learned_z(target, pred, mean):
    return predictive_z(target, pred[f'{mean}_mean'], pred[f'{mean}_var'], pred[f'{mean}_df'])


def contralateral_gradient(pairs, row_cm, col_cm, foot, row, col):
    """|grad| of the registered contralateral temperature in degC per cm at each centre."""
    grad = np.zeros(len(foot))
    for i in np.unique(foot):
        gr, gc = np.gradient(np.where(pairs['ref_mask'][i], pairs['ref_temp'][i], np.nan))
        k = foot == i
        grad[k] = np.hypot(gr[row[k], col[k]] / row_cm[i], gc[row[k], col[k]] / col_cm[i])
    return np.nan_to_num(grad)


def centre_table(pairs, scale, null):
    """Fold, position, radius, contralateral gradient and alarm-region membership of every stored centre: the `at`
    table of raw_z."""
    foot = null['foot']
    inside = np.zeros(len(foot), bool)
    for i in np.unique(foot):
        k = foot == i
        inside[k] = alarm_region(pairs['mask'][i], pairs['ref_mask'][i], EROSION_PX)[null['row'][k], null['col'][k]]
    return dict(fold=null['fold'][foot], row=null['row'], col=null['col'], radius=null['radius'],
                grad=contralateral_gradient(pairs, scale[:, 0], scale[:, 1], foot, null['row'], null['col']), inside=inside)


def cells_in(pred):
    """The cells whose mean reference is present in a prediction table."""
    return [c for c in CELLS if c[0] in pred or f'{c[0]}_mean' in pred]


def radius_index(fit, radius):
    """Position of each radius among the fitted radii; -1 where a radius was not fitted."""
    k = np.minimum(np.searchsorted(fit['radii'], radius), len(fit['radii']) - 1)
    return np.where(fit['radii'][k] == radius, k, -1)


def looked_up(table, *index):
    """table[index] with nan where the radius (last index) was not fitted."""
    return np.where(index[-1] >= 0, table[index], np.nan)


def raw_z(fit, cell, target, pred, at):
    """z before the per-radius scaling. `at` holds fold, row, col, radius and grad of each centre."""
    mean, variance = cell
    if variance == 'learned':
        return learned_z(target, pred, mean)
    r = radius_index(fit, at['radius'])
    glob = looked_up(fit[mean]['global'], at['fold'], r)
    sd = glob
    if variance != 'global':
        local = looked_up(fit[mean]['template'], at['fold'], at['row'], at['col'], r)
        sd = np.where(np.isnan(local), glob, local)
    if variance == 'adaptive':
        sd = np.sqrt(sd ** 2 + (JITTER_CM * at['grad']) ** 2)
    return residual(target, pred, mean) / sd


def fit_null(target, pred, at, is_control):
    """Out-of-fold SD tables per mean reference and per-radius z scales per cell, from hotspot-free centres.
    The tables are dense arrays over (fold, radius) and (fold, row, col, radius), nan where a cell has no estimate.
    The tables use every out-of-fold foot and the z scales out-of-fold control feet."""
    radii = np.unique(at['radius'])
    folds = np.unique(at['fold'])
    fit = {'radii': radii}
    r = radius_index(fit, at['radius'])
    shape = (folds.max() + 1, at['row'].max() + 1, at['col'].max() + 1, len(radii))
    for mean in sorted({m for m, _ in cells_in(pred)}):
        e = residual(target, pred, mean)
        frame = pd.DataFrame(dict(fold=at['fold'], row=at['row'], col=at['col'], radius=r, e=e))
        glob, tmpl = np.full((shape[0], shape[3]), np.nan, e.dtype), np.full(shape, np.nan, e.dtype)   # keep the residuals' precision
        for fo in folds:
            train = frame[frame.fold != fo]
            g = train.groupby('radius').e.std()
            glob[fo, g.index.to_numpy()] = g.to_numpy()
            t = train.groupby(['row', 'col', 'radius']).e.std()
            tmpl[fo, t.index.get_level_values(0), t.index.get_level_values(1), t.index.get_level_values(2)] = t.to_numpy()
        fit[mean] = {'global': glob, 'template': tmpl}
    for cell in cells_in(pred):
        z = raw_z(fit, cell, target, pred, at)
        scale = np.full((shape[0], len(radii)), np.nan, z.dtype)
        for fo in folds:
            for k in range(len(radii)):
                scale[fo, k] = z[(at['fold'] != fo) & (r == k) & is_control].std()
        fit[cell] = scale
    return fit


def z_scale(fit, cell, at):
    """Per-radius SD of the cell's raw z on out-of-fold control feet, at each centre of `at`."""
    return looked_up(fit[cell], at['fold'], radius_index(fit, at['radius']))


def zscore(fit, cell, target, pred, at):
    return raw_z(fit, cell, target, pred, at) / z_scale(fit, cell, at)
