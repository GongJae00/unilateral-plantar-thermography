"""A joint test that recovers part of what predict-then-subtract absorbs.

A hotspot inside a hole is partly absorbed into the centre prediction, but the absorbed signal reappears, with opposite
sign, in the residuals of the neighbouring holes whose context covers it. Through the influence map J_j of hole j
(mechanism.influence), a hotspot s changes the standardised residual of hole j by
    dz_j = (s(p_j) - J_j . s) / sigma_j,
p_j the hole centre and sigma_j the residual scale of the adaptive map. The forward-model filter at a candidate centre q
is T(q) = sum_j dz_q(j) z_j / ||dz_q|| over every hole of the foot, for a bank of two template shapes (1 and 3 cm
sources at 3 mm), each standardised by its SD on hotspot-free control feet; the statistic is the larger of the two.
There is no prewhitening: correlation between holes costs power, not validity, because the thresholds are set on
hotspot-free feet.

Hotspots enter through the reference's linear response, which the influence maps reproduce (results/mechanism.json,
influence): z_j rises by A dz_true(j). The pointwise detector of the paper (the largest z over hole radii) is scored
under the same approximation, so the two statistics differ only in how they read the z map. Inserted shapes the
templates were not built for (2 cm, 10 mm deep, and the test shapes of records/shape_spec.json) show whether the gain
needs the template to match the lesion. With real insertion (records/forward_filter_real_spec.json) the warmed foot is
predicted again, hole by hole, so both statistics read the z map the reference actually produces.

The control of records/filter_template_control_spec.json changes only the template: 'positive' sets its negative
entries, the absorbed signal reappearing in neighbouring holes, to zero; 'direct' drops the absorption term and keeps
s(p_j) / sigma_j.

    python -m mechanism.forward_filter cache --reference d    # influence maps of every hole, GPU
    python -m mechanism.forward_filter evaluate --reference d
    python -m mechanism.forward_filter real --reference d     # z of every hole with each hotspot inserted, GPU
    python -m mechanism.forward_filter real --reference c --seed 20261005   # new positions a, read by detection.detector one_foot
    python -m mechanism.forward_filter evaluate --reference d --insertion real
    python -m mechanism.forward_filter evaluate --reference d --insertion real --template positive
"""

import argparse

import numpy as np
import pandas as pd

from data.inaoe import load
from detection.alarms import EROSION_PX, S5, alarm_region, local_maxima, neighbours, threshold
from detection.footprint import FOOTPRINTS, layer_of, unit_shape
from detection.insert import HS, hotspot_profiles, site_centre
from detection.mda import SENSITIVITY, minimum_detectable_amplitude
from detection.zmap import centre_table, fit_null, raw_z, z_scale, zscore
from mechanism.influence import influence
from reference.crossfit import EXPERIMENTS, SEEDS
from reference.holes import holes
from reference.unet import NETS, load_nets, unet_at

RUNS = EXPERIMENTS / 's5'
# (source, depth): the strata the templates were built for, then strata they were not.
INSERTED = [(1.0, 3.0), (3.0, 3.0), (2.0, 3.0), (1.0, 10.0), (3.0, 10.0), ('gauss1.5', 3.0), ('ring', 3.0), ('elongated', 3.0)]
# The strata evaluated with real insertion.
REAL_INSERTED = [(1.0, 3.0), (2.0, 3.0), (3.0, 3.0)]
TEMPLATE_VARIANTS = ['forward', 'positive', 'direct']
AMPLITUDES = np.array(S5['hotspots']['amplitude_degC'])
PRIMARY = S5['false_alarm']['primary_level']
SEED = 20261004
N_BOOT = 500


def cache_dir(reference):
    return RUNS / f'forward_filter_{reference}'


def real_dir(reference, seed=SEED):
    return RUNS / (f'forward_filter_{reference}_real' if seed == SEED else f'forward_filter_{reference}_real_seed{seed}')


def cache(reference, device):
    """Per control foot: hole centres, the adaptive map's z and residual scale, and the influence map of every hole."""
    pairs, scale = load()
    null = dict(np.load(RUNS / 'null_maps.npz'))
    at = centre_table(pairs, scale, null)
    fit = fit_null(null['target'], null, at, null['group'][null['foot']] == 'CG')
    cell = (reference, 'adaptive')
    z = zscore(fit, cell, null['target'], null, at)
    # The adaptive z is linear in the residual: z = raw_z(residual) / z_scale, so a unit residual gives 1 / sigma.
    zero = {reference: np.zeros(len(z)), f'{reference}_mean': np.zeros((len(z), 1))}
    sigma = z_scale(fit, cell, at) / raw_z(fit, cell, np.ones(len(z)), zero, at)
    cache_dir(reference).mkdir(exist_ok=True)
    controls = np.where(pairs['group'] == 'CG')[0]
    for fo in np.unique(null['fold'][controls]):
        nets = load_nets(EXPERIMENTS / 'stage1/nets_student_t', fo, SEEDS, 'student_t', device, [reference])[reference]
        for i in controls[null['fold'][controls] == fo]:
            k = np.where(null['foot'] == i)[0]
            centres = np.stack([null['row'][k], null['col'][k]], 1)
            hole_stack = holes(pairs['mask'][i], centres, null['radius'][k], *scale[i])
            J = influence(nets, pairs['temp'][i], pairs['mask'][i], pairs['ref_temp'][i], pairs['ref_mask'][i], hole_stack, centres,
                          NETS[reference]['both_feet'], device)
            np.savez(cache_dir(reference) / f'foot{i}.npz', centres=centres, z=z[k], sigma=sigma[k], J=J.reshape(len(k), -1))
        print('fold', fo, 'cached', flush=True)


def real_insertion(reference, device, seed=SEED, limit=None):
    """Per control foot: the adaptive map's z of every hole after each hotspot of REAL_INSERTED is added to the target
    foot at every amplitude and the foot is predicted again, at the hotspot positions drawn with `seed` (the paper's,
    or another insertion set's), stored with the z maps (GPU)."""
    pairs, scale = load()
    null = dict(np.load(RUNS / 'null_maps.npz'))
    at_all = centre_table(pairs, scale, null)
    fit = fit_null(null['target'], null, at_all, null['group'][null['foot']] == 'CG')
    cell = (reference, 'adaptive')
    profiles = hotspot_profiles(sorted({source for source, _ in REAL_INSERTED}), sorted({depth for _, depth in REAL_INSERTED}))
    real_dir(reference, seed).mkdir(exist_ok=True)
    controls = np.where(pairs['group'] == 'CG')[0][:limit]
    for fo in np.unique(null['fold'][controls]):
        nets = load_nets(EXPERIMENTS / 'stage1/nets_student_t', fo, SEEDS, 'student_t', device, [reference])[reference]
        for i in controls[null['fold'][controls] == fo]:
            k = np.where(null['foot'] == i)[0]
            centres = np.stack([null['row'][k], null['col'][k]], 1)
            hole_stack = holes(pairs['mask'][i], centres, null['radius'][k], *scale[i])
            at = {key: v[k] for key, v in at_all.items()}
            mask, ref_mask, (row_cm, col_cm) = pairs['mask'][i], pairs['ref_mask'][i], scale[i]
            region = alarm_region(mask, ref_mask, EROSION_PX)
            z_real, centre_of = {}, {}
            for s, site in enumerate(HS['sites']):
                centre = site_centre(site, region, row_cm, col_cm, np.random.default_rng([seed, i, s]))
                centre_of[f'centre_{site}'] = np.array(centre)
                for source, depth in REAL_INSERTED:
                    h = unit_shape(centre, source, depth, HS['site_layers'][site], row_cm, col_cm, mask, profiles)
                    by_amplitude = []
                    for amplitude in AMPLITUDES:
                        warmed = (pairs['temp'][i] + amplitude * h).astype(np.float32)
                        per_net = [unet_at(net, warmed, mask, pairs['ref_temp'][i], ref_mask, hole_stack, centres, NETS[reference]['both_feet'], device)
                                   for net in nets]
                        pred = {f'{reference}_{q}': np.stack([p[n] for p in per_net], 1) for n, q in enumerate(['mean', 'var', 'df'])}
                        by_amplitude.append(zscore(fit, cell, null['target'][k] + amplitude * h[centres[:, 0], centres[:, 1]], pred, at))
                    z_real[f'{site}_{source:g}_{depth:g}'] = np.array(by_amplitude)
            np.savez(real_dir(reference, seed) / f'foot{i}.npz', **z_real, **centre_of)
            print('foot', i, 'inserted', flush=True)


def foot_quantities(i, pairs, scale, profiles, reference, insertion='linear', template='forward'):
    """For one control foot: the hotspot-free pointwise and filter statistics at the candidate points, and for every
    inserted hotspot its detection zone and the per-unit-amplitude gain of the z map and of each filter; with real
    insertion, the z map of every amplitude instead (REAL_INSERTED strata only). `template` chooses the filter's
    template bank; the hotspot's own response is always the forward model."""
    f = np.load(cache_dir(reference) / f'foot{i}.npz')
    real = np.load(real_dir(reference) / f'foot{i}.npz') if insertion == 'real' else None
    centres, z, sigma, J = f['centres'], f['z'], f['sigma'], f['J']
    mask, ref_mask, (row_cm, col_cm) = pairs['mask'][i], pairs['ref_mask'][i], scale[i]
    region = alarm_region(mask, ref_mask, EROSION_PX)
    points, point_of = np.unique(centres, axis=0, return_inverse=True)
    inside = region[points[:, 0], points[:, 1]]
    candidates = points[inside]
    flat = centres[:, 0] * mask.shape[1] + centres[:, 1]

    def response(shapes):
        """dz_j of every hole for unit hotspots given as columns (H*W, m)."""
        return (shapes[flat] - J @ shapes) / sigma[:, None]

    def template_columns(shapes):
        if template == 'direct':
            return shapes[flat] / sigma[:, None]
        dz = response(shapes)
        return np.maximum(dz, 0) if template == 'positive' else dz

    templates = [template_columns(np.stack([unit_shape(tuple(q), source, depth, layer_of(q, mask.shape), row_cm, col_cm, mask, profiles).ravel()
                                            for q in candidates], 1)) for source, depth in FOOTPRINTS]
    norms = [np.linalg.norm(t, axis=0) for t in templates]

    def pointwise(z_map):
        """Largest z over hole radii at every candidate point."""
        out = np.full(len(points), -np.inf)
        np.maximum.at(out, point_of, z_map)
        return out[inside]

    inserted = {}
    for s, site in enumerate(HS['sites']):
        centre = site_centre(site, region, row_cm, col_cm, np.random.default_rng([SEED, i, s]))
        for source, depth in (REAL_INSERTED if real is not None else INSERTED):
            shape = unit_shape(centre, source, depth, HS['site_layers'][site], row_cm, col_cm, mask, profiles)
            zone = (shape >= 0.5)[candidates[:, 0], candidates[:, 1]]
            if real is not None:
                inserted[site, source, depth] = dict(zone=zone, z_real=real[f'{site}_{source:g}_{depth:g}'])
                continue
            true = response(shape.ravel()[:, None])[:, 0]
            inserted[site, source, depth] = dict(zone=zone, z_gain=true, filter_gain=[(t.T @ true) / n for t, n in zip(templates, norms)])
    return dict(candidates=candidates, scale=(row_cm, col_cm), z=z, pointwise=pointwise, inserted=inserted, templates=templates, norms=norms,
                null_filter=[(t.T @ z) / n for t, n in zip(templates, norms)])


def statistics(q, template_sd, key=None, amplitude=0.0):
    """Pointwise and filter statistics at the candidate points, hotspot-free (key None) or with the hotspot `key`."""
    if key is None or amplitude == 0:
        return dict(pointwise=q['pointwise'](q['z']), filter=np.max([v / sd for v, sd in zip(q['null_filter'], template_sd)], 0))
    gain = q['inserted'][key]
    if 'z_real' in gain:
        z = gain['z_real'][np.searchsorted(AMPLITUDES, amplitude)]
        return dict(pointwise=q['pointwise'](z),
                    filter=np.max([(t.T @ z) / n / sd for t, n, sd in zip(q['templates'], q['norms'], template_sd)], 0))
    return dict(pointwise=q['pointwise'](q['z'] + amplitude * gain['z_gain']),
                filter=np.max([(v + amplitude * g) / sd for v, g, sd in zip(q['null_filter'], gain['filter_gain'], template_sd)], 0))


def evaluate(reference, insertion='linear', template='forward'):
    pairs, scale = load()
    controls = np.where(pairs['group'] == 'CG')[0]
    profiles = hotspot_profiles([1.0, 2.0, 3.0], [3.0, 10.0], ['gauss1.5', 'ring', 'elongated'])
    feet = {i: foot_quantities(i, pairs, scale, profiles, reference, insertion, template) for i in controls}
    template_sd = [np.concatenate([q['null_filter'][n] for q in feet.values()]).std() for n in range(len(FOOTPRINTS))]
    detectors = ['pointwise', 'filter']
    # The clinical rate is the six-site rule's own false-alarm rate on the control feet.
    six_site_level = pd.read_csv(RUNS / 'mda_CG_fixed_rules.csv', index_col=0).control_rate['site_point_alarms']

    null_peaks = {det: {} for det in detectors}
    for i, q in feet.items():
        near = neighbours(q['candidates'][:, 0], q['candidates'][:, 1], *q['scale'])
        for det, stat in statistics(q, template_sd).items():
            null_peaks[det][i] = stat[local_maxima(stat, near)]

    rows, zone_max = [], {det: [] for det in detectors}
    for i, q in feet.items():
        for key, gain in q['inserted'].items():
            for amplitude in [0.0, *AMPLITUDES]:
                rows.append(dict(foot=i, site=key[0], source=str(key[1]), depth=key[2], amplitude=amplitude))
                for det, stat in statistics(q, template_sd, key, amplitude).items():
                    zone_max[det].append(stat[gain['zone']].max(initial=-np.inf))
    frame = pd.DataFrame(rows).assign(**{det: np.array(v) for det, v in zone_max.items()})

    subjects = pairs['subject'][controls]
    unique_subjects = np.unique(subjects)
    rng = np.random.default_rng(20261008)
    draws = [unique_subjects, *[rng.choice(unique_subjects, len(unique_subjects)) for _ in range(N_BOOT)]]
    table = []
    for level in [PRIMARY, six_site_level]:
        for b, draw in enumerate(draws):
            count = pd.Series(draw).value_counts()
            weight = {i: int(count.get(s, 0)) for i, s in zip(controls, subjects)}
            thresholds = {det: threshold(np.concatenate([np.repeat(h, weight[i]) for i, h in null_peaks[det].items()]), sum(weight.values()), level)
                          for det in detectors}
            w = frame.foot.map(weight).to_numpy()
            for (source, depth), g in frame.groupby(['source', 'depth']):
                gw = w[g.index]
                zero = (g.amplitude == 0).to_numpy()
                for det in detectors:
                    hit = (g[det] >= thresholds[det]).to_numpy()
                    guess = np.average(hit[zero], weights=gw[zero])
                    mda = minimum_detectable_amplitude(g.amplitude.to_numpy()[~zero], hit[~zero], guess, SENSITIVITY, gw[~zero])
                    table.append(dict(level=level, resample=b - 1, source=source, depth=depth, detector=det, threshold=thresholds[det], mda=mda))
    stem = f'forward_filter_{reference}' + ('_real' if insertion == 'real' else '') + ('' if template == 'forward' else f'_{template}')
    out = RUNS / f'{stem}_CG.csv'
    pd.DataFrame(table).to_csv(out, index=False)
    print('saved', out, 'template SD', np.round(template_sd, 4))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('step', choices=['cache', 'real', 'evaluate'])
    parser.add_argument('--reference', default='d', choices=['c', 'd'])
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--insertion', default='linear', choices=['linear', 'real'], help='how evaluate inserts hotspots')
    parser.add_argument('--template', default='forward', choices=TEMPLATE_VARIANTS, help="evaluate's template bank")
    parser.add_argument('--seed', type=int, default=SEED, help="real: the hotspot positions' seed")
    parser.add_argument('--limit', type=int, default=None, help='real: first n control feet only (smoke test)')
    args = parser.parse_args()
    if args.step == 'cache':
        cache(args.reference, args.device)
    elif args.step == 'real':
        real_insertion(args.reference, args.device, args.seed, args.limit)
    else:
        evaluate(args.reference, args.insertion, args.template)
