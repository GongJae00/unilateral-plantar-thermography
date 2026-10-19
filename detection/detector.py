"""The fused detector: the strongest footprint-matched evidence of a learned reference and, when the other foot can be
used, of the misregistration-tolerant left-right difference, thresholded at a fixed false-alarm rate per foot.

The two references fail at opposite scales. Left-right comparison loses small lesions to misregistration, whose errors
sit where the other foot's temperature changes fastest; a reference predicted from the surrounding skin loses wide
lesions to absorption. Each residual is read with its own footprint (detection.footprint), and the fused map keeps the
larger at each lattice point of the alarm region.
  two-foot mode (records/pooled_contrast_spec.json): the two-foot U-Net's learned z (largest over hole radii) and the
      contrast evidence of the left-right difference at tolerance t, reported at the best tolerance in each resample;
  one-foot mode (records/onefoot_union_spec.json): the one-foot U-Net's learned z and the forward-model evidence of its
      template-map residual, so that nothing reads the other foot.
Thresholds come from the peaks of the fused map on hotspot-free feet; the MDA and its subject bootstrap are those of
detection.mda (seed 20261004). The U-Net values under insertion are the stored zone maxima of real insertion
(detection.insert) and, for the forward-model evidence, the real-insertion z of every hole (mechanism.forward_filter
real, with --seed for another insertion set's positions); a target-only hotspot adds A h to the left-right difference
exactly.

    python -m detection.detector two_foot --insertions $S5/insertions_CG_seed2.csv --out $S5/detector_two_foot_seed2.csv
    python -m detection.detector two_foot --insertions $S5/insertions_DM.csv --threshold-group DM --out $S5/detector_two_foot_DM_dmthr.csv
    python -m detection.detector two_foot --insertions $S5/insertions_bilateral_CG.csv --insertion-mode bilateral --out $S5/detector_two_foot_bilateral.csv
    python -m detection.detector one_foot --real $S5/forward_filter_c_real --insertions $S5/insertions_CG.csv --out $S5/detector_one_foot_CG.csv
    python -m detection.detector one_foot --real $S5/forward_filter_c_real_seed20261005 --insertions $S5/insertions_CG_seed2.csv --out $S5/detector_one_foot_seed2.csv
    python -m detection.detector alarm_rates --out $S5/detector_alarm_rates.csv
    python -m detection.detector example    # one foot's maps for the detector figure
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from data.inaoe import coarse_export, load
from detection import mda
from detection.alarms import EROSION_PX, TOLERANCES_CM, alarm_region, local_maxima, neighbours
from detection.footprint import FOOTPRINTS, contrast_difference, contrast_templates, evidence, forward_templates, unit_shape
from detection.insert import HS, MODES, hotspot_profiles, site_centre
from detection.zmap import centre_table, fit_null, raw_z, z_scale, zscore
from reference.crossfit import EXPERIMENTS

RUNS = EXPERIMENTS / 's5'
PRIMARY = mda.S5['false_alarm']['primary_level']
POSITIONS_SEED = 20261004
SIZES = [1.0, 2.0, 3.0]


def lattice_points(null):
    foot = null['foot']
    return {i: np.unique(np.stack([null['row'][foot == i], null['col'][foot == i]], 1), axis=0) for i in np.unique(foot)}


def learned_top(null, pairs, scale, reference):
    """The reference's learned z at every lattice point, largest over hole radii, indexed by (foot, row, col)."""
    at = centre_table(pairs, scale, null)
    fit = fit_null(null['target'], null, at, null['group'][null['foot']] == 'CG')
    z = zscore(fit, (reference, 'learned'), null['target'], null, at)
    return pd.DataFrame(dict(foot=null['foot'], row=null['row'], col=null['col'], z=z)).groupby(['foot', 'row', 'col']).z.max()


def at_candidates(top, i, candidates):
    return top.loc[i].reindex(pd.MultiIndex.from_arrays([candidates[:, 0], candidates[:, 1]])).to_numpy()


def contrast_foot(i, pairs, scale, points, profiles):
    """One foot's candidates (lattice points inside the alarm region), contrast templates and hotspot-free
    left-right difference correlated with them, per tolerance."""
    mask, ref_mask, (row_cm, col_cm) = pairs['mask'][i], pairs['ref_mask'][i], scale[i]
    region = alarm_region(mask, ref_mask, EROSION_PX)
    candidates = points[region[points[:, 0], points[:, 1]]]
    bank = contrast_templates(candidates, region, mask, row_cm, col_cm, profiles)
    null = {t: [b.T @ contrast_difference(pairs['temp'][i], pairs['ref_temp'][i], ref_mask, region, t, row_cm, col_cm) for b in bank]
            for t in TOLERANCES_CM}
    return dict(mask=mask, region=region, scale=(row_cm, col_cm), candidates=candidates, bank=bank, null=null)


def peaks(stat, f):
    return stat[local_maxima(stat, neighbours(f['candidates'][:, 0], f['candidates'][:, 1], *f['scale']))]


def scored(heights, insertions, controls, pairs, levels, by, n_boot, seed):
    """MDA tables of every detector in `heights` whose statistic `insertions` holds, full sample and bootstrap."""
    control_feet = {i: pairs['subject'][i] for i in controls}
    inserted_feet = {i: pairs['subject'][i] for i in np.unique(insertions.foot)}
    same = set(inserted_feet) <= set(control_feet)
    rng = np.random.default_rng(seed)
    control_subjects, inserted_subjects = np.unique(list(control_feet.values())), np.unique(list(inserted_feet.values()))
    draws = [(rng.choice(control_subjects, len(control_subjects)), None if same else rng.choice(inserted_subjects, len(inserted_subjects)))
             for _ in range(n_boot)]
    options = dict(suffix='', site_weights=None, conformal=None)
    tables = []
    for level in levels:
        ones = {i: 1 for i in controls}
        full = mda.mda_table(heights, insertions, ones, ones if same else {i: 1 for i in inserted_feet}, level, by).assign(resample=-1)
        with Pool(20, initializer=mda.init_worker, initargs=(heights, insertions, control_feet, inserted_feet, level, by, options)) as pool:
            boot = pool.map(mda.one_resample, draws, chunksize=4)
        tables.append(pd.concat([full, *[b.assign(resample=n) for n, b in enumerate(boot)]]).assign(level=level))
    return pd.concat(tables)


def two_foot(insertions_path, out, threshold_group='CG', levels=(PRIMARY,), by=(), n_boot=500, seed=POSITIONS_SEED, rules_path=None, insertion_mode='target'):
    pairs, scale = load()
    null = dict(np.load(RUNS / 'null_maps.npz'))
    points = lattice_points(null)
    profiles = hotspot_profiles(SIZES, [3.0], ['gauss1.5', 'ring', 'elongated'])
    keep = [*(f'pixel_tol{t:g}_matched' for t in TOLERANCES_CM), 'd_learned', 'c_learned', 'd_adaptive', 'site_point_matched']
    all_heights = mda.null_peaks(pairs, scale, null, threshold_group)
    heights = {det: all_heights[det] for det in keep}
    top = learned_top(null, pairs, scale, 'd')

    # Each template's scale comes from hotspot-free control feet whichever feet set the thresholds.
    controls = np.where(pairs['group'] == 'CG')[0]
    feet = {i: contrast_foot(i, pairs, scale, points[i], profiles) for i in controls}
    sd = {t: [np.concatenate([f['null'][t][n] for f in feet.values()]).std() for n in range(len(FOOTPRINTS))] for t in TOLERANCES_CM}
    threshold_feet = np.where(pairs['group'] == threshold_group)[0]
    if threshold_group != 'CG':
        feet = {i: contrast_foot(i, pairs, scale, points[i], profiles) for i in threshold_feet}
    for t in TOLERANCES_CM:
        heights[f'pooled_contrast{t:g}'], heights[f'union{t:g}'] = {}, {}
        for i, f in feet.items():
            pooled = evidence(f['null'][t], sd[t])
            heights[f'pooled_contrast{t:g}'][i] = peaks(pooled, f)
            heights[f'union{t:g}'][i] = peaks(np.maximum(pooled, at_candidates(top, i, f['candidates'])), f)

    columns = ['foot', 'site', 'size', 'depth', 'amplitude', 'centre_row', 'centre_col', 'd_learned', 'c_learned', 'd_adaptive', 'site_point_max',
               *(f'pixel_tol{t:g}_max' for t in TOLERANCES_CM)]
    insertions = pd.read_csv(insertions_path, usecols=lambda c: c in columns)
    if rules_path:
        # An insertion file written before the rule statistics existed takes them from a rules-only run at the same
        # positions (detection.insert --references --device cpu --seed ...).
        rules = pd.read_csv(rules_path, usecols=lambda c: c in columns)
        keys = ['foot', 'site', 'size', 'depth', 'amplitude']
        insertions = insertions.merge(rules[keys + [c for c in rules.columns if c not in insertions.columns]], on=keys)
    insertions = insertions[insertions.depth == 3.0].reset_index(drop=True)
    on_target, on_reference = MODES[insertion_mode]
    pooled = {t: np.zeros(len(insertions)) for t in TOLERANCES_CM}
    for i, of_foot in insertions.groupby('foot').groups.items():
        f = feet[i] if i in feet else contrast_foot(i, pairs, scale, points[i], profiles)
        for (site, size), g in insertions.loc[of_foot].groupby(['site', 'size']).groups.items():
            rows = insertions.loc[g]
            centre = (int(rows.centre_row.iloc[0]), int(rows.centre_col.iloc[0]))
            h = unit_shape(centre, size if isinstance(size, str) else float(size), 3.0, HS['site_layers'][site], *f['scale'], f['mask'], profiles)
            zone = (h >= 0.5)[f['candidates'][:, 0], f['candidates'][:, 1]]
            gains = [b.T @ h[f['region']] for b in f['bank']]
            for t in TOLERANCES_CM:
                for k, amplitude in zip(g, rows.amplitude):
                    if on_reference:
                        # A hotspot on the contralateral foot passes through the tolerance's maximum filter, which is
                        # not linear, so the difference is recomputed; a target-only hotspot adds amplitude * gain.
                        ref_mask = pairs['ref_mask'][i]
                        difference = contrast_difference(pairs['temp'][i] + on_target * amplitude * h, pairs['ref_temp'][i] + amplitude * h * ref_mask,
                                                         ref_mask, f['region'], t, *f['scale'])
                        correlations = [b.T @ difference for b in f['bank']]
                    else:
                        correlations = [v + amplitude * gn for v, gn in zip(f['null'][t], gains)]
                    pooled[t][k] = evidence(correlations, sd[t])[zone].max(initial=-np.inf)
    for t in TOLERANCES_CM:
        insertions[f'pooled_contrast{t:g}'] = pooled[t]
        insertions[f'union{t:g}'] = np.maximum(pooled[t], insertions['d_learned'])
    scored(heights, insertions, threshold_feet, pairs, levels, by, n_boot, seed).to_csv(out, index=False)
    print('saved', out)


def per_unit_z(fit, cell, at, n):
    """degC per unit z at every centre of a z map that is linear in the residual (a unit residual gives 1 / sigma)."""
    mean = cell[0]
    zero = {mean: np.zeros(n), f'{mean}_mean': np.zeros((n, 1))}
    return z_scale(fit, cell, at) / raw_z(fit, cell, np.ones(n), zero, at)


def one_foot(real_dir, insertions_path, out, levels=(PRIMARY,), n_boot=500, seed=POSITIONS_SEED):
    """The one-foot mode on the real-insertion z of every hole in `real_dir` (adaptive map, one file per control foot,
    one array of amplitudes x holes per site and source, with the hotspot centres if they are not the primary ones),
    converted to the template map through the residual: z_template = z_adaptive * sigma_adaptive / sigma_template, exact
    because both maps are linear in the residual and a target-only hotspot leaves the adaptive SD unchanged."""
    pairs, scale = load()
    null = dict(np.load(RUNS / 'null_maps.npz'))
    points = lattice_points(null)
    profiles = hotspot_profiles(SIZES, [3.0])
    at = centre_table(pairs, scale, null)
    fit = fit_null(null['target'], null, at, null['group'][null['foot']] == 'CG')
    n = len(null['foot'])
    z_template = zscore(fit, ('c', 'template'), null['target'], null, at)
    sigma_template, sigma_adaptive = per_unit_z(fit, ('c', 'template'), at, n), per_unit_z(fit, ('c', 'adaptive'), at, n)
    top = learned_top(null, pairs, scale, 'c')
    controls = np.where(pairs['group'] == 'CG')[0]
    keep = ['c_learned', 'c_template', *(f'pixel_tol{t:g}_matched' for t in TOLERANCES_CM)]
    all_heights = mda.null_peaks(pairs, scale, null)
    heights = {det: all_heights[det] for det in keep}

    feet = {}
    for i in controls:
        k = np.where(null['foot'] == i)[0]
        cache = np.load(RUNS / 'forward_filter_c' / f'foot{i}.npz')
        centres, J, sigma = cache['centres'], cache['J'], sigma_template[k]
        mask, ref_mask, (row_cm, col_cm) = pairs['mask'][i], pairs['ref_mask'][i], scale[i]
        region = alarm_region(mask, ref_mask, EROSION_PX)
        unique, point_of = np.unique(centres, axis=0, return_inverse=True)
        inside = region[unique[:, 0], unique[:, 1]]
        candidates = unique[inside]
        banks = {absorption: forward_templates(candidates, centres, J, sigma, mask, row_cm, col_cm, profiles, absorption) for absorption in (True, False)}
        feet[i] = dict(k=k, mask=mask, region=region, scale=(row_cm, col_cm), candidates=candidates, point_of=point_of, inside=inside,
                       n_points=len(unique), banks=banks, sigma_adaptive=cache['sigma'], learned=at_candidates(top, i, candidates))
    sd = {absorption: [np.concatenate([f['banks'][absorption][m].T @ z_template[f['k']] for f in feet.values()]).std() for m in range(len(FOOTPRINTS))]
          for absorption in (True, False)}

    def statistics(f, z):
        pointwise = np.full(f['n_points'], -np.inf)
        np.maximum.at(pointwise, f['point_of'], z)
        forward, direct = (evidence([b.T @ z for b in f['banks'][a]], sd[a]) for a in (True, False))
        return dict(c_template_holes=pointwise[f['inside']], onefoot_forward=forward, onefoot_direct=direct)

    for i, f in feet.items():
        stat = statistics(f, z_template[f['k']])
        for det, values in [*stat.items(), ('onefoot_union', np.maximum(stat['onefoot_forward'], f['learned']))]:
            heights.setdefault(det, {})[i] = peaks(values, f)

    columns = ['foot', 'site', 'size', 'depth', 'amplitude', 'c_learned', 'c_template', *(f'pixel_tol{t:g}_max' for t in TOLERANCES_CM)]
    stored = pd.read_csv(insertions_path, usecols=lambda c: c in columns)
    stored = stored[(stored.depth == 3.0) & stored['size'].isin([1, 2, 3])]
    rows = []
    for i, f in feet.items():
        real = np.load(real_dir / f'foot{i}.npz')
        for s, site in enumerate(HS['sites']):
            centre = real[f'centre_{site}'] if f'centre_{site}' in real else site_centre(site, f['region'], *f['scale'], np.random.default_rng([POSITIONS_SEED, i, s]))
            for size in SIZES:
                h = unit_shape(tuple(centre), size, 3.0, HS['site_layers'][site], *f['scale'], f['mask'], profiles)
                zone = (h >= 0.5)[f['candidates'][:, 0], f['candidates'][:, 1]]
                z_real = real[f'{site}_{size:g}_3'] * f['sigma_adaptive'][None] / sigma_template[f['k']][None]
                for a, amplitude in enumerate([0.0, *mda.S5['hotspots']['amplitude_degC']]):
                    stat = statistics(f, z_template[f['k']] if amplitude == 0 else z_real[a - 1])
                    rows.append(dict(foot=i, site=site, size=int(size), depth=3.0, amplitude=amplitude, **{det: v[zone].max(initial=-np.inf) for det, v in stat.items()}))
    insertions = pd.DataFrame(rows).merge(stored, on=['foot', 'site', 'size', 'depth', 'amplitude'])
    insertions['onefoot_union'] = np.maximum(insertions.onefoot_forward, insertions.c_learned)
    # The spec's check: the pointwise template z of this run against the stored real insertion of the same hotspots.
    print('pointwise template z, largest |this run - stored|:', np.abs(insertions.c_template_holes - insertions.c_template).max(), flush=True)
    scored(heights, insertions, controls, pairs, levels, (), n_boot, seed).to_csv(out, index=False)
    print('saved', out)


def alarm_rates(out):
    """False peaks per hotspot-free foot of each group at the thresholds set on control feet (0.5 per control foot), for
    every two-foot detector: does a threshold set on healthy feet keep its false-alarm rate on diabetic feet? Diabetic
    feet are also counted per acquisition block (data.inaoe.coarse_export), since only the fine-export block matches
    the controls' export."""
    pairs, scale = load()
    null = dict(np.load(RUNS / 'null_maps.npz'))
    points = lattice_points(null)
    profiles = hotspot_profiles(SIZES, [3.0])
    top = learned_top(null, pairs, scale, 'd')
    groups = {g: np.where(pairs['group'] == g)[0] for g in ['CG', 'DM']}
    coarse = coarse_export(pairs)
    keep = [*(f'pixel_tol{t:g}_matched' for t in TOLERANCES_CM), 'd_learned', 'd_adaptive', 'c_learned', 'c_adaptive', 'site_point_matched']
    heights = {g: {d: h[d] for d in keep} for g, h in ((g, mda.null_peaks(pairs, scale, null, g)) for g in groups)}
    controls = {i: contrast_foot(i, pairs, scale, points[i], profiles) for i in groups['CG']}
    sd = {t: [np.concatenate([f['null'][t][n] for f in controls.values()]).std() for n in range(len(FOOTPRINTS))] for t in TOLERANCES_CM}
    for g, feet in groups.items():
        for i in feet:
            f = controls[i] if g == 'CG' else contrast_foot(i, pairs, scale, points[i], profiles)
            for t in TOLERANCES_CM:
                pooled = evidence(f['null'][t], sd[t])
                heights[g].setdefault(f'pooled_contrast{t:g}', {})[i] = peaks(pooled, f)
                heights[g].setdefault(f'union{t:g}', {})[i] = peaks(np.maximum(pooled, at_candidates(top, i, f['candidates'])), f)
    rows = []
    for det in heights['CG']:
        thr = mda.threshold(np.concatenate(list(heights['CG'][det].values())), len(groups['CG']), PRIMARY)
        alarms = {g: {i: (h >= thr).sum() for i, h in heights[g][det].items()} for g in groups}
        rows.append(dict(detector=det, threshold=thr, **{f'per_foot_{g}': np.mean(list(alarms[g].values())) for g in groups},
                         per_foot_DM_fine=np.mean([n for i, n in alarms['DM'].items() if not coarse[i]]),
                         per_foot_DM_coarse=np.mean([n for i, n in alarms['DM'].items() if coarse[i]])))
    pd.DataFrame(rows).to_csv(out, index=False)
    print('saved', out)


def example(foot_index=3, amplitude=2.0, tolerance=0.55, device='cpu'):
    """Every map of both modes for one control foot (the method figures' foot) with a 1 cm source at MTH1 and a 3 cm
    source at the heel inserted together at `amplitude`, both feet predicted again; for the detector figure. Thresholds
    are the full-sample ones at 0.5 false peaks per control foot from the stored detector runs."""
    import torch
    from reference.crossfit import SEEDS
    from reference.holes import holes
    from reference.unet import NETS, load_nets, unet_at
    pairs, scale = load()
    null = dict(np.load(RUNS / 'null_maps.npz'))
    i = np.where(pairs['group'] == 'CG')[0][foot_index]
    k = np.where(null['foot'] == i)[0]
    centres = np.stack([null['row'][k], null['col'][k]], 1)
    at_all = centre_table(pairs, scale, null)
    fit = fit_null(null['target'], null, at_all, null['group'][null['foot']] == 'CG')
    at = {key: v[k] for key, v in at_all.items()}
    n = len(null['foot'])
    profiles = hotspot_profiles(SIZES, [3.0])
    points = lattice_points(null)
    f = contrast_foot(i, pairs, scale, points[i], profiles)
    mask, ref_mask, (row_cm, col_cm) = f['mask'], pairs['ref_mask'][i], f['scale']
    sites = {'MTH1': 1.0, 'heel': 3.0}
    hotspot, spot_centres = np.zeros(mask.shape), {}
    for s, site in enumerate(HS['sites']):
        if site in sites:
            centre = site_centre(site, f['region'], row_cm, col_cm, np.random.default_rng([POSITIONS_SEED, i, s]))
            spot_centres[site] = centre
            hotspot += unit_shape(centre, sites[site], 3.0, HS['site_layers'][site], row_cm, col_cm, mask, profiles)
    warmed = (pairs['temp'][i] + amplitude * hotspot).astype(np.float32)
    hole_stack = holes(mask, centres, null['radius'][k], row_cm, col_cm)
    fold = null['fold'][i]
    z = {}
    with torch.no_grad():
        for reference in ['c', 'd']:
            nets = load_nets(EXPERIMENTS / 'stage1/nets_student_t', fold, SEEDS, 'student_t', device, [reference])[reference]
            per_net = [unet_at(net, warmed, mask, pairs['ref_temp'][i], ref_mask, hole_stack, centres, NETS[reference]['both_feet'], device) for net in nets]
            pred = {f'{reference}_{q}': np.stack([p[m] for p in per_net], 1) for m, q in enumerate(['mean', 'var', 'df'])}
            target = warmed[centres[:, 0], centres[:, 1]].astype(np.float64)
            z[reference, 'learned'] = zscore(fit, (reference, 'learned'), target, pred, at)
            z[reference, 'template'] = zscore(fit, (reference, 'template'), target, pred, at)
    unique, point_of = np.unique(centres, axis=0, return_inverse=True)
    inside = f['region'][unique[:, 0], unique[:, 1]]

    def over_radii(values):
        out = np.full(len(unique), -np.inf)
        np.maximum.at(out, point_of, values)
        return out[inside]

    # The one-foot forward evidence, standardised as in one_foot(): template SDs over the control feet's hotspot-free maps.
    z_template_null = zscore(fit, ('c', 'template'), null['target'], null, at_all)
    sigma_template = per_unit_z(fit, ('c', 'template'), at_all, n)
    controls = np.where(pairs['group'] == 'CG')[0]
    forward_null, contrast_null = [], []
    for j in controls:
        kj = np.where(null['foot'] == j)[0]
        cache = np.load(RUNS / 'forward_filter_c' / f'foot{j}.npz')
        fj = contrast_foot(j, pairs, scale, points[j], profiles) if j != i else f
        bank = forward_templates(fj['candidates'], cache['centres'], cache['J'], sigma_template[kj], fj['mask'], *fj['scale'], profiles)
        forward_null.append([b.T @ z_template_null[kj] for b in bank])
        contrast_null.append(fj['null'][tolerance])
        if j == i:
            own_bank = bank
    sd_forward = [np.concatenate([c[m] for c in forward_null]).std() for m in range(len(FOOTPRINTS))]
    sd_contrast = [np.concatenate([c[m] for c in contrast_null]).std() for m in range(len(FOOTPRINTS))]
    difference = contrast_difference(warmed, pairs['ref_temp'][i], ref_mask, f['region'], tolerance, row_cm, col_cm)
    contrast = evidence([b.T @ difference for b in f['bank']], sd_contrast)
    forward = evidence([b.T @ z['c', 'template'] for b in own_bank], sd_forward)
    image = np.full(mask.shape, np.nan)
    image[f['region']] = difference
    # The 3 cm template of each bank at the candidate nearest the heel hotspot: local contrast over the region's pixels,
    # forward model over the holes.
    nearest = np.argmin(np.hypot(*(f['candidates'] - np.array(spot_centres['heel'])).T))
    contrast_template = np.full(mask.shape, np.nan)
    contrast_template[f['region']] = f['bank'][1][:, nearest]

    def threshold_of(name, det):
        table = pd.read_csv(RUNS / name)
        return table[(table['resample'] == -1) & (table.level == PRIMARY) & (table.detector == det)].threshold.iloc[0]

    out = RUNS / f'detector_example_foot{foot_index}.npz'
    np.savez(out, temp=warmed, mask=mask, region=f['region'], hotspot=hotspot, scale=np.array([row_cm, col_cm]), candidates=f['candidates'],
             spot_sites=np.array(list(spot_centres)), spot_centres=np.array(list(spot_centres.values())),
             difference=image, contrast=contrast, d_learned=over_radii(z['d', 'learned']),
             c_learned=over_radii(z['c', 'learned']), c_template=over_radii(z['c', 'template']), onefoot_forward=forward,
             contrast_template=contrast_template, forward_template=own_bank[1][:, nearest], hole_centres=centres, hole_radius=null['radius'][k],
             threshold_two_foot=threshold_of('detector_two_foot_CG.csv', f'union{tolerance:g}'),
             threshold_one_foot=threshold_of('detector_one_foot_CG.csv', 'onefoot_union'), amplitude=amplitude, tolerance=tolerance)
    print('saved', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['two_foot', 'one_foot', 'alarm_rates', 'example'])
    parser.add_argument('--insertions', default=None)
    parser.add_argument('--real', default=None, help='one-foot mode: directory of real-insertion z of every hole')
    parser.add_argument('--rules', default=None, help='two-foot mode: rules-only insertions at the same positions, merged in')
    parser.add_argument('--insertion-mode', default='target', choices=list(MODES), help='two-foot mode: which feet the insertion file warmed')
    parser.add_argument('--out', default=None)
    parser.add_argument('--threshold-group', default='CG', choices=['CG', 'DM'])
    parser.add_argument('--levels', type=float, nargs='*', default=[PRIMARY])
    parser.add_argument('--by', nargs='*', default=[])
    parser.add_argument('--n-boot', type=int, default=500)
    parser.add_argument('--device', default='cpu', help='example mode: where the U-Nets predict the warmed foot')
    args = parser.parse_args()
    if args.mode == 'example':
        example(device=args.device)
    elif args.mode == 'alarm_rates':
        alarm_rates(args.out)
    elif args.mode == 'two_foot':
        two_foot(args.insertions, args.out, args.threshold_group, args.levels, tuple(args.by), args.n_boot, rules_path=args.rules, insertion_mode=args.insertion_mode)
    else:
        one_foot(Path(args.real), args.insertions, args.out, args.levels, args.n_boot)
