"""Endpoint: false-alarm thresholds on hotspot-free control feet and the minimum detectable amplitude.

Thresholds come from the peaks of every detector on the hotspot-free control maps (detection.null_maps):
the lattice cells of the factorial table, the matched filter, the pixel, registration-tolerant and six-site rules, and
the single-foot rules, with matched thresholds. The fixed rules use 2.2 degC.
A hotspot is detected when its zone statistic (detection.insert) reaches the threshold. Per detector and
source size x depth, the detection curve is fitted on log amplitude with the zero-amplitude rate as
its floor, and read at 90% sensitivity. Subjects are resampled with thresholds and fits redone. With --held-out-splits
the bootstrap is replaced by random halvings of the control subjects (records/held_out_threshold_spec.json).
"""

import argparse
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

from data.inaoe import load
from detection.alarms import (EROSION_PX, RULE_DEGC, S5, SITE_SPOTS_CM, TOLERANCE_CM, TOLERANCES_CM, alarm_region, conformal_threshold,
                              fit_prewhitened, local_maxima, neighbours, pixel_peak_mask, quadrants, single_foot_statistics, site_spots,
                              threshold, tolerant_difference)
from detection.zmap import cells_in, centre_table, fit_null, with_radius_matched, with_single_seeds, zscore
from reference.crossfit import EXPERIMENTS
from reference.holes import regions

LEVELS = S5['false_alarm']['curve_levels']
PRIMARY = S5['false_alarm']['primary_level']
SENSITIVITY = S5['endpoint']['target_sensitivity']
FIXED = {'pixel_fixed': 'pixel_max', 'pixel_tol_fixed': f'pixel_tol{TOLERANCE_CM:g}_max', 'quadrant_fixed': 'quadrant_mean',
         **{f'{name}_fixed': f'{name}_max' for name in SITE_SPOTS_CM}}
# Matched detectors without a variance map, and the insertion statistic each reads.
MATCHED_STATISTIC = {'pixel_matched': 'pixel_max', 'prewhitened': 'prewhitened', **{f'{name}_matched': f'{name}_max' for name in SITE_SPOTS_CM},
                     **{f'pixel_tol{t:g}_matched': f'pixel_tol{t:g}_max' for t in TOLERANCES_CM},
                     'site_range_matched': 'site_range', 'interpercentile_range_matched': 'interpercentile_range',
                     'full_range_matched': 'full_range'}
# Qin 2022 callus-hotspot frequencies (per mille) for the three sites it reports; the other sites get no weight.
QIN_2022 = {'MTH2': 296, 'MTH5': 225, 'hallux': 112}


def detection_curve(amplitude, detected, guess, weight=None):
    """Maximum-likelihood fit of P(detect) = guess + (ceiling - guess) * Phi(a + b log amplitude).
    `guess` is the chance detection rate at zero amplitude, measured on hotspot-free maps. Each insertion counts
    `weight` times; the binomial likelihood only needs the weighted hits and trials per amplitude."""
    weight = np.ones(len(amplitude)) if weight is None else weight
    levels, which = np.unique(amplitude, return_inverse=True)
    trials = np.bincount(which, weight)
    hits = np.bincount(which, weight * detected)
    misses = trials - hits
    x = np.log(levels)

    def nll(p):
        ceiling = guess + (1 - guess) / (1 + np.exp(-p[2]))
        prob = np.clip(guess + (ceiling - guess) * special.ndtr(p[0] + np.exp(p[1]) * x), 1e-9, 1 - 1e-9)
        return -(hits * np.log(prob) + misses * np.log(1 - prob)).sum()

    # The likelihood has a ridge along the ceiling on which a single simplex can stall, so the fit starts from three
    # ceilings and polishes the best. The simplex can probe slopes so steep that exp overflows; the clipped probability
    # then decides the likelihood.
    options = dict(maxiter=4000, xatol=1e-6, fatol=1e-8)
    with np.errstate(over='ignore', invalid='ignore'):
        best = min((optimize.minimize(nll, [0.0, 0.5, c0], method='Nelder-Mead', options=options) for c0 in (0.0, 3.0, 6.0)),
                   key=lambda r: r.fun)
        p = optimize.minimize(nll, best.x, method='Nelder-Mead', options=options).x
    return p[0], np.exp(p[1]), guess + (1 - guess) / (1 + np.exp(-p[2]))


def minimum_detectable_amplitude(amplitude, detected, guess, sensitivity=0.9, weight=None):
    """Amplitude at which the fitted curve reaches the target sensitivity; inf if its ceiling stays below it, 0 if the
    chance rate alone reaches it."""
    if guess >= sensitivity:
        return 0.0
    a, b, ceiling = detection_curve(amplitude, detected, guess, weight)
    if ceiling <= sensitivity:
        return np.inf
    return np.exp((stats.norm.ppf((sensitivity - guess) / (ceiling - guess)) - a) / b)


def null_peaks(pairs, scale, null, group='CG', erosion_px=EROSION_PX, two_sided=False, with_regions=False):
    """Peak heights per hotspot-free foot of one group for every matched detector: {detector: {foot: heights}}.
    The SD tables of the variance maps are fitted on all out-of-fold feet and the per-radius z scales on control feet.
    `erosion_px` sets where a peak may lie (the matched-filter maps themselves keep the primary region); `two_sided` takes peaks of |z| (of |difference| for the
    pixel rule). With `with_regions`, also returns each peak's foot region (reference.holes.regions)."""
    null = with_radius_matched(null, null['radius'])
    foot = null['foot']
    at = centre_table(pairs, scale, null)
    fit = fit_null(null['target'], null, at, null['group'][foot] == 'CG')
    controls = np.where(pairs['group'] == group)[0]
    region = {i: alarm_region(pairs['mask'][i], pairs['ref_mask'][i], erosion_px) for i in controls}
    foot_regions = {i: regions(pairs['mask'][i]) for i in controls}
    sided = np.abs if two_sided else (lambda v: v)
    # Each foot's lattice points in (row, col) order, which is also the order of the per-point maxima below; the
    # points inside the alarm region and their neighbour pairs are shared by every detector.
    points = {i: np.unique(np.stack([null['row'][foot == i], null['col'][foot == i]], 1), axis=0) for i in np.unique(foot)}
    inside = {i: region[i][points[i][:, 0], points[i][:, 1]] for i in controls}
    near = {i: neighbours(points[i][inside[i], 0], points[i][inside[i], 1], *scale[i]) for i in controls}
    label_at = {i: foot_regions[i][points[i][inside[i], 0], points[i][inside[i], 1]] for i in controls}

    tops = {}
    for cell in cells_in(null):
        z = pd.DataFrame(dict(foot=foot, row=null['row'], col=null['col'], z=sided(zscore(fit, cell, null['target'], null, at))))
        tops['_'.join(cell)] = z.groupby(['foot', 'row', 'col']).z.max()
    heights, labels = {}, {}
    for det, top in tops.items():
        feet_of = top.index.get_level_values('foot').to_numpy()
        values = top.to_numpy()
        heights[det], labels[det] = {}, {}
        for i in controls:
            z = values[np.searchsorted(feet_of, i, 'left'):np.searchsorted(feet_of, i, 'right')][inside[i]]
            peak = local_maxima(z, near[i])
            heights[det][i], labels[det][i] = z[peak], label_at[i][peak]
    heights['pixel_matched'], labels['pixel_matched'] = {}, {}
    for i in controls:
        image = sided(pairs['temp'][i] - pairs['ref_temp'][i])
        peak = pixel_peak_mask(image, region[i], *scale[i])
        heights['pixel_matched'][i], labels['pixel_matched'][i] = image[peak], foot_regions[i][peak]
    # The registration-tolerant rule (one-sided by construction) and the single-foot rules, one alarm per foot.
    for t in TOLERANCES_CM:
        name = f'pixel_tol{t:g}_matched'
        heights[name], labels[name] = {}, {}
        for i in controls:
            image = tolerant_difference(pairs['temp'][i], pairs['ref_temp'][i], pairs['ref_mask'][i], t, *scale[i])
            peak = pixel_peak_mask(image, region[i], *scale[i])
            heights[name][i], labels[name][i] = image[peak], foot_regions[i][peak]
    for name in ['site_range', 'interpercentile_range', 'full_range']:
        heights[f'{name}_matched'], labels[f'{name}_matched'] = {}, {}
    for i in controls:
        values = single_foot_statistics(pairs['temp'][i], region[i], *scale[i])
        for name, value in values.items():
            heights[f'{name}_matched'][i], labels[f'{name}_matched'][i] = np.array([value]), np.array([-1])
    # The six-site rule: every measured site is a peak.
    for name, spot_cm in SITE_SPOTS_CM.items():
        heights[f'{name}_matched'], labels[f'{name}_matched'] = {}, {}
        for i in controls:
            image = sided(pairs['temp'][i] - pairs['ref_temp'][i])
            spots = site_spots(region[i], *scale[i], spot_cm).values()
            heights[f'{name}_matched'][i] = np.array([image[spot].mean() for _, spot in spots])
            labels[f'{name}_matched'][i] = np.array([foot_regions[i][centre] for centre, _ in spots])

    _, sd, maps = fit_prewhitened(pairs, scale, null['fold'], points, EROSION_PX)
    heights['prewhitened'], labels['prewhitened'] = {}, {}
    for i in controls:
        z = sided(maps[i] / sd[null['fold'][i]][:, None]).max(0)[inside[i]]
        peak = local_maxima(z, near[i])
        heights['prewhitened'][i], labels['prewhitened'][i] = z[peak], label_at[i][peak]
    return (heights, labels) if with_regions else heights


def null_report(heights, pairs, controls, erosion_px=EROSION_PX, two_sided=False):
    """Spread of false peaks across control subjects at each level, and the fixed rules' own false alarms, with the
    alarm region and sidedness of the run."""
    rows = []
    for det, by_foot in heights.items():
        pooled = np.concatenate([by_foot[i] for i in controls])
        owner = np.concatenate([np.full(len(by_foot[i]), pairs['subject'][i]) for i in controls])
        for level in LEVELS:
            thr = threshold(pooled, len(controls), level)
            counts = pd.Series(owner[pooled >= thr]).value_counts()
            rows.append(dict(detector=det, level=level, threshold=thr, false_peaks=counts.sum(), subjects=len(counts),
                             top3_share=counts.iloc[:3].sum() / counts.sum()))
    fixed = []
    for i in controls:
        region = alarm_region(pairs['mask'][i], pairs['ref_mask'][i], erosion_px)
        difference = pairs['temp'][i] - pairs['ref_temp'][i]
        difference = np.abs(difference) if two_sided else difference
        quadrant = quadrants(region)
        fixed.append(dict(pixel_peaks=(heights['pixel_matched'][i] >= RULE_DEGC).sum(),
                          pixel_tol_peaks=(heights[f'pixel_tol{TOLERANCE_CM:g}_matched'][i] >= RULE_DEGC).sum(),
                          pixel_any=difference[region].max() >= RULE_DEGC,
                          quadrant_any=max(difference[quadrant == q].mean() for q in range(4)) >= RULE_DEGC,
                          **{f'{name}_alarms': (heights[f'{name}_matched'][i] >= RULE_DEGC).sum() for name in SITE_SPOTS_CM}))
    return pd.DataFrame(rows), pd.DataFrame(fixed)


def alarm_rates(control_heights, other_heights, level):
    """Alarms per foot and the fraction of feet with any alarm, in control feet and another group, at thresholds set on
    the control feet. In diabetic feet these are alarm rates, not false-alarm rates: the feet may carry inflammation."""
    rows = []
    for det in control_heights:
        controls = sorted(control_heights[det])
        thr = threshold(np.concatenate([control_heights[det][i] for i in controls]), len(controls), level)
        for group, heights in [('control', control_heights[det]), ('other', other_heights[det])]:
            counts = np.array([(h >= thr).sum() for h in heights.values()])
            rows.append(dict(detector=det, group=group, per_foot=counts.mean(), any_alarm=(counts > 0).mean()))
    # The rules at their own 2.2 degC threshold, read from the heights of their matched versions.
    for name, column in [('pixel_fixed', 'pixel_matched'), ('pixel_tol_fixed', f'pixel_tol{TOLERANCE_CM:g}_matched'),
                         *((f'{site}_fixed', f'{site}_matched') for site in SITE_SPOTS_CM)]:
        for group, heights in [('control', control_heights[column]), ('other', other_heights[column])]:
            counts = np.array([(h >= RULE_DEGC).sum() for h in heights.values()])
            rows.append(dict(detector=name, group=group, per_foot=counts.mean(), any_alarm=(counts > 0).mean()))
    return pd.DataFrame(rows)


def subject_maxima(foot_heights, threshold_weights, subject_of):
    """Largest hotspot-free peak of each drawn control subject, repeated as often as the subject was drawn."""
    best, draws = {}, {}
    for i, w in threshold_weights.items():
        best[subject_of[i]] = max(best.get(subject_of[i], -np.inf), foot_heights[i].max(initial=-np.inf))
        draws[subject_of[i]] = w
    return np.repeat(list(best.values()), list(draws.values()))


def mda_table(heights, insertions, threshold_weights, insertion_weights, level, by=(), suffix='', site_weights=None,
              conformal=None):
    """MDA per detector and stratum. Thresholds pool the null peaks of the control feet in
    `threshold_weights`, each repeated as often as its subject was drawn; each inserted foot counts
    as often as `insertion_weights` says (the same draw for control backgrounds, an independent
    draw of diabetic subjects for diabetic backgrounds). `suffix` picks the insertion statistic of a
    sensitivity analysis (erosion, two-sided), `site_weights` repeats each site's insertions that many times,
    and `conformal` = (alpha, subject of each control foot) replaces the per-foot level by the split-conformal
    threshold for P(any false peak) <= alpha."""
    n_feet = sum(threshold_weights.values())
    amplitude = insertions.amplitude.to_numpy()
    weight = insertions.foot.map(insertion_weights).fillna(0).to_numpy().astype(int)
    if site_weights:
        weight = weight * insertions.site.map(site_weights).fillna(0).to_numpy().astype(int)
    # Rows of each stratum that carry weight; a stratum with no drawn foot (possible for the region strata) has no
    # estimate in this resample.
    strata = [(keys, k[weight[k] > 0]) for keys, k in sorted(insertions.groupby(['size', 'depth', *by]).indices.items())]
    strata = [(keys, k) for keys, k in strata if len(k)]

    def column(det):
        if det in MATCHED_STATISTIC:
            return MATCHED_STATISTIC[det] + suffix
        return det + suffix

    rows = []
    inserted = [det for det in heights if column(det) in insertions]   # null maps may hold more references than were inserted
    fixed = [det for det, column in FIXED.items() if column + suffix in insertions]
    for det in inserted + fixed:
        if det in FIXED:
            thr, stat = RULE_DEGC, insertions[FIXED[det] + suffix]
        else:
            if conformal:
                alpha, subject_of = conformal
                thr = conformal_threshold(subject_maxima(heights[det], threshold_weights, subject_of), alpha)
            else:
                pooled = np.concatenate([np.repeat(heights[det][i], w) for i, w in threshold_weights.items()])
                thr = threshold(pooled, n_feet, level)
            stat = insertions[column(det)]
        detected = (stat >= thr).to_numpy()
        for keys, k in strata:
            zero = amplitude[k] == 0
            guess = np.average(detected[k][zero], weights=weight[k][zero])
            mda = minimum_detectable_amplitude(amplitude[k][~zero], detected[k][~zero], guess, SENSITIVITY, weight[k][~zero])
            rows.append(dict(detector=det, **dict(zip(['size', 'depth', *by], keys)), threshold=thr, guess=guess, mda=mda))
    return pd.DataFrame(rows)


def weights(draw, subjects_of_foot):
    count = pd.Series(draw).value_counts()
    return {i: int(count[s]) for i, s in subjects_of_foot.items() if s in count}


def init_worker(heights, insertions, control_feet, inserted_feet, level, by, options):
    global SHARED
    SHARED = (heights, insertions, control_feet, inserted_feet, level, by, options)


def one_resample(draws):
    heights, insertions, control_feet, inserted_feet, level, by, options = SHARED
    control_draw, inserted_draw = draws
    threshold_weights = weights(control_draw, control_feet)
    insertion_weights = threshold_weights if inserted_draw is None else weights(inserted_draw, inserted_feet)
    return mda_table(heights, insertions, threshold_weights, insertion_weights, level, by, **options)


def one_split(halves):
    """The hotspots inserted into one half of the control subjects, judged with thresholds set on the other half
    (held-out) and on the same half (same-feet); the insertions are identical, so the difference is the threshold's
    dependence on the evaluated feet (records/held_out_threshold_spec.json)."""
    heights, insertions, control_feet, _, level, by, options = SHARED
    evaluated, other = ({i: 1 for i, s in control_feet.items() if s in half} for half in halves)
    return pd.concat([mda_table(heights, insertions, other, evaluated, level, by, **options).assign(thresholds='held_out'),
                      mda_table(heights, insertions, evaluated, evaluated, level, by, **options).assign(thresholds='same_feet')])


def statistic_suffix(erosion_px, two_sided):
    """Column suffix of the insertion statistic that a sensitivity analysis reads (written by detection.insert)."""
    return ('@abs' if two_sided else '') + (f'@e{erosion_px}' if erosion_px != EROSION_PX else '')


def main(null_path, insertions_path, out, n_boot, seed, by, erosion_px=EROSION_PX, two_sided=False, site_weighting=False, conformal_alpha=None,
         threshold_group='CG', single_seeds=False, level=PRIMARY, held_out_splits=0):
    pairs, scale = load()
    out = str(out)
    null = dict(np.load(null_path))
    if single_seeds:
        null = with_single_seeds(null)
    heights = null_peaks(pairs, scale, null, threshold_group, erosion_px=erosion_px, two_sided=two_sided)
    controls = sorted(heights['prewhitened'])
    spread, fixed = null_report(heights, pairs, controls, erosion_px, two_sided)
    spread.to_csv(out.replace('.csv', '_null_spread.csv'), index=False)
    fixed.mean().to_frame('control_rate').to_csv(out.replace('.csv', '_fixed_rules.csv'))
    insertions = pd.read_csv(insertions_path)
    suffix = statistic_suffix(erosion_px, two_sided)
    if erosion_px != EROSION_PX:
        # A hotspot whose detection zone has no lattice point or pixel left in the eroded region cannot be detected by
        # any detector; such insertions are left out for all detectors alike.
        reachable = np.isfinite(insertions[f'a_global@e{erosion_px}']) & np.isfinite(insertions[f'pixel_max@e{erosion_px}'])
        insertions = insertions[reachable].reset_index(drop=True)
    if 'registration' in by:
        # Registration quality: Dice of the target mask and the warped contralateral mask, in tertiles of the inserted feet.
        dice = {i: 2 * (pairs['mask'][i] & pairs['ref_mask'][i]).sum() / (pairs['mask'][i].sum() + pairs['ref_mask'][i].sum())
                for i in np.unique(insertions.foot)}
        insertions['registration'] = pd.qcut(insertions.foot.map(dice), 3, labels=['low', 'mid', 'high']).astype(str)
    if 'region' in by:
        # Foot region of the hotspot centre (records/full_foot_zmap.json): 0 toe end, 1 edge band, 2 interior.
        insertions['region'] = [regions(pairs['mask'][i])[r, c] for i, r, c in
                                zip(insertions.foot, insertions.centre_row, insertions.centre_col)]
    control_feet = {i: pairs['subject'][i] for i in controls}
    inserted_feet = {i: pairs['subject'][i] for i in np.unique(insertions.foot)}
    same = set(inserted_feet) <= set(control_feet)
    options = dict(suffix=suffix, site_weights=QIN_2022 if site_weighting else None,
                   conformal=(conformal_alpha, control_feet) if conformal_alpha else None)

    rng = np.random.default_rng(seed)
    control_subjects = np.unique(list(control_feet.values()))
    if held_out_splits:
        halves = []
        # Equal halves, one subject left out when the count is odd, so that held-out and same-feet thresholds take the
        # same rank round(level x feet) and differ only in the feet they come from.
        for _ in range(held_out_splits):
            order = rng.permutation(control_subjects)
            half = len(order) // 2
            first, second = set(order[:half]), set(order[half:2 * half])
            halves += [(first, second), (second, first)]
        with Pool(20, initializer=init_worker, initargs=(heights, insertions, control_feet, inserted_feet, level, by, options)) as pool:
            tables = pool.map(one_split, halves, chunksize=4)
        pd.concat([t.assign(level=level, split=n // 2, direction=n % 2) for n, t in enumerate(tables)]).to_csv(out, index=False)
        print('saved', out)
        return

    ones = {i: 1 for i in controls}
    levels = [level] if conformal_alpha else sorted({*LEVELS, level})
    results = [mda_table(heights, insertions, ones, ones if same else {i: 1 for i in inserted_feet}, level, by, **options)
               .assign(level=level, resample=-1) for level in levels]
    inserted_subjects = np.unique(list(inserted_feet.values()))
    draws = [(rng.choice(control_subjects, len(control_subjects)), None if same else rng.choice(inserted_subjects, len(inserted_subjects)))
             for _ in range(n_boot)]
    with Pool(20, initializer=init_worker, initargs=(heights, insertions, control_feet, inserted_feet, level, by, options)) as pool:
        boot = pool.map(one_resample, draws, chunksize=4)
    results += [b.assign(level=level, resample=n) for n, b in enumerate(boot)]
    pd.concat(results).to_csv(out, index=False)
    print('saved', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--null', default=EXPERIMENTS / 's5/null_maps.npz')
    parser.add_argument('--insertions', default=EXPERIMENTS / 's5/insertions_CG.csv')
    parser.add_argument('--out', default=EXPERIMENTS / 's5/mda_CG.csv')
    parser.add_argument('--n-boot', type=int, default=S5['bootstrap']['n'])
    parser.add_argument('--seed', type=int, default=20261004)
    parser.add_argument('--by', nargs='*', default=[], help='extra strata: site, registration, region')
    parser.add_argument('--erosion', type=int, default=EROSION_PX, help='alarm-region erosion in grid pixels (spec sensitivity: 5, 9)')
    parser.add_argument('--two-sided', action='store_true', help='alarms on |z| (spec secondary)')
    parser.add_argument('--qin-weights', action='store_true', help='weight sites by Qin 2022 hotspot frequencies (spec secondary)')
    parser.add_argument('--conformal', type=float, default=None, help='split-conformal threshold for P(any false peak) <= alpha')
    parser.add_argument('--threshold-group', default='CG', choices=['CG', 'DM'],
                        help='hotspot-free feet whose peaks set the thresholds (DM: alarm rates equal on diabetic feet)')
    parser.add_argument('--single-seeds', action='store_true', help='also each seed of c and d alone (records/seed_spec.json)')
    parser.add_argument('--level', type=float, default=PRIMARY, help='false peaks per control foot of the bootstrapped thresholds')
    parser.add_argument('--held-out-splits', type=int, default=0,
                        help='instead of the bootstrap, this many random halvings of the control subjects (records/held_out_threshold_spec.json)')
    args = parser.parse_args()
    main(args.null, args.insertions, args.out, args.n_boot, args.seed, tuple(args.by), args.erosion, args.two_sided,
         args.qin_weights, args.conformal, args.threshold_group, args.single_seeds, args.level, args.held_out_splits)
