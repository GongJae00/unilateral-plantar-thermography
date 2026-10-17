"""Every detection number the paper reports, from the stored runs of detection.mda, detection.insert and
detection.stress, written to results/detection.json.

MDA values outside the amplitude range are written as ">4" or "<0.25". Differences use MDA censored to that range (an
interpretation rule fixed before any result, outside the hashed records/s5_spec.json), so a censored detector's deficit
is understated, never overstated. Intervals are percentile intervals over the subject bootstrap resamples stored with
each run. Two false-alarm levels carry intervals: the primary 0.5 false alarms per control foot and the six-site rule's
own rate on the control feet. The held-out thresholds report ranges over random halvings, not bootstrap intervals.

    python -m detection.summary
"""

import json

import numpy as np
import pandas as pd
from scipy import stats

from data.inaoe import coarse_export, load
from detection import mda
from detection.alarms import EROSION_PX, RULE_DEGC, S5, TOLERANCE_CM, TOLERANCES_CM, alarm_region, conformal_threshold, site_spots, threshold
from detection.zmap import centre_table, fit_null, residual, zscore
from reference.crossfit import EXPERIMENTS
from reference.holes import REGION_NAMES, REPO, regions

RUNS = EXPERIMENTS / 's5'
FLOOR, CENSOR = min(S5['hotspots']['amplitude_degC']), max(S5['hotspots']['amplitude_degC'])
HEADLINE = dict(size=S5['endpoint']['headline_stratum']['source_diameter_cm'], depth=S5['endpoint']['headline_stratum']['depth_mm'])
PRIMARY = S5['false_alarm']['primary_level']
SIZES = S5['hotspots']['source_diameter_cm']
TOLERANT = [f'pixel_tol{t:g}_matched' for t in TOLERANCES_CM]
REFERENCES = ['c_learned', 'c_adaptive', 'd_learned', 'd_adaptive']
RULES = ['pixel_fixed', 'pixel_matched', 'pixel_tol_fixed', *TOLERANT, 'pixel_tol_best',
         'site_point_fixed', 'site_point_matched', 'site_range_matched', 'interpercentile_range_matched', 'full_range_matched']
MAIN = [*REFERENCES, 'prewhitened', *RULES]

# (first, second): the difference is MDA(second) - MDA(first), positive when the first detects smaller hotspots.
COMPARISONS = {
    **{f'{ref}_vs_{rule}': (ref, rule) for ref in ['d_learned', 'd_adaptive'] for rule in ['pixel_tol_best', 'pixel_fixed', 'site_point_fixed']},
    **{f'{ref}_vs_{rule}': (ref, rule) for ref in ['c_learned', 'c_adaptive']
       for rule in ['site_range_matched', 'interpercentile_range_matched', 'pixel_tol_best']},
    'contralateral_learned_map': ('d_learned', 'c_learned'),
    **{f'site_point_matched_vs_{ref}': ('site_point_matched', ref) for ref in ['c_learned', 'd_learned', 'd_adaptive']},
    'pixel_tol_best_vs_prewhitened': ('pixel_tol_best', 'prewhitened'),
    **{f'{ref}_vs_{rule}': (ref, rule) for ref in ['c_learned', 'c_adaptive'] for rule in ['full_range_matched']},
}
PRESPECIFIED = {
    'learning_mean': ('d_adaptive', 'b2_adaptive'),
    'learning_mean_one_foot': ('c_adaptive', 'b1_adaptive'),
    'contralateral_learned': ('d_adaptive', 'c_adaptive'),
    'contralateral_nonlearned': ('b2_adaptive', 'b1_adaptive'),
    'learning_variance': ('d_adaptive', 'd_learned'),
    'adaptivity': ('d_adaptive', 'd_template'),
    'offset': ('a_global', 'pixel_matched'),
    'prediction_b2_vs_a': ('b2_adaptive', 'a_adaptive'),
}


def shown(mda_value):
    if mda_value > CENSOR:
        return f'>{CENSOR:g}'
    if mda_value < FLOOR:
        return f'<{FLOOR:g}'
    return round(float(mda_value), 4)


def with_best_tolerance(frame):
    """Adds the registration-tolerant rule at its best tolerance: in each resample and stratum the lowest MDA over the
    tolerances of records/tolerant_rule_spec.json, a choice that favours the rule."""
    tolerant = frame[frame.detector.isin(TOLERANT)]
    keys = [c for c in frame.columns if c not in ('detector', 'threshold', 'guess', 'mda')]
    return pd.concat([frame, tolerant.groupby(keys).mda.min().reset_index().assign(detector='pixel_tol_best')], ignore_index=True)


def runs(name, level=PRIMARY):
    frame = pd.read_csv(RUNS / name)
    frame = with_best_tolerance(frame[np.isclose(frame.level, level, atol=1e-4)])
    return frame.assign(censored=frame.mda.clip(FLOOR, CENSOR))


def select(frame, **stratum):
    for key, value in stratum.items():
        frame = frame[frame[key] == value]
    return frame


def interval(values):
    return np.percentile(values, [2.5, 97.5]).round(4).tolist()


def mda_with_interval(frame, detector, **stratum):
    g = select(frame, detector=detector, **stratum)
    boot = g[g['resample'] >= 0].censored
    return dict(mda=shown(g[g['resample'] == -1].mda.iloc[0]), interval=interval(boot) if len(boot) else None)


def difference(frame, first, second, **stratum):
    wide = select(frame, **stratum).pivot_table(index='resample', columns='detector', values='censored')
    diff = wide[second] - wide[first]
    boot = diff[diff.index >= 0]
    # Ties are resamples in which both MDAs are censored at the same bound.
    return dict(difference=round(float(diff.loc[-1]), 4), interval=interval(boot), share_positive=round(float((boot > 0).mean()), 4),
                share_tied=round(float((boot == 0).mean()), 4))


def strata(frame):
    return sorted({(s, d) for s, d in zip(frame['size'], frame.depth)})


def contrast_table(frame, contrasts):
    return {name: {f'{s:g}cm_{d:g}mm': difference(frame, first, second, size=s, depth=d) for s, d in strata(frame)}
            for name, (first, second) in contrasts.items()}


def size_table(frame, detectors):
    """MDA with intervals at the headline depth for each source size."""
    present = set(frame.detector)
    return {det: {f'{s:g}cm': mda_with_interval(frame, det, size=s, depth=HEADLINE['depth']) for s in SIZES} for det in detectors if det in present}


def size_trend(frame, first, second, small=1, large=3):
    """Depth-averaged difference at the large source minus at the small one, with its bootstrap interval."""
    wide = frame.pivot_table(index=['resample', 'size', 'depth'], columns='detector', values='censored')
    per = (wide[second] - wide[first]).groupby(['resample', 'size']).mean().unstack('size')
    trend = per[large] - per[small]
    return dict(difference=round(float(trend.loc[-1]), 4), interval=interval(trend[trend.index >= 0]),
                share_positive=round(float((trend[trend.index >= 0] > 0).mean()), 4))


def by_stratum(frame, key, first, second):
    out = {}
    for value in sorted(frame[key].unique()):
        g = select(frame[frame[key] == value], **HEADLINE)
        out[value] = dict(**{det: mda_with_interval(g, det) for det in (first, second)}, **difference(g, first, second))
    return out


def level_curves(*names):
    """Point MDA at the headline depth for each detector, source size and false-alarm level of the runs."""
    frame = pd.concat([pd.read_csv(RUNS / name) for name in names])
    frame = frame[(frame['resample'] == -1) & (frame.depth == HEADLINE['depth'])].drop_duplicates(['detector', 'size', 'level'])
    frame = pd.concat([with_best_tolerance(g) for _, g in frame.groupby('level')])
    return {det: {f'{s:g}cm': {f'{row.level:.4g}': shown(row.mda) for row in g[g['size'] == s].sort_values('level').itertuples()} for s in SIZES}
            for det, g in frame.groupby('detector') if det in MAIN}


def alarm_rates(control_heights, diabetic_heights, coarse, level, detectors):
    """Alarms per foot and the share of feet with any alarm at thresholds set on the control feet, for the control feet,
    all diabetic feet and each diabetic acquisition block. Diabetic feet may carry inflammation, so their rates are alarm
    rates, not false-alarm rates."""
    blocks = {'diabetic': diabetic_heights,
              'diabetic_fine_export': {det: {i: h for i, h in by_foot.items() if not coarse[i]} for det, by_foot in diabetic_heights.items()},
              'diabetic_coarse_export': {det: {i: h for i, h in by_foot.items() if coarse[i]} for det, by_foot in diabetic_heights.items()}}
    out = {}
    for name, heights in blocks.items():
        rates = mda.alarm_rates(control_heights, heights, level)
        for row in rates[rates.detector.isin(detectors)].itertuples():
            group = 'control' if row.group == 'control' else name
            out.setdefault(row.detector, {})[group] = dict(per_foot=round(row.per_foot, 4), any_alarm=round(row.any_alarm, 4))
    return out


def calibration_transfer(pairs, scale, null, coarse):
    """Why a threshold set on control feet keeps its meaning on diabetic feet: the SD of z per group and hole radius,
    and how well the learned predictive scale ranks each foot's residual size (Spearman over feet, mean |residual|
    against mean predicted scale)."""
    at = centre_table(pairs, scale, null)
    group = np.select([pairs['group'] == 'CG', coarse], ['control', 'diabetic_coarse_export'], 'diabetic_fine_export')[null['foot']]
    fit = fit_null(null['target'], null, at, group == 'control')
    out = {}
    for mean in ['c', 'd']:
        for variance in ['learned', 'adaptive']:
            z = zscore(fit, (mean, variance), null['target'], null, at)
            out[f'z_sd_{mean}_{variance}'] = {f'{g}_{r:g}cm': round(float(z[(null['radius'] == r) & (group == g)].std()), 4)
                                               for g in np.unique(group) for r in np.unique(null['radius'])}
        feet = pd.DataFrame(dict(foot=null['foot'], group=group, residual=np.abs(residual(null['target'], null, mean)),
                                 scale=np.sqrt(null[f'{mean}_var'].mean(1)))).groupby(['foot', 'group']).mean().reset_index()
        out[f'scale_tracks_residual_spearman_{mean}'] = {g: round(float(stats.spearmanr(f.residual, f.scale)[0]), 4) for g, f in feet.groupby('group')}
    return out


# Sensitivity analyses named in records/s5_spec.json, each a detection.mda run on the primary hotspots (500 resamples).
SENSITIVITY_RUNS = {
    'erosion_5px': 'mda_CG_e5.csv',
    'erosion_9px': 'mda_CG_e9.csv',
    'two_sided': 'mda_CG_abs.csv',
    'site_weighted_qin2022': 'mda_CG_qin.csv',
    'conformal_alpha_0.1': 'mda_CG_conformal10.csv',
    'conformal_alpha_0.2': 'mda_CG_conformal20.csv',
    'controls_only_training': 'mda_CG_controls.csv',
}
SENSITIVITY_DETECTORS = [*REFERENCES, 'd_template', 'prewhitened', 'a_global', 'a_adaptive', 'b1_adaptive', 'b2_adaptive', 'pixel_fixed', 'pixel_matched']


def sensitivity(name, run):
    frame = runs(run)
    present = [det for det in SENSITIVITY_DETECTORS if det in set(frame.detector)]
    out = dict(mda={det: mda_with_interval(frame, det, **HEADLINE) for det in present},
               d_learned_vs_pixel_fixed=difference(frame, 'd_learned', 'pixel_fixed', **HEADLINE),
               learning_mean=difference(frame, *PRESPECIFIED['learning_mean'], **HEADLINE),
               contralateral_learned=difference(frame, *PRESPECIFIED['contralateral_learned'], **HEADLINE))
    # The tolerant rule is one-sided by construction, so the two-sided run has no tolerant comparison.
    return out if name == 'two_sided' else {**out, 'tolerant_robustness': tolerant_robustness(frame)}


def tolerant_robustness(frame):
    """records/tolerant_robustness_spec.json: the two-foot U-Net against the tolerant rule for each source size and the
    one-foot U-Net against the single-foot rules for 1 cm sources, at 3 mm."""
    return dict(mda={det: mda_with_interval(frame, det, **HEADLINE) for det in ['pixel_tol_best', 'site_range_matched', 'interpercentile_range_matched']},
                d_learned_vs_pixel_tol_best={f'{s:g}cm': difference(frame, 'd_learned', 'pixel_tol_best', size=s, depth=HEADLINE['depth']) for s in SIZES},
                **{f'c_learned_vs_{rule}': difference(frame, 'c_learned', rule, **HEADLINE) for rule in ['site_range_matched', 'interpercentile_range_matched']})


# records/held_out_threshold_spec.json: detectors and comparisons read with held-out and same-feet thresholds.
HELD_OUT_DETECTORS = [*REFERENCES, f'pixel_tol{TOLERANCE_CM:g}_matched', 'pixel_matched', 'site_point_matched', 'site_range_matched',
                      'interpercentile_range_matched']
HELD_OUT_COMPARISONS = {f'd_learned_vs_pixel_tol{TOLERANCE_CM:g}_matched': ('d_learned', f'pixel_tol{TOLERANCE_CM:g}_matched'),
                        'c_learned_vs_site_range_matched': ('c_learned', 'site_range_matched')}


def held_out(name):
    """Mean over random halvings of the control subjects of the MDA with thresholds from the other half and from the same
    half, their difference (the optimism of same-feet thresholds) with its 2.5-97.5 percentile range over halvings, and
    the comparisons under both."""
    frame = pd.read_csv(RUNS / name)
    frame = frame[frame.depth == HEADLINE['depth']].assign(censored=frame.mda.clip(FLOOR, CENSOR))
    wide = frame.pivot_table(index=['split', 'direction', 'size'], columns=['detector', 'thresholds'], values='censored')

    def summary(values):
        return {f'{s:g}cm': dict(mean=round(float(v.mean()), 4), range=interval(v)) for s, v in values.groupby(level='size')}

    out = {det: dict(held_out=summary(wide[det, 'held_out']), same_feet=summary(wide[det, 'same_feet']),
                     optimism=summary(wide[det, 'held_out'] - wide[det, 'same_feet'])) for det in HELD_OUT_DETECTORS}
    for comparison, (first, second) in HELD_OUT_COMPARISONS.items():
        out[comparison] = {thresholds: summary(wide[second, thresholds] - wide[first, thresholds]) for thresholds in ['held_out', 'same_feet']}
    return out


def conformal_check(heights, subject_of, alpha, seed, n_splits=200):
    """Split-conformal check: thresholds from half the control subjects, and the fraction of the other half's feet with
    any false peak at that threshold, averaged over random splits (it should not exceed alpha on average)."""
    rng = np.random.default_rng(seed)
    subjects = np.unique(list(subject_of.values()))
    rates = []
    for _ in range(n_splits):
        calibration = set(rng.permutation(subjects)[:len(subjects) // 2])
        calibration_feet = {i: 1 for i in subject_of if subject_of[i] in calibration}
        thr = conformal_threshold(mda.subject_maxima(heights, calibration_feet, subject_of), alpha)
        rates.append(np.mean([heights[i].max(initial=-np.inf) >= thr for i in subject_of if i not in calibration_feet]))
    return round(float(np.mean(rates)), 4)


def false_peak_density(heights, labels, pairs, scale, thresholds):
    """False peaks per foot and per 100 cm2 of alarm region, by foot region (0 toe end, 1 edge band, 2 interior).
    `thresholds` maps each reported detector to (the detector whose peaks it counts, threshold)."""
    feet = sorted(heights['prewhitened'])
    area = np.zeros(3)
    for i in feet:
        within = alarm_region(pairs['mask'][i], pairs['ref_mask'][i], EROSION_PX)
        area += np.bincount(regions(pairs['mask'][i])[within], minlength=3) * scale[i, 0] * scale[i, 1]
    out = {}
    for name, (det, thr) in thresholds.items():
        count = np.zeros(3)
        for i in feet:
            count += np.bincount(labels[det][i][heights[det][i] >= thr], minlength=3)
        out[name] = {region: dict(per_foot=round(float(count[k] / len(feet)), 4), per_100cm2=round(float(100 * count[k] / area[k]), 4))
                     for k, region in REGION_NAMES.items()}
    return out


# The fused detector (detection.detector): the left-right contrast evidence and its union with the two-foot U-Net's
# learned map, each at its best tolerance per resample (records/pooled_contrast_spec.json), and the one-foot union
# (records/onefoot_union_spec.json). Insertion sets: primary positions (explored there), new positions a and b and the
# unseen shapes (the confirmation), diabetic backgrounds with control or diabetic thresholds (the latter post hoc), and
# the same hotspot in both feet (post hoc; the left-right evidence recomputed through the tolerance, detection.detector).
DETECTOR_RUNS = {'primary': 'detector_two_foot_CG.csv', 'new_positions_a': 'detector_two_foot_seed2.csv', 'new_positions_b': 'detector_two_foot_seed3.csv',
                 'unseen_shapes': 'detector_two_foot_shapes.csv', 'diabetic_backgrounds': 'detector_two_foot_DM.csv',
                 'diabetic_backgrounds_diabetic_thresholds': 'detector_two_foot_DM_dmthr.csv', 'bilateral': 'detector_two_foot_bilateral.csv'}
ONE_FOOT_RUNS = {'primary': 'detector_one_foot_CG.csv', 'new_positions_a': 'detector_one_foot_seed2.csv'}
TWO_FOOT = ['pixel_tol_best', 'pooled_contrast_best', 'd_learned', 'd_adaptive', 'union_best']
ONE_FOOT = ['c_learned', 'c_template', 'onefoot_forward', 'onefoot_direct', 'onefoot_union', 'pixel_tol_best']


def detector_runs(name, level=PRIMARY):
    """A detector run at one level, with each tolerance-swept detector also at its best tolerance per resample."""
    frame = pd.read_csv(RUNS / name, dtype={'size': str})
    frame = frame[np.isclose(frame.level, level, atol=1e-4)]
    keys = [c for c in frame.columns if c not in ('detector', 'threshold', 'guess', 'mda')]
    for prefix, best in [('pixel_tol', 'pixel_tol_best'), ('pooled_contrast', 'pooled_contrast_best'), ('union', 'union_best')]:
        swept = frame[frame.detector.str.match(rf'{prefix}[0-9.]+(_matched)?$')]
        if len(swept):
            frame = pd.concat([frame, swept.groupby(keys).mda.min().reset_index().assign(detector=best)], ignore_index=True)
    return frame.assign(censored=frame.mda.clip(FLOOR, CENSOR))


def detector_set(frame, detectors, comparisons):
    sizes = sorted(frame['size'].unique())
    present = [d for d in detectors if d in set(frame.detector)]
    return dict(mda={d: {size: mda_with_interval(frame, d, size=size) for size in sizes} for d in present},
                **{f'{a}_vs_{b}': {size: difference(frame, a, b, size=size) for size in sizes}
                   for a, b in comparisons if a in present and b in present})


def detector_summary(six_site_level):
    two = [('pooled_contrast_best', 'pixel_tol_best'), ('union_best', 'pixel_tol_best'), ('pooled_contrast_best', 'd_learned'),
           ('union_best', 'pooled_contrast_best'), ('union_best', 'd_learned')]
    one = [('onefoot_union', 'c_learned'), ('onefoot_forward', 'onefoot_direct'), ('onefoot_union', 'pixel_tol_best'), ('onefoot_forward', 'c_template')]
    out = {'two_foot': {}, 'one_foot': {}}
    for name, file in DETECTOR_RUNS.items():
        levels = [PRIMARY] if 'diabetic_thresholds' in name else [PRIMARY, six_site_level]
        out['two_foot'][name] = {f'{level:.4g}': detector_set(detector_runs(file, level), TWO_FOOT, two) for level in levels}
    for name, file in ONE_FOOT_RUNS.items():
        if (RUNS / file).exists():
            out['one_foot'][name] = {f'{level:.4g}': detector_set(detector_runs(file, level), ONE_FOOT, one) for level in [PRIMARY, six_site_level]}
    # MDA against the false-alarm rate on new positions a (full sample): how the comparisons move toward clinical rates.
    out['curves_new_positions_a'] = {}
    for level in sorted(pd.read_csv(RUNS / 'detector_two_foot_seed2.csv', usecols=['level']).level.unique()):
        full = detector_runs('detector_two_foot_seed2.csv', level)
        full = full[full['resample'] == -1]
        out['curves_new_positions_a'][f'{level:.4g}'] = {d: {row['size']: shown(row.mda) for _, row in full[full.detector == d].iterrows()} for d in TWO_FOOT}
    by_site = detector_runs('detector_two_foot_seed2_site.csv')
    out['by_site_new_positions_a'] = {site: detector_set(g, ['site_point_matched', *TWO_FOOT], [('union_best', 'site_point_matched'), ('union_best', 'pixel_tol_best')])
                                      for site, g in by_site.groupby('site')}
    crossover = pd.read_csv(RUNS / 'crossover_CG.csv')
    out['crossover_first_order'] = {str(source): round(float(g.first_order_mda.min()), 4) for source, g in crossover.groupby('source')}
    return out


def main(out):
    pairs, scale = load()
    coarse = coarse_export(pairs)
    null = dict(np.load(RUNS / 'null_maps.npz'))
    control_heights, control_labels = mda.null_peaks(pairs, scale, null, with_regions=True)
    diabetic_heights = mda.null_peaks(pairs, scale, null, 'DM')
    controls = sorted(control_heights['prewhitened'])
    fixed = pd.read_csv(RUNS / 'mda_CG_fixed_rules.csv', index_col=0).control_rate
    six_site_level = float(fixed['site_point_alarms'])
    pooled = {det: np.concatenate([control_heights[det][i] for i in controls]) for det in control_heights}

    result = {'operating_point': dict(
        six_site_level=round(six_site_level, 5),
        rules_at_2_2degC_per_control_foot=dict(pixel=round(float(fixed['pixel_peaks']), 4), pixel_any=round(float(fixed['pixel_any']), 4),
                                               tolerant=round(float(fixed['pixel_tol_peaks']), 4), six_site=round(six_site_level, 4),
                                               six_site_spot=round(float(fixed['site_spot_alarms']), 4)),
        thresholds={f'{level:.4g}': {det: round(float(threshold(pooled[det], len(controls), level)), 4) for det in
                                     [*REFERENCES, 'pixel_matched', *TOLERANT, 'site_point_matched', 'site_range_matched', 'interpercentile_range_matched',
                                      'full_range_matched']}
                    for level in [PRIMARY, six_site_level]})}

    # MDA and comparisons at the primary level and at the six-site rule's rate.
    for key, level in [('primary', PRIMARY), ('six_site_level', six_site_level)]:
        frame = runs('mda_CG.csv' if level == PRIMARY else 'mda_CG_sitelevel.csv', level)
        result[key] = dict(mda=size_table(frame, MAIN),
                           comparisons={name: {f'{s:g}cm': difference(frame, first, second, size=s, depth=HEADLINE['depth']) for s in SIZES}
                                        for name, (first, second) in COMPARISONS.items()},
                           gain_over_tolerant_rule_3cm_minus_1cm={ref: size_trend(select(frame, depth=HEADLINE['depth']), ref, 'pixel_tol_best')
                                                                  for ref in REFERENCES})
    result['primary']['strata'] = {det: {f'{s:g}cm_{d:g}mm': shown(g[(g['size'] == s) & (g.depth == d)].mda.iloc[0]) for s, d in strata(g)}
                                   for det, g in runs('mda_CG.csv').query('resample == -1').groupby('detector') if det in MAIN}
    result['level_curves'] = level_curves('mda_CG.csv', 'mda_CG_sitelevel.csv')

    # By insertion site at the primary rate: the rules that read sites or one value per foot against the U-Nets.
    by_site_primary = runs('mda_CG_site.csv')
    result['primary']['by_site'] = {det: {site: mda_with_interval(select(g, **HEADLINE), det) for site, g in by_site_primary.groupby('site')}
                                    for det in ['c_learned', 'd_learned', 'pixel_tol_best', 'site_point_matched', 'site_range_matched',
                                                'interpercentile_range_matched', 'full_range_matched']}
    # The same split as differences: which sites carry the U-Nets' gain over the left-right and single-foot rules.
    result['primary']['by_site_comparisons'] = {f'{first}_vs_{second}': by_stratum(by_site_primary, 'site', first, second)
                                                for first, second in [('d_learned', 'pixel_tol_best'), ('d_adaptive', 'pixel_tol_best'),
                                                                      ('c_learned', 'pixel_tol_best'), ('d_learned', 'site_point_matched'),
                                                                      ('c_learned', 'site_range_matched')]}

    # Which of the six read sites is coolest on each control foot: a hotspot there lowers the range rule's statistic.
    coolest = [min(site_spots(alarm_region(pairs['mask'][i], pairs['ref_mask'][i], EROSION_PX), *scale[i], 0.0).items(),
                   key=lambda site: pairs['temp'][i][site[1][0]])[0] for i in controls]
    result['primary']['coolest_read_site_control_feet'] = pd.Series(coolest).value_counts().to_dict()

    # Lesions at the same site of both feet (detection.insert --mode bilateral), thresholds from the control feet.
    result['bilateral'] = size_table(runs('mda_bilateral_CG.csv'), MAIN)

    # Six-site rule by insertion site at its own rate: the rule reads only its sites, the maps every lattice point.
    by_site = runs('mda_CG_sitelevel_site.csv', six_site_level)
    result['six_site_level']['by_site'] = {ref: by_stratum(by_site, 'site', ref, 'site_point_fixed') for ref in REFERENCES}

    # The learned z is the normal quantile of a Student-t probability, so it grows ever more slowly with the residual;
    # the median over each hotspot's zone shows how the two maps respond to amplitude.
    inserted = select(pd.read_csv(RUNS / 'insertions_CG.csv'), **HEADLINE)
    result['zone_z_by_amplitude'] = {det: {f'{a:g}': round(float(v), 4) for a, v in inserted.groupby('amplitude')[det].median().items()}
                                     for det in REFERENCES}

    # Thresholds set on control feet, applied to diabetic feet and to each acquisition block.
    transfer_detectors = [*REFERENCES, 'pixel_fixed', 'pixel_tol_fixed', 'site_point_fixed']
    result['transfer'] = dict(
        diabetic_feet=dict(all=int((pairs['group'] == 'DM').sum()), coarse_export=int(coarse.sum())),
        alarm_rates={f'{level:.4g}': alarm_rates(control_heights, diabetic_heights, coarse, level, transfer_detectors)
                     for level in [PRIMARY, six_site_level]},
        **calibration_transfer(pairs, scale, null, coarse))

    # Pre-specified contrasts and predictions (records/s5_spec.json), at the primary level.
    control = runs('mda_CG.csv')
    result['prespecified'] = dict(contrasts=contrast_table(control, PRESPECIFIED),
                                  contralateral_size_trend=size_trend(control, *PRESPECIFIED['contralateral_learned']))
    # Pre-specified strata: foot region and registration quality, with false-peak density by region.
    thresholds = {det: threshold(pooled[det], len(controls), PRIMARY) for det in ['d_learned', 'd_adaptive', 'prewhitened', 'pixel_matched']}
    result['prespecified']['regions'] = dict(
        mda=by_stratum(runs('mda_CG_region.csv').replace({'region': REGION_NAMES}), 'region', 'd_learned', 'pixel_fixed'),
        false_peaks=false_peak_density(control_heights, control_labels, pairs, scale,
                                       {**{det: (det, thr) for det, thr in thresholds.items()}, 'pixel_fixed': ('pixel_matched', RULE_DEGC)}))
    # Where the left-right rules' own false alarms fall, with and without the tolerance (post hoc), against the two-foot U-Net
    # at the primary rate.
    result['primary']['false_alarms_by_region'] = false_peak_density(
        control_heights, control_labels, pairs, scale,
        {'pixel_rule_2_2degC': ('pixel_matched', RULE_DEGC), 'tolerant_rule_2_2degC': (f'pixel_tol{TOLERANCE_CM:g}_matched', RULE_DEGC),
         'six_site_rule_2_2degC': ('site_point_matched', RULE_DEGC), 'd_learned': ('d_learned', thresholds['d_learned'])})
    registration = runs('mda_CG_registration.csv')
    result['prespecified']['registration_tertiles'] = by_stratum(registration, 'registration', 'd_learned', 'pixel_fixed')
    result['prespecified']['registration_tertiles_tolerant'] = {
        tertile: dict(d_learned_vs_pixel_tol_best={f'{s:g}cm': difference(g, 'd_learned', 'pixel_tol_best', size=s, depth=HEADLINE['depth']) for s in SIZES},
                      c_learned_vs_site_range_matched=difference(g, 'c_learned', 'site_range_matched', **HEADLINE))
        for tertile, g in registration.groupby('registration')}
    diabetic = runs('mda_DM.csv')
    result['prespecified']['diabetic_backgrounds'] = dict(mda={det: mda_with_interval(diabetic, det, **HEADLINE) for det in
                                                               [*REFERENCES, 'prewhitened', 'pixel_fixed', 'pixel_matched']},
                                                          d_learned_vs_pixel_fixed=difference(diabetic, 'd_learned', 'pixel_fixed', **HEADLINE),
                                                          tolerant_robustness=tolerant_robustness(diabetic))
    # The pre-specified quadrant rule: 2.2 degC on the mean difference over each quadrant of the alarm region.
    result['prespecified']['quadrant_rule'] = dict(control_feet_with_alarm=round(float(fixed['quadrant_any']), 4),
                                                   mda=size_table(runs('mda_CG.csv'), ['quadrant_fixed'])['quadrant_fixed'])
    warming = pd.read_csv(RUNS / 'stress_warming_CG.csv')
    result['prespecified']['warming_false_peaks_per_foot'] = warming.drop(columns='foot').groupby('rise').mean().round(4).to_dict()
    # False peaks per foot over the whole target foot with a hotspot in the contralateral foot only; without it every
    # thresholded detector has 0.5 per foot and the pixel rule at its own threshold 0.69.
    contralateral = pd.read_csv(RUNS / 'stress_contralateral_wholefoot_CG.csv')
    result['prespecified']['contralateral_lesion_false_peaks_per_foot'] = {
        f'{s:g}cm_{a:g}degC': row.round(4).to_dict() for (s, a), row in contralateral.drop(columns=['foot', 'site']).groupby(['size', 'amplitude']).mean().iterrows()}

    # Each seed of the U-Nets alone (records/seed_spec.json): the mixture's gain over the mean single seed.
    seeds = runs('mda_CG_seeds.csv')
    wide = select(seeds, **HEADLINE).pivot_table(index='resample', columns='detector', values='censored')
    result['single_seeds'] = {}
    for ref in REFERENCES:
        mean, variance = ref.split('_')
        singles = [f'{mean}s{k}_{variance}' for k in (1, 2, 3)]
        gain = wide[singles].mean(axis=1) - wide[ref]
        result['single_seeds'][ref] = dict(mixture=shown(wide.loc[-1, ref]), single_seeds=[shown(wide.loc[-1, det]) for det in singles],
                                           mean_single_minus_mixture=dict(difference=round(float(gain.loc[-1]), 4), interval=interval(gain[gain.index >= 0])))

    # The same nets and thresholds at newly drawn hotspot positions (detection.insert --seed 20261005).
    remeasured = runs('mda_CG_seed2.csv')
    result['remeasurement'] = dict(mda={det: mda_with_interval(remeasured, det, **HEADLINE) for det in [*REFERENCES, 'pixel_fixed', 'pixel_matched']},
                                   d_learned_vs_pixel_fixed=difference(remeasured, 'd_learned', 'pixel_fixed', **HEADLINE),
                                   tolerant_robustness=tolerant_robustness(remeasured))
    # Radius-matched reference dr (records/radius_matched_spec.json), at positions drawn with seed 20261006.
    matched = runs('mda_CG_seed3.csv')
    result['radius_matched'] = {f'{s:g}cm_{d:g}mm': dict(dr_minus_d_learned=difference(matched, 'd_learned', 'dr_learned', size=s, depth=d),
                                                         dr_minus_d_adaptive=difference(matched, 'd_adaptive', 'dr_adaptive', size=s, depth=d))
                                for s, d in strata(matched)}

    subject_of = {i: pairs['subject'][i] for i in controls}
    result['sensitivity'] = {name: sensitivity(name, run) for name, run in SENSITIVITY_RUNS.items()}
    for alpha in [0.1, 0.2]:
        result['sensitivity'][f'conformal_alpha_{alpha:g}']['held_out_feet_with_any_false_peak'] = {
            det: conformal_check(control_heights[det], subject_of, alpha, seed=20261007) for det in ['d_learned', 'pixel_matched']}
    controls_null = dict(np.load(RUNS / 'null_maps_controls.npz'))
    controls_rates = mda.alarm_rates(mda.null_peaks(pairs, scale, controls_null), mda.null_peaks(pairs, scale, controls_null, 'DM'), PRIMARY)
    result['sensitivity']['controls_only_training']['alarm_rates_diabetic_feet'] = {
        row.detector: round(row.per_foot, 4) for row in controls_rates[controls_rates.group == 'other'].itertuples() if row.detector in REFERENCES}

    result['held_out_thresholds'] = {f'{PRIMARY:g}': held_out('mda_CG_heldout.csv'), f'{six_site_level:.4g}': held_out('mda_CG_heldout_sitelevel.csv')}

    result['detector'] = detector_summary(six_site_level)

    out.write_text(json.dumps(result, indent=1))
    print('saved', out)


if __name__ == '__main__':
    main(REPO / 'results/detection.json')
