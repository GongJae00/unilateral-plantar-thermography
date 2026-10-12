"""Every mechanism number the paper reports, from the stored runs of mechanism.retention, mechanism.oracle (scored by
detection.mda), mechanism.influence, mechanism.radius_sweep, mechanism.scales, mechanism.kriging and
mechanism.forward_filter (with the template control of records/filter_template_control_spec.json), written to
results/mechanism.json.

The factors of MDA ~ (z* + z_0.9) sigma / (rho h) are medians over control feet and sites at the lattice point nearest
the hotspot centre, with the adaptive map, whose sigma is a temperature and whose z is linear in the residual.

    python -m mechanism.summary
"""

import json

import numpy as np
import pandas as pd
from scipy import stats

from detection.alarms import S5
from detection.summary import runs
from mechanism.forward_filter import TEMPLATE_VARIANTS
from mechanism.influence import RING_CM
from reference.crossfit import EXPERIMENTS
from reference.holes import RADII_CM, REPO

RUNS = EXPERIMENTS / 's5'
PRIMARY = S5['false_alarm']['primary_level']
DEPTH = S5['endpoint']['headline_stratum']['depth_mm']
FACTOR_REFERENCES = ['a', 'b2', 'c', 'd']
INFLUENCE_REFERENCES = ['a', 'c', 'd', 'l', 'r']


def first_order_mda(frame, h, z_star):
    """MDA ~ (z* + z_0.9) sigma / (rho h) per reference, from medians over control feet and sites of the noise sigma and the
    retention rho at each hole radius. The detector takes the largest z over hole radii, so the radius with the smallest
    sigma / rho sets the limit; z* already includes the maximum over radii."""
    medians = frame.groupby(['mean', 'radius'])[['sigma_degC', 'rho']].median()
    ratio = (medians.sigma_degC / medians.rho).unstack('radius')
    return {m: dict(mda=(z_star[m] + stats.norm.ppf(0.9)) * float(ratio.loc[m].min()) / h, best_radius=float(ratio.loc[m].idxmin()))
            for m in ratio.index}


def noise_and_retention_frame(influence, leak):
    """Per foot, site, radius and reference: the retention predicted by the influence map (1 - leak) and the measured noise."""
    keys = ['foot', 'site', 'radius', 'mean']
    sigma = pd.concat([pd.read_csv(RUNS / 'retention_CG.csv').query("mean in ['a', 'c', 'd']"),
                       pd.read_csv(RUNS / 'retention_lr_CG.csv').query("mean in ['l', 'r']")]).drop_duplicates(keys)
    return influence.merge(sigma[keys + ['sigma_degC']], on=keys).assign(rho=lambda f: 1 - f[leak])


def adaptive_thresholds():
    """z* of each reference with the adaptive map at the primary level; l and r come from the remeasurement run."""
    spread = pd.concat([pd.read_csv(RUNS / 'mda_CG_null_spread.csv'), pd.read_csv(RUNS / 'mda_CG_seed2_null_spread.csv')])
    spread = spread[spread.level == PRIMARY].drop_duplicates('detector').set_index('detector').threshold
    return {m: float(spread[f'{m}_adaptive']) for m in INFLUENCE_REFERENCES}


def point_mda(name):
    frame = pd.read_csv(RUNS / name)
    frame = frame[(frame.level == PRIMARY) & (frame['resample'] == -1) & (frame.depth == DEPTH)]
    return frame.set_index(['detector', 'size']).mda


def factors(retention, z_star, measured, oracle, size):
    """Medians of rho, sigma and h at the hole radius where sigma / rho is smallest, which sets the limit because the
    detector takes the largest z over radii; the first-order MDA (z* + z_0.9) sigma / (rho h) they give; the measured
    MDA; and the MDA without absorption (leak-free oracle)."""
    medians = retention[retention['size'] == size].groupby(['mean', 'radius'])[['retention', 'sigma_degC', 'h_at']].median()
    out = {}
    for m in FACTOR_REFERENCES:
        per_radius = medians.loc[m]
        radius = (per_radius.sigma_degC / per_radius.retention).idxmin()
        rho, sigma, h = per_radius.loc[radius]
        first_order = (z_star[m] + stats.norm.ppf(0.9)) * sigma / (rho * h)
        actual = measured[f'{m}_adaptive', size]
        out[m] = dict(best_radius=float(radius), rho=round(float(rho), 4), sigma_degC=round(float(sigma), 4), z_star=round(float(z_star[m]), 4),
                      h=round(float(h), 4), first_order_mda=round(float(first_order), 4), measured_mda=round(float(actual), 4),
                      oracle_mda=round(float(oracle[f'{m}_adaptive', size]), 4))
    return out


def influence_summary():
    """Influence maps (mechanism.influence): weight sums, how well the linearised absorbed fraction sum_j w_j h_j matches
    the measured absorbed fraction of the same foot, site, size and radius, and the median radial profile of the weights."""
    frame = pd.read_csv(RUNS / 'influence_CG.csv')
    rings = np.load(RUNS / 'influence_CG_rings.npy')
    measured = pd.concat([pd.read_csv(RUNS / 'retention_CG.csv'), pd.read_csv(RUNS / 'retention_lr_CG.csv').query("mean in ['l', 'r']")])
    measured = measured.drop_duplicates(['foot', 'site', 'size', 'radius', 'mean'])
    long = frame.melt(id_vars=['foot', 'site', 'radius', 'mean'], value_vars=[f'leak_{s}cm' for s in S5['hotspots']['source_diameter_cm']],
                      var_name='size', value_name='linearised')
    long['size'] = long['size'].str.extract(r'(\d)').astype(int)
    joined = long.merge(measured[['foot', 'site', 'size', 'radius', 'mean', 'retention']], on=['foot', 'site', 'size', 'radius', 'mean'])
    out = {}
    for m, g in joined.groupby('mean'):
        k = (frame['mean'] == m).to_numpy()
        out[m] = dict(weight_sum=round(float(frame[frame['mean'] == m].weight_sum.mean()), 4),
                      linearised_vs_measured_r=round(float(np.corrcoef(g.linearised, 1 - g.retention)[0, 1]), 4),
                      linearised_vs_measured_median_abs=round(float(np.median(np.abs(g.linearised - (1 - g.retention)))), 4),
                      ring_profile={f'{r:g}': dict(zip([f'{e:g}' for e in RING_CM], np.round(np.median(rings[k & (frame.radius == r).to_numpy()], 0), 4).tolist()))
                                    for r in RADII_CM})
    return out


def kriging_summary():
    """Kriging (mechanism.kriging) against the U-Nets at the same control feet, sites, lattice points and holes: the
    absorbed fraction (kriging weights, the U-Nets' influence maps and their measured retention), the radial profile of
    the weights, the noise of the hotspot-free residual (SD over feet per site and radius, the same estimator for both),
    the first-order ratio sigma / rho at each one's best radius, and the Gaussian bound of the joint test against
    predict-then-subtract. Kriging with both feet is compared with the two-foot U-Net d, with one foot with c."""
    kriging = pd.read_csv(RUNS / 'kriging_CG.csv')
    rings_kriging = np.load(RUNS / 'kriging_CG_rings.npy')
    influence = pd.read_csv(RUNS / 'influence_CG.csv')
    rings_unet = np.load(RUNS / 'influence_CG_rings.npy')
    retention = pd.read_csv(RUNS / 'retention_CG.csv')
    null = dict(np.load(RUNS / 'null_maps.npz'))
    unet = pd.DataFrame(dict(foot=null['foot'], row=null['row'], col=null['col'], radius=null['radius'],
                             **{f'residual_{m}': null['target'] - null[f'{m}_mean'].mean(1) for m in ['c', 'd']}))
    sizes = S5['hotspots']['source_diameter_cm']
    out = {}
    for net, both_feet in [('d', True), ('c', False)]:
        k_rows = (kriging.both_feet == both_feet).to_numpy()
        u_rows = (influence['mean'] == net).to_numpy()
        krig = kriging[k_rows].merge(unet, on=['foot', 'row', 'col', 'radius'])
        joined = kriging[k_rows].merge(influence[u_rows], on=['foot', 'site', 'radius'])
        measured = retention[retention['mean'] == net]
        noise = krig.groupby(['radius', 'site']).agg(kriging=('residual', 'std'), unet=(f'residual_{net}', 'std')).groupby('radius').median()
        entry = dict(noise={f'{r:g}': row.round(4).to_dict() for r, row in noise.iterrows()}, absorbed={}, sigma_over_rho={}, joint_bound={})
        for size in sizes:
            per_radius = {}
            for radius, g in joined.groupby('radius'):
                rho_unet = measured[(measured['size'] == size) & (measured.radius == radius)].retention.median()
                rho_kriging = 1 - g[f'absorbed_{size}cm'].median()
                # Absorbed fractions keep five decimals: the text reports them as whole percentages, and a value stored
                # at four decimals can round the wrong way twice (0.71495 -> 0.7150 -> 72 %).
                per_radius[f'{radius:g}'] = dict(kriging=round(float(1 - rho_kriging), 5), unet_influence=round(float(g[f'leak_{size}cm'].median()), 5),
                                                 unet_measured=round(float(1 - rho_unet), 5),
                                                 sigma_over_rho=dict(kriging=round(float(noise.kriging[radius] / rho_kriging), 4),
                                                                     unet=round(float(noise.unet[radius] / rho_unet), 4)))
            entry['absorbed'][f'{size}cm'] = per_radius
            best = {kind: min(v['sigma_over_rho'][kind] for v in per_radius.values()) for kind in ['kriging', 'unet']}
            entry['sigma_over_rho'][f'{size}cm'] = dict(**best, kriging_over_unet=round(best['kriging'] / best['unet'], 4))
            # Each test at its best hole radius, per foot and site.
            per_foot = kriging[k_rows].groupby(['foot', 'site']).agg(predict_subtract=(f'dprime_subtract_{size}cm', 'max'), joint=(f'dprime_joint_{size}cm', 'max'))
            entry['joint_bound'][f'{size}cm'] = dict(median_predict_subtract=round(float(per_foot.predict_subtract.median()), 4),
                                                     median_joint=round(float(per_foot.joint.median()), 4),
                                                     median_ratio=round(float((per_foot.joint / per_foot.predict_subtract).median()), 4))
        entry['ring_profile'] = {f'{radius:g}': dict(kriging=np.median(rings_kriging[k_rows & (kriging.radius == radius).to_numpy()], 0).round(4).tolist(),
                                                     unet=np.median(rings_unet[u_rows & (influence.radius == radius).to_numpy()], 0).round(4).tolist())
                                 for radius in RADII_CM}
        out[net] = entry
    out['models'] = json.loads((RUNS / 'kriging_models.json').read_text())['models']
    return out


def forward_filter_summary(reference, insertion='linear'):
    """MDA of the pointwise detector and the forward-model filter (mechanism.forward_filter) under the same insertions,
    linear-response or real, per inserted shape, at the primary level and at the six-site rule's rate. With real insertion
    (records/forward_filter_real_spec.json) also the gain pointwise / filter, and the pointwise statistic and the filter
    minus the tolerant rule at its best tolerance, paired by resample: detection.mda drew the same subjects for
    s5/mda_CG_filterdraws*.csv."""
    table = pd.read_csv(RUNS / (f'forward_filter_{reference}_CG.csv' if insertion == 'linear' else f'forward_filter_{reference}_real_CG.csv'),
                        dtype={'source': str})
    amplitudes = S5['hotspots']['amplitude_degC']
    table['censored'] = table.mda.clip(min(amplitudes), max(amplitudes))
    if insertion == 'real':
        tolerant = {level: runs('mda_CG_filterdraws.csv' if level == PRIMARY else 'mda_CG_filterdraws_sitelevel.csv', level)
                    .query('detector == "pixel_tol_best"') for level in table.level.unique()}
    out = {}
    for (level, source, depth), g in table.groupby(['level', 'source', 'depth']):
        wide = g.pivot_table(index='resample', columns='detector', values='censored')
        boot = wide[wide.index >= 0]
        name = f'{float(source):g}cm_{depth:g}mm' if source[0].isdigit() else f'{source}_{depth:g}mm'
        entry = out.setdefault(f'{level:.4g}', {})[name] = dict(
            **{det: dict(mda=round(float(wide.loc[-1, det]), 4), interval=np.percentile(boot[det], [2.5, 97.5]).round(4).tolist())
               for det in ['pointwise', 'filter']},
            filter_minus_pointwise=dict(difference=round(float(wide.loc[-1, 'filter'] - wide.loc[-1, 'pointwise']), 4),
                                        interval=np.percentile(boot['filter'] - boot['pointwise'], [2.5, 97.5]).round(4).tolist()))
        if insertion == 'real':
            gain = wide['pointwise'] / wide['filter']
            rule = tolerant[level]
            rule = rule[(rule['size'] == float(source)) & (rule.depth == depth)].set_index('resample').censored
            entry['gain'] = dict(ratio=round(float(gain.loc[-1]), 4), interval=np.percentile(gain[gain.index >= 0], [2.5, 97.5]).round(4).tolist())
            for det in ['pointwise', 'filter']:
                minus_rule = wide[det] - rule
                entry[f'{det}_minus_tolerant'] = dict(difference=round(float(minus_rule.loc[-1]), 4),
                                                      interval=np.percentile(minus_rule[minus_rule.index >= 0], [2.5, 97.5]).round(4).tolist())
    full = table[table['resample'] == -1].drop_duplicates(['level', 'detector']).set_index(['detector', 'level']).threshold
    levels = sorted(table.level.unique())
    out['threshold_ratio_strict_to_primary'] = {det: round(float(full[det, levels[0]] / full[det, levels[1]]), 4) for det in ['pointwise', 'filter']}
    return out


def template_control_summary(reference):
    """The filter template control (records/filter_template_control_spec.json), with real insertion on the same
    resamples: each template bank's filter MDA and its difference from the pointwise statistic's, and the paired
    differences positive minus forward (what the template's opposite-sign entries add) and direct minus positive (what
    weighting the holes on the source by their absorption-reduced rise adds). Each bank's MDA minus the tolerant rule's
    at its best tolerance, on the same resamples (s5/mda_CG_filterdraws*.csv), was added after the control's results and
    is not in its record."""
    banks = []
    for template in TEMPLATE_VARIANTS:
        table = pd.read_csv(RUNS / (f'forward_filter_{reference}_real' + ('' if template == 'forward' else f'_{template}') + '_CG.csv'),
                            dtype={'source': str})
        detectors = ['pointwise', 'filter'] if template == 'forward' else ['filter']
        banks.append(table[table.detector.isin(detectors)].replace({'detector': {'filter': template}}))
    table = pd.concat(banks)
    amplitudes = S5['hotspots']['amplitude_degC']
    table['censored'] = table.mda.clip(min(amplitudes), max(amplitudes))
    tolerant = {level: runs('mda_CG_filterdraws.csv' if level == PRIMARY else 'mda_CG_filterdraws_sitelevel.csv', level)
                .query('detector == "pixel_tol_best"') for level in table.level.unique()}
    out = {}
    for (level, source, depth), g in table.groupby(['level', 'source', 'depth']):
        wide = g.pivot_table(index='resample', columns='detector', values='censored')
        rule = tolerant[level]
        wide['tolerant'] = rule[(rule['size'] == float(source)) & (rule.depth == depth)].set_index('resample').censored
        boot = wide[wide.index >= 0]

        def paired(minuend, subtrahend):
            return dict(difference=round(float(wide.loc[-1, minuend] - wide.loc[-1, subtrahend]), 4),
                        interval=np.percentile(boot[minuend] - boot[subtrahend], [2.5, 97.5]).round(4).tolist())

        out.setdefault(f'{level:.4g}', {})[f'{float(source):g}cm_{depth:g}mm'] = dict(
            **{template: dict(mda=round(float(wide.loc[-1, template]), 4), minus_pointwise=paired(template, 'pointwise'),
                              minus_tolerant=paired(template, 'tolerant'))
               for template in TEMPLATE_VARIANTS},
            positive_minus_forward=paired('positive', 'forward'),
            direct_minus_positive=paired('direct', 'positive'))
    return out


def main(out):
    spread = pd.read_csv(RUNS / 'mda_CG_null_spread.csv')
    z_star = {m: spread[(spread.detector == f'{m}_adaptive') & (spread.level == PRIMARY)].threshold.iloc[0] for m in FACTOR_REFERENCES}
    retention = pd.read_csv(RUNS / 'retention_CG.csv')
    measured, oracle = point_mda('mda_CG.csv'), point_mda('mda_oracle_CG.csv')
    sizes = sorted(retention['size'].unique())

    result = dict(
        factors={f'{size}cm': factors(retention, z_star, measured, oracle, size) for size in sizes},
        oracle={det: {f'{s}cm': dict(actual=round(float(measured[det, s]), 4), oracle=round(float(oracle[det, s]), 4),
                                     absorption_cost=round(float(1 - oracle[det, s] / measured[det, s]), 4)) for s in sizes}
                for det in ['d_adaptive', 'd_learned']},
        influence=influence_summary(),
    )

    # Hole radii from 1 to 4 cm (mechanism.radius_sweep): how much the best sigma / rho over all radii improves on the
    # best over the three radii the detector uses.
    sweep = pd.read_csv(RUNS / 'radius_sweep_CG.csv', keep_default_na=False, na_values={'residual': [''], 'retention': [''], 'size': ['']})
    sigma = sweep[sweep.kind == 'null'].groupby('radius').residual.std()
    rho = sweep[sweep.kind == 'hotspot'].groupby(['size', 'radius']).retention.median().unstack('size')
    result['radius_sweep'] = {f'{size:g}cm': dict(best_radius=float((sigma / rho[size]).idxmin()),
                                                  gain_over_radii_in_use=round(float(1 - (sigma / rho[size]).min() / (sigma / rho[size])[rho.index.isin(RADII_CM)].min()), 4))
                              for size in rho.columns}

    # Retention and noise of the leak-robust (r) and linear (l) variants beside the two-foot U-Net, and their measured MDA,
    # run at the first new set of hotspot positions (mda_CG_seed2).
    variants = pd.read_csv(RUNS / 'retention_lr_CG.csv')
    g = variants[(variants['size'] == 1) & (variants.radius == 1.5)].groupby('mean')[['retention', 'sigma_degC']].median()
    result['variants'] = {m: dict(rho=round(float(g.retention[m]), 4), sigma_degC=round(float(g.sigma_degC[m]), 4)) for m in ['d', 'l', 'r']}
    remeasured = pd.read_csv(RUNS / 'mda_CG_seed2.csv')
    remeasured = remeasured[(remeasured.level == PRIMARY) & (remeasured.depth == DEPTH)].copy()
    remeasured['censored'] = remeasured.mda.clip(min(S5['hotspots']['amplitude_degC']), max(S5['hotspots']['amplitude_degC']))
    result['variants_mda'] = {}
    for size in sizes:
        g = remeasured[remeasured['size'] == size]
        point = g[g['resample'] == -1].set_index('detector').censored
        boot = g[g['resample'] >= 0].pivot_table(index='resample', columns='detector', values='censored')
        entry = {det: round(float(point[det]), 4) for det in ['d_learned', 'd_adaptive', 'r_learned', 'r_adaptive', 'l_learned', 'l_adaptive']}
        for variance in ['learned', 'adaptive']:
            diff = boot[f'r_{variance}'] - boot[f'd_{variance}']
            entry[f'r_minus_d_{variance}'] = dict(difference=round(float(point[f'r_{variance}'] - point[f'd_{variance}']), 4),
                                                  interval=[round(float(np.percentile(diff, q)), 4) for q in (2.5, 97.5)])
        result['variants_mda'][f'{size}cm'] = entry

    budget = pd.read_csv(EXPERIMENTS / 's4/scales.csv')
    budget = budget[(budget.band == -1) & (budget.group == 'CG')].drop(columns=['foot', 'subject', 'group', 'band']).dropna(axis=1, how='all').mean()
    result['variance_budget_controls'] = {k: round(float(v / budget['total']), 4) for k, v in budget.items() if k != 'total'}
    result['kriging'] = kriging_summary()
    result['forward_filter'] = {reference: forward_filter_summary(reference) for reference in ['d', 'c']}
    result['forward_filter_real'] = {reference: forward_filter_summary(reference, 'real') for reference in ['d', 'c']}
    result['filter_template_control'] = {reference: template_control_summary(reference) for reference in ['d', 'c']}

    out.write_text(json.dumps(result, indent=1))
    print('saved', out)


if __name__ == '__main__':
    main(REPO / 'results/mechanism.json')
