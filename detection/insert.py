"""Insertion: synthetic hotspots in hotspot-free feet, and each detector's statistic around them.

For every evaluated foot, anatomical site and source size x depth (records/s5_spec.json), a unit
hotspot shape h is placed at the jittered site on the target foot only. At amplitude A the target
becomes temp + A h. The statistic of a detector is its maximum inside the detection zone: alarm-region
lattice points (pixels, for the pixel rules; clinical sites, for the six-site rule) inside the hotspot's half-maximum
contour, which for a radial hotspot is the disc of half its surface FWHM. The single-foot rules alarm on the whole foot,
so their statistic is the foot's own value, wherever the hotspot is.

Every reference is rerun at every amplitude. The biharmonic system depends only on the hole, so all
amplitudes of all hotspots that use a hole are solved as channels of one system (its output is clipped
to the known range, so a linear shortcut would not be exact). Amplitude 0 is the hotspot-free map
itself and gives each zone's chance detection rate.
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from data.inaoe import load
from detection import hotspots as H
from detection.alarms import (EROSION_PX, S5, SITE_SPOTS_CM, TOLERANCES_CM, alarm_region, fit_prewhitened, matched_filter_maps,
                              offset_removed_difference, quadrants, single_foot_statistics, site_spots, tolerant_difference)
from detection.zmap import (cells_in, centre_table, contralateral_gradient, fit_null, with_radius_matched, with_single_seeds,
                            zscore)
from reference.crossfit import EXPERIMENTS, SEEDS
from reference.holes import holes
from reference.nonlearned import nonlearned_at
from reference.unet import NETS, load_nets, unet_at

HS = S5['hotspots']
# Spec sensitivity analyses recorded alongside the primary statistic: alarm regions eroded further (column suffix
# @e<px>; the hotspots and their zones stay those of the primary region) and two-sided alarms on |z| (suffix @abs).
SENSITIVITY_EROSION = S5['erosion_grid_px']['sensitivity']
# Where the hotspot goes: (target foot, registered contralateral). The last two are spec stress tests.
MODES = {'target': (1, 0), 'contralateral': (0, 1), 'bilateral': (1, 1)}


def site_centre(site, region, row_cm, col_cm, rng):
    """Site position on the grid, jittered uniformly within site_jitter_cm, redrawn until inside the alarm region."""
    row_frac, col_frac = HS['sites'][site]
    while True:
        r, theta = HS['site_jitter_cm'] * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
        centre = np.round([row_frac * region.shape[0] + r * np.cos(theta) / row_cm,
                           col_frac * region.shape[1] + r * np.sin(theta) / col_cm]).astype(int)
        if region[tuple(centre)]:
            return centre


def hotspot_profiles(sizes, depths, test_shapes=()):
    """{(size, depth): ({layer: radial profile}, stretch along the foot)} for every stratum; a source size is a Gaussian
    source FWHM in cm or the name of one of detection.hotspots.TEST_SHAPES."""
    profiles = {}
    for size in [*sizes, *test_shapes]:
        spec = H.TEST_SHAPES[size] if size in H.TEST_SHAPES else dict(source_fwhm_cm=size)
        for depth in depths:
            shapes = {layer: H.surface_profile(spec['source_fwhm_cm'], depth, layer, ring_radius_cm=spec.get('ring_radius_cm'))
                      for layer in set(HS['site_layers'].values())}
            profiles[size, depth] = (shapes, spec.get('stretch', 1.0))
    return profiles


def foot_geometry(i, mask, ref_mask, lattice_rows, row_cm, col_cm, profiles, seed):
    """Every hotspot of one foot: site centre, unit shape h, and its detection zone (lattice rows and pixels)."""
    region = alarm_region(mask, ref_mask, EROSION_PX)
    on_region = region[lattice_rows[:, 0].astype(int), lattice_rows[:, 1].astype(int)]
    insertions = []
    for s, site in enumerate(HS['sites']):
        centre = site_centre(site, region, row_cm, col_cm, np.random.default_rng([seed, i, s]))
        layer = HS['site_layers'][site]
        for (size, depth), (shapes, stretch) in profiles.items():
            h = H.insert(np.zeros(mask.shape), centre, 1.0, shapes[layer], row_cm, col_cm, stretch) * mask
            # The detection zone is the hotspot's half-maximum contour.
            within = h >= 0.5
            near = within[lattice_rows[:, 0].astype(int), lattice_rows[:, 1].astype(int)]
            insertions.append(dict(site=site, size=size, depth=depth, centre=centre, h=h,
                                   zone=np.where(near & on_region)[0], zone_pixels=region & within))
    return insertions


def site_rule(shifted, zone_pixels, spots):
    """The six-site rule's statistic for one hotspot: the largest spot mean of the difference over the clinical sites
    inside the hotspot's detection zone; a hotspot with no site in its zone cannot be detected."""
    return max((shifted[spot].mean() for centre, spot in spots.values() if zone_pixels[centre]), default=-np.inf)


def rule_statistics(temp, ref_temp, ref_mask, zones, h, amplitude, mode, scale_i):
    """Statistics of the registration-tolerant rule (every tolerance of the sweep) and of the single-foot rules for one
    hotspot of shape h at one amplitude. `zones` maps a column suffix ('' for the primary alarm region, '@e<px>' for an
    eroded one) to that region and the hotspot's detection pixels inside it."""
    on_target, on_reference = MODES[mode]
    target_temp, contralateral_temp = temp + on_target * amplitude * h, ref_temp + on_reference * amplitude * h * ref_mask
    tolerant = {t: tolerant_difference(target_temp, contralateral_temp, ref_mask, t, *scale_i) for t in TOLERANCES_CM}
    out = {}
    for suffix, (region, zone_pixels) in zones.items():
        out.update({f'pixel_tol{t:g}_max{suffix}': image[zone_pixels].max(initial=-np.inf) for t, image in tolerant.items()})
        out.update({name + suffix: value for name, value in single_foot_statistics(target_temp, region, *scale_i).items()})
    return out


def foot_insertions(args):
    """Hotspot geometry and non-learned predictions at every amplitude for one foot (CPU)."""
    i, temp, mask, ref_temp, ref_mask, lattice_rows, row_cm, col_cm, profiles, amplitudes, seed, mode = args
    on_target, on_reference = MODES[mode]
    insertions = foot_geometry(i, mask, ref_mask, lattice_rows, row_cm, col_cm, profiles, seed)

    # One solve per hole: every amplitude of every hotspot whose zone uses that hole is a channel.
    users = {}
    for k, ins in enumerate(insertions):
        for j in ins['zone']:
            users.setdefault(j, []).append(k)
    predicted = {}
    for j, ks in users.items():
        centre = tuple(lattice_rows[j, :2].astype(int))
        hole = holes(mask, [centre], lattice_rows[j, 2], row_cm, col_cm)[0]
        stack = np.stack([temp + on_target * a * insertions[k]['h'] for k in ks for a in amplitudes])
        ref_stack = np.stack([ref_temp + on_reference * a * insertions[k]['h'] * ref_mask for k in ks for a in amplitudes])
        abc = np.array(nonlearned_at(stack, mask, ref_stack, ref_mask, hole, centre)).reshape(3, len(ks), len(amplitudes))
        for n_k, k in enumerate(ks):
            predicted[k, j] = abc[:, n_k]
    for k, ins in enumerate(insertions):
        ins['nonlearned'] = np.stack([predicted[k, j] for j in ins['zone']], 2)  # (reference, amplitude, zone point)
    return i, insertions


def main(null_path, nets_dir, likelihood, group, out, device, seed, limit, mode, sizes, depths, references, test_shapes=(),
         single_seeds=False):
    data, scale = load()
    null = dict(np.load(null_path))
    null = with_radius_matched(null, null['radius'])
    if single_seeds:
        null = with_single_seeds(null)
    foot = null['foot']
    at_all = centre_table(data, scale, null)
    fit = fit_null(null['target'], null, at_all, null['group'][foot] == 'CG')
    points = {i: np.unique(np.stack([null['row'][foot == i], null['col'][foot == i]], 1), axis=0) for i in np.unique(foot)}
    spectra, prewhitened_sd, _ = fit_prewhitened(data, scale, null['fold'], points, EROSION_PX)
    print('null fitted', flush=True)

    sizes = sizes if sizes is not None else ([] if test_shapes else HS['source_diameter_cm'])
    profiles = hotspot_profiles(sizes, depths or HS['depth_mm'], test_shapes)
    amplitudes = np.array([0.0] + HS['amplitude_degC'])

    parts = Path(out).with_suffix('.parts')
    parts.mkdir(exist_ok=True)
    feet = np.where(data['group'] == group)[0][:limit]
    feet = feet[np.argsort(null['fold'][feet], kind='stable')]
    feet = np.array([i for i in feet if not (parts / f'foot{i}.csv').exists()], dtype=int)
    rows_of = {i: np.where(foot == i)[0] for i in feet}
    jobs = [(i, data['temp'][i], data['mask'][i], data['ref_temp'][i], data['ref_mask'][i],
             np.stack([null['row'][rows_of[i]], null['col'][rows_of[i]], null['radius'][rows_of[i]]], 1),
             scale[i, 0], scale[i, 1], profiles, amplitudes[1:], seed, mode) for i in feet]
    nets_by_fold = {}
    with Pool(12) as pool:
        for n_done, (i, insertions) in enumerate(pool.imap(foot_insertions, jobs)):
            fo = null['fold'][i]
            if fo not in nets_by_fold:
                nets_by_fold = {fo: load_nets(nets_dir, fo, SEEDS, likelihood, device, references)}
            nets = nets_by_fold[fo]
            temp, mask, ref_temp, ref_mask = data['temp'][i], data['mask'][i], data['ref_temp'][i], data['ref_mask'][i]
            region = alarm_region(mask, ref_mask, EROSION_PX)
            eroded = {e: alarm_region(mask, ref_mask, e) for e in SENSITIVITY_EROSION}
            quadrant = quadrants(region)
            spots = {name: site_spots(region, *scale[i], spot_cm) for name, spot_cm in SITE_SPOTS_CM.items()}
            difference = temp - ref_temp
            prewhitened_null = matched_filter_maps(offset_removed_difference(temp, ref_temp, region), spectra[fo], *scale[i])
            records = []
            for ins in insertions:
                k = rows_of[i][ins['zone']]
                centres = np.stack([null['row'][k], null['col'][k]], 1)
                zone_holes = holes(mask, centres, null['radius'][k], *scale[i])
                at = {key: v[k] for key, v in at_all.items()}
                on_target, on_reference = MODES[mode]
                h_reference = ins['h'] * ref_mask
                stacked = np.concatenate([np.broadcast_to(temp + on_target * a * ins['h'], zone_holes.shape) for a in amplitudes[1:]]).astype(np.float32)
                ref_stacked = np.concatenate([np.broadcast_to(ref_temp + on_reference * a * h_reference, zone_holes.shape)
                                              for a in amplitudes[1:]]).astype(np.float32)
                learned = {v: [np.stack(unet_at(net, stacked, mask, ref_stacked, ref_mask, np.tile(zone_holes, (len(amplitudes) - 1, 1, 1)),
                                                np.tile(centres, (len(amplitudes) - 1, 1)), NETS[v]['both_feet'], device)).reshape(3, len(amplitudes) - 1, len(k))
                               for net in nets[v]] for v in nets}
                q = quadrant[tuple(ins['centre'])]
                zr, zc = np.unique(centres, axis=0).T
                h_difference = on_target * ins['h'] - on_reference * h_reference
                prewhitened_h = matched_filter_maps(offset_removed_difference(h_difference, np.zeros_like(h_difference), region),
                                                      spectra[fo], *scale[i])[:, zr, zc]
                h_at = ins['h'][centres[:, 0], centres[:, 1]]
                for n_a, amp in enumerate(amplitudes):
                    pred = {m: null[m][k] if amp == 0 else ins['nonlearned'][c, n_a - 1] for c, m in enumerate(['a', 'b1', 'b2'])}
                    for v in nets:
                        for idx, quantity in enumerate(['mean', 'var', 'df']):
                            pred[f'{v}_{quantity}'] = (null[f'{v}_{quantity}'][k] if amp == 0 else
                                                       np.stack([per_net[idx, n_a - 1] for per_net in learned[v]], 1))
                    pred = with_radius_matched(pred, null['radius'][k])
                    if single_seeds:
                        pred = with_single_seeds(pred)
                    target = null['target'][k] + on_target * amp * h_at
                    if on_reference and amp > 0:
                        # A hotspot in the contralateral foot also steepens its gradient, which the adaptive map reads.
                        at = {**at, 'grad': contralateral_gradient({'ref_temp': {i: ref_temp + amp * h_reference}, 'ref_mask': {i: ref_mask}},
                                                                   scale[:, 0], scale[:, 1], np.full(len(k), i), centres[:, 0], centres[:, 1])}
                    record = dict(foot=i, subject=data['subject'][i], fold=fo, site=ins['site'], size=ins['size'], depth=ins['depth'],
                                  amplitude=amp, centre_row=ins['centre'][0], centre_col=ins['centre'][1], zone=len(k))
                    for cell in cells_in(pred):
                        z = zscore(fit, cell, target, pred, at)
                        name = '_'.join(cell)
                        record[name], record[name + '@abs'] = z.max(), np.abs(z).max()
                        for e, inside in eroded.items():
                            record[f'{name}@e{e}'] = z[inside[centres[:, 0], centres[:, 1]]].max(initial=-np.inf)
                    shifted = difference + amp * h_difference
                    record['pixel_max'] = shifted[ins['zone_pixels']].max()
                    record['pixel_max@abs'] = np.abs(shifted[ins['zone_pixels']]).max()
                    record['quadrant_mean'] = shifted[quadrant == q].mean()
                    record['quadrant_mean@abs'] = np.abs(record['quadrant_mean'])
                    for name, foot_spots in spots.items():
                        record[f'{name}_max'] = site_rule(shifted, ins['zone_pixels'], foot_spots)
                    zones = {'': (region, ins['zone_pixels']),
                             **{f'@e{e}': (inside, ins['zone_pixels'] & inside) for e, inside in eroded.items()}}
                    record.update(rule_statistics(temp, ref_temp, ref_mask, zones, ins['h'], amp, mode, scale[i]))
                    prewhitened = (prewhitened_null[:, zr, zc] + amp * prewhitened_h) / prewhitened_sd[fo][:, None]
                    record['prewhitened'], record['prewhitened@abs'] = prewhitened.max(), np.abs(prewhitened).max()
                    for e, inside in eroded.items():
                        record[f'pixel_max@e{e}'] = shifted[ins['zone_pixels'] & inside].max(initial=-np.inf)
                        record[f'prewhitened@e{e}'] = prewhitened[:, inside[zr, zc]].max(initial=-np.inf)
                    records.append(record)
            pd.DataFrame(records).to_csv(parts / f'foot{i}.csv', index=False)
            print(f'foot {n_done + 1}/{len(feet)}', flush=True)
    merged = pd.concat([pd.read_csv(f) for f in sorted(parts.glob('foot*.csv'))])
    merged.to_csv(out, index=False)
    print('saved', out, len(merged))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--null', default=EXPERIMENTS / 's5/null_maps.npz')
    parser.add_argument('--nets-dir', default=EXPERIMENTS / 'stage1/nets_student_t')
    parser.add_argument('--likelihood', default='student_t')
    parser.add_argument('--group', default='CG')
    parser.add_argument('--out', default=EXPERIMENTS / 's5/insertions_CG.csv')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=20261004)
    parser.add_argument('--limit', type=int, default=None, help='first n feet only (smoke test)')
    parser.add_argument('--mode', default='target', choices=list(MODES))
    parser.add_argument('--sizes', type=float, nargs='*', default=None, help='source diameters (cm); default all in the spec')
    parser.add_argument('--depths', type=float, nargs='*', default=None, help='depths (mm); default all in the spec')
    parser.add_argument('--references', nargs='*', default=['c', 'd'], help='learned references to run (reference.unet.NETS)')
    parser.add_argument('--test-shapes', nargs='*', default=[], choices=list(H.TEST_SHAPES), help='shapes of detection.hotspots.TEST_SHAPES only')
    parser.add_argument('--single-seeds', action='store_true', help='also each seed of c and d alone (records/seed_spec.json)')
    args = parser.parse_args()
    main(args.null, args.nets_dir, args.likelihood, args.group, args.out, args.device, args.seed, args.limit,
         args.mode, args.sizes, args.depths, args.references, args.test_shapes, args.single_seeds)
