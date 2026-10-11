"""Stress tests on hotspot-free control feet: false peaks over the whole target foot when an input changes
(records/s5_spec.json, stress_tests).

whole_foot_warming: a uniform rise of the target foot. The offset-removed and biharmonic references are unchanged by
it, so only the U-Nets are rerun; they see the rise as a target-minus-contralateral offset.
contralateral_lesion: a hotspot in the registered contralateral foot only, at a site of the target's site frame.
Every reference that reads the contralateral foot is recomputed, and so are the adaptive map's contralateral
gradient, the matched filter and the pixel rules.

False peaks are counted over the whole alarm region against the hotspot-free thresholds at the primary level.

    python -m detection.stress --test warming
    python -m detection.stress --test contralateral
"""

import argparse

import numpy as np
import pandas as pd

from data.inaoe import load
from detection import hotspots as H
from detection import mda
from detection.alarms import (EROSION_PX, RULE_DEGC, alarm_region, fit_prewhitened, lattice_peaks, matched_filter_maps,
                              offset_removed_difference, pixel_peaks, threshold)
from detection.insert import HS, site_centre
from detection.zmap import cells_in, centre_table, contralateral_gradient, fit_null, zscore
from reference.crossfit import EXPERIMENTS, SEEDS
from reference.holes import holes
from reference.nonlearned import nonlearned_at
from reference.unet import NETS, load_nets, unet_at

RISES = [0.5, 1.0, 2.0]          # records/s5_spec.json, stress_tests.whole_foot_warming
LESION_SIZES = [1, 3]            # source FWHM, cm; depth and amplitudes of the contralateral lesion below
LESION_DEPTH = 3.0
LESION_AMPLITUDES = [2.0, 4.0]


def peaks_above(fit, cells, thresholds, target, pred, at, rows, cols, region, scale_i):
    """False peaks per lattice cell over the alarm region."""
    counts = {}
    for cell in cells:
        z = pd.DataFrame(dict(row=rows, col=cols, z=zscore(fit, cell, target, pred, at)))
        top = z.groupby(['row', 'col']).z.max().reset_index()
        top = top[region[top.row, top.col]]
        peaks = lattice_peaks(top.row.to_numpy(), top.col.to_numpy(), top.z.to_numpy(), *scale_i)
        counts['_'.join(cell)] = (peaks >= thresholds['_'.join(cell)]).sum()
    return counts


def learned_predictions(nets, temp, mask, ref_temp, ref_mask, foot_holes, centres, device):
    pred = {}
    for v in nets:
        per_net = [np.stack(unet_at(net, temp.astype(np.float32), mask, ref_temp.astype(np.float32), ref_mask, foot_holes, centres,
                                    NETS[v]['both_feet'], device)) for net in nets[v]]
        for n_q, quantity in enumerate(['mean', 'var', 'df']):
            pred[f'{v}_{quantity}'] = np.stack([o[n_q] for o in per_net], 1)
    return pred


def main(test, null_path, nets_dir, out, device, seed, limit=None):
    pairs, scale = load()
    null = dict(np.load(null_path))
    foot = null['foot']
    at_all = centre_table(pairs, scale, null)
    fit = fit_null(null['target'], null, at_all, null['group'][foot] == 'CG')
    heights = mda.null_peaks(pairs, scale, null)
    controls = sorted(heights['prewhitened'])
    thresholds = {det: threshold(np.concatenate([heights[det][i] for i in controls]), len(controls), mda.PRIMARY) for det in heights}
    points = {i: np.unique(np.stack([null['row'][foot == i], null['col'][foot == i]], 1), axis=0) for i in controls}
    spectra, prewhitened_sd, _ = fit_prewhitened(pairs, scale, null['fold'], points, EROSION_PX)
    profiles = {size: {layer: H.surface_profile(size, LESION_DEPTH, layer) for layer in set(HS['site_layers'].values())}
                for size in LESION_SIZES}

    rows = []
    for fo in np.unique(null['fold'][controls]):
        nets = load_nets(nets_dir, fo, SEEDS, 'student_t', device)
        for i in [i for i in controls[:limit] if null['fold'][i] == fo]:
            temp, mask, ref_temp, ref_mask = pairs['temp'][i], pairs['mask'][i], pairs['ref_temp'][i], pairs['ref_mask'][i]
            k = np.where(foot == i)[0]
            centres = np.stack([null['row'][k], null['col'][k]], 1)
            foot_holes = holes(mask, centres, null['radius'][k], *scale[i])
            region = alarm_region(mask, ref_mask, EROSION_PX)
            at = {key: v[k] for key, v in at_all.items()}

            if test == 'warming':
                for rise in RISES:
                    pred = {m: null[m][k] + rise for m in ['a', 'b1', 'b2']}
                    pred.update(learned_predictions(nets, temp + rise, mask, ref_temp, ref_mask, foot_holes, centres, device))
                    record = dict(foot=i, rise=rise)
                    record.update(peaks_above(fit, [c for c in cells_in(pred) if c[0] in nets], thresholds, null['target'][k] + rise,
                                              pred, at, null['row'][k], null['col'][k], region, scale[i]))
                    pixel = pixel_peaks(temp + rise - ref_temp, region, *scale[i])
                    record['pixel_fixed'] = (pixel >= RULE_DEGC).sum()
                    record['pixel_matched'] = (pixel >= thresholds['pixel_matched']).sum()
                    rows.append(record)
                continue

            # Contralateral lesion: every lesion of this foot shares the holes, so the non-learned references solve
            # all of them as channels of one system per hole.
            lesions = []
            for s, site in enumerate(HS['sites']):
                centre = site_centre(site, region, *scale[i], np.random.default_rng([seed, i, s]))
                for size in LESION_SIZES:
                    h = H.insert(np.zeros(mask.shape), centre, 1.0, profiles[size][HS['site_layers'][site]], *scale[i]) * mask
                    lesions += [dict(site=site, size=size, amplitude=a, ref_temp=ref_temp + a * h * ref_mask) for a in LESION_AMPLITUDES]
            reference_stack = np.stack([lesion['ref_temp'] for lesion in lesions])
            # b1 reads the target foot only, so it is one value per hole; broadcast it over the lesions.
            nonlearned = np.stack([np.stack(np.broadcast_arrays(*nonlearned_at(temp, mask, reference_stack, ref_mask, hole, tuple(c))))
                                   for hole, c in zip(foot_holes, centres)], 2)   # (reference, lesion, centre)
            for n_l, lesion in enumerate(lesions):
                pred = {m: nonlearned[n_m, n_l] for n_m, m in enumerate(['a', 'b1', 'b2'])}
                pred.update(learned_predictions(nets, temp, mask, lesion['ref_temp'], ref_mask, foot_holes, centres, device))
                lesion_at = {**at, 'grad': contralateral_gradient({'ref_temp': {i: lesion['ref_temp']}, 'ref_mask': {i: ref_mask}},
                                                                  scale[:, 0], scale[:, 1], np.full(len(k), i), centres[:, 0], centres[:, 1])}
                record = dict(foot=i, site=lesion['site'], size=lesion['size'], amplitude=lesion['amplitude'])
                record.update(peaks_above(fit, cells_in(pred), thresholds, null['target'][k], pred, lesion_at,
                                          null['row'][k], null['col'][k], region, scale[i]))
                difference = temp - lesion['ref_temp']
                pixel = pixel_peaks(difference, region, *scale[i])
                record['pixel_fixed'] = (pixel >= RULE_DEGC).sum()
                record['pixel_matched'] = (pixel >= thresholds['pixel_matched']).sum()
                pts = points[i][region[points[i][:, 0], points[i][:, 1]]]
                filtered = matched_filter_maps(offset_removed_difference(temp, lesion['ref_temp'], region), spectra[fo], *scale[i])
                z = (filtered[:, pts[:, 0], pts[:, 1]] / prewhitened_sd[fo][:, None]).max(0)
                record['prewhitened'] = (lattice_peaks(pts[:, 0], pts[:, 1], z, *scale[i]) >= thresholds['prewhitened']).sum()
                rows.append(record)
        print(f'fold {fo} done', flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out, index=False)
    print(frame.drop(columns=['foot']).groupby(['rise'] if test == 'warming' else ['size', 'amplitude']).mean(numeric_only=True).round(2).to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--test', required=True, choices=['warming', 'contralateral'])
    parser.add_argument('--null', default=EXPERIMENTS / 's5/null_maps.npz')
    parser.add_argument('--nets-dir', default=EXPERIMENTS / 'stage1/nets_student_t')
    parser.add_argument('--out', default=None, help='default s5/stress_<test>_CG.csv (contralateral: stress_contralateral_wholefoot_CG.csv)')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=20261004)
    parser.add_argument('--limit', type=int, default=None, help='first n control feet only (smoke test)')
    args = parser.parse_args()
    name = 'stress_warming_CG.csv' if args.test == 'warming' else 'stress_contralateral_wholefoot_CG.csv'
    main(args.test, args.null, args.nets_dir, args.out or EXPERIMENTS / 's5' / name, args.device, args.seed, args.limit)
