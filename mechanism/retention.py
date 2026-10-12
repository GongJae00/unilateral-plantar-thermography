"""Why a reference detects small hotspots well or badly, in three factors.

At a lattice point near a hotspot of amplitude A, a reference's residual rises by A * h(c) * rho, where
h(c) is the hotspot shape at that point and rho the fraction the reference does not absorb into its
prediction (signal retention; the rest leaks in through the hole's context). The z rises by that much
over the point's noise scale sigma (the variance map times the per-radius z scale, in degC), and 90%
sensitivity needs z to pass the threshold z* by the normal 90% quantile z_0.9. So, to first order,
MDA ~ (z* + z_0.9) sigma / (rho h(c)), and the log MDA ratio between two detectors splits into a threshold
term, a noise term and a retention term.

For each control foot, site and source size at the headline depth, rho and sigma are read at the
lattice point nearest the hotspot centre, for every hole radius, with the adaptive variance map.
"""

import argparse

import numpy as np
import pandas as pd

from data.inaoe import load
from detection import hotspots as H
from detection.alarms import EROSION_PX, S5, alarm_region
from detection.insert import HS, hotspot_profiles, site_centre
from detection.zmap import centre_table, fit_null, raw_z, z_scale
from reference.crossfit import EXPERIMENTS, SEEDS
from reference.holes import holes
from reference.nonlearned import nonlearned_at
from reference.unet import NETS, load_nets, unet_at


AMPLITUDE = 1.0


def main(null_path, nets_dir, out, device, seed, references, test_shapes=()):
    data, scale = load()
    null = dict(np.load(null_path))
    foot = null['foot']
    at_all = centre_table(data, scale, null)
    fit = fit_null(null['target'], null, at_all, null['group'][foot] == 'CG')
    depth = S5['endpoint']['headline_stratum']['depth_mm']
    profiles = hotspot_profiles([] if test_shapes else HS['source_diameter_cm'], [depth], test_shapes)

    rows = []
    controls = np.where(data['group'] == 'CG')[0]
    for fo in np.unique(null['fold'][controls]):
        nets = load_nets(nets_dir, fo, SEEDS, 'student_t', device, references)
        for i in controls[null['fold'][controls] == fo]:
            temp, mask, ref_temp, ref_mask = data['temp'][i], data['mask'][i], data['ref_temp'][i], data['ref_mask'][i]
            region = alarm_region(mask, ref_mask, EROSION_PX)
            k_foot = np.where(foot == i)[0]
            for s, site in enumerate(HS['sites']):
                centre = site_centre(site, region, *scale[i], np.random.default_rng([seed, i, s]))
                dist = np.hypot((null['row'][k_foot] - centre[0]) * scale[i, 0], (null['col'][k_foot] - centre[1]) * scale[i, 1])
                # The nearest lattice point (the first, when several are equally near) at every hole radius.
                nearest = k_foot[np.argmin(dist)]
                k = k_foot[(null['row'][k_foot] == null['row'][nearest]) & (null['col'][k_foot] == null['col'][nearest])]
                c = (int(null['row'][nearest]), int(null['col'][nearest]))
                point_centres = np.tile(c, (len(k), 1))
                point_holes = holes(mask, point_centres, null['radius'][k], *scale[i])
                at = {key: val[k] for key, val in at_all.items()}
                sigma = {m: z_scale(fit, (m, 'adaptive'), at) / raw_z(fit, (m, 'adaptive'), np.ones(len(k)),
                                                                       {m: np.zeros(len(k)), f'{m}_mean': np.zeros((len(k), 1))}, at)
                         for m in ['a', 'b1', 'b2', *nets]}
                for (size, _), (layers, stretch) in profiles.items():
                    h = H.insert(np.zeros(mask.shape), centre, 1.0, layers[HS['site_layers'][site]], *scale[i], stretch) * mask
                    shifted = temp + AMPLITUDE * h
                    pred = {}
                    for hole in point_holes:
                        a, b1, b2 = nonlearned_at(np.stack([temp, shifted]), mask, ref_temp, ref_mask, hole, c)
                        for m, v in zip(['a', 'b1', 'b2'], [a, b1, b2]):
                            pred.setdefault(m, []).append(v[1] - v[0])
                    for v in nets:
                        means = [unet_at(net, shifted.astype(np.float32), mask, ref_temp, ref_mask, point_holes, point_centres, NETS[v]['both_feet'], device)[0]
                                 for net in nets[v]]
                        pred[v] = np.mean(means, 0) - null[f'{v}_mean'][k].mean(1)
                    for m in ['a', 'b1', 'b2', *nets]:
                        for n_r, radius in enumerate(null['radius'][k]):
                            rows.append(dict(foot=i, subject=data['subject'][i], site=site, size=size, radius=radius, mean=m,
                                             h_at=h[c], retention=1 - pred[m][n_r] / (AMPLITUDE * h[c]), sigma_degC=sigma[m][n_r]))
        print(f'fold {fo} done', flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print('saved', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--null', default=EXPERIMENTS / 's5/null_maps.npz')
    parser.add_argument('--nets-dir', default=EXPERIMENTS / 'stage1/nets_student_t')
    parser.add_argument('--out', default=EXPERIMENTS / 's5/retention_CG.csv')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=20261004)
    parser.add_argument('--references', nargs='*', default=['c', 'd'])
    parser.add_argument('--test-shapes', nargs='*', default=[], choices=list(H.TEST_SHAPES), help='shapes of detection.hotspots.TEST_SHAPES only')
    args = parser.parse_args()
    main(args.null, args.nets_dir, args.out, args.device, args.seed, args.references, args.test_shapes)
