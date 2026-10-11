"""The retention-noise frontier of the two-foot U-Net over the hole radius.

For control feet and the headline depth, a hotspot (1 or 3 cm source) is placed at each site and the d nets
predict the lattice point nearest its centre from holes of radius 1.0-4.0 cm: retention rho(R) is the fraction of
the hotspot left in the residual. The noise sigma(R) is the SD of the hotspot-free centre residual of the same nets
at the same radius, over a subsample of lattice points of every control foot. Masking the hotspot's support (a
two-pass reference) is close to choosing R that just covers the source, so min_R sigma(R) / rho(R) bounds what
masking can gain at a fixed threshold.
"""

import argparse

import numpy as np
import pandas as pd

from data.inaoe import load
from detection import hotspots as H
from detection.alarms import EROSION_PX, S5, alarm_region
from detection.insert import HS, site_centre
from reference.crossfit import EXPERIMENTS, SEEDS, folds
from reference.holes import holes, lattice
from reference.unet import load_nets, unet_at


RADII = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]


def main(nets_dir, out, device, seed, per_foot):
    data, scale = load()
    fold = folds(data['subject'], data['group'])
    rng = np.random.default_rng(seed)
    profiles = {size: {layer: H.surface_profile(size, 3, layer) for layer in ['forefoot', 'heel']} for size in [1, 3]}
    controls = np.where(data['group'] == 'CG')[0]
    rows = []
    for fo in np.unique(fold[controls]):
        nets = load_nets(nets_dir, fo, SEEDS, 'student_t', device, ['d'])['d']
        for i in controls[fold[controls] == fo]:
            temp, mask, ref_temp, ref_mask = data['temp'][i], data['mask'][i], data['ref_temp'][i], data['ref_mask'][i]
            region = alarm_region(mask, ref_mask, EROSION_PX)
            centres = lattice(mask, ref_mask, S5['lattice_stride_grid_px']['value'])

            def predict(image, centres, radius):
                return np.mean([unet_at(net, image.astype(np.float32), mask, ref_temp, ref_mask, holes(mask, centres, radius, *scale[i]), centres, True, device)[0]
                                for net in nets], 0)

            null_points = centres[rng.choice(len(centres), per_foot, replace=False)]
            for radius in RADII:
                residual = temp[null_points[:, 0], null_points[:, 1]] - predict(temp, null_points, radius)
                rows += [dict(kind='null', foot=i, radius=radius, residual=e) for e in residual]
            for s, site in enumerate(HS['sites']):
                centre = site_centre(site, region, *scale[i], np.random.default_rng([20261004, i, s]))
                c = centres[np.argmin(np.hypot((centres[:, 0] - centre[0]) * scale[i, 0], (centres[:, 1] - centre[1]) * scale[i, 1]))]
                for size in [1, 3]:
                    h = H.insert(np.zeros(mask.shape), centre, 1.0, profiles[size][HS['site_layers'][site]], *scale[i]) * mask
                    for radius in RADII:
                        rise = predict(temp + h, c[None], radius)[0] - predict(temp, c[None], radius)[0]
                        rows.append(dict(kind='hotspot', foot=i, site=site, size=size, radius=radius, retention=1 - rise / h[tuple(c)]))
        print(f'fold {fo} done', flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out, index=False)
    sigma = frame[frame.kind == 'null'].groupby('radius').residual.std()
    rho = frame[frame.kind == 'hotspot'].groupby(['size', 'radius']).retention.median().unstack('size')
    summary = rho.assign(sigma=sigma)
    for size in [1, 3]:
        summary[f'sigma_over_rho_{size}cm'] = summary.sigma / summary[size]
    print(summary.round(3).to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--nets-dir', default=EXPERIMENTS / 'stage1/nets_student_t')
    parser.add_argument('--out', default=EXPERIMENTS / 's5/radius_sweep_CG.csv')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=20261005)
    parser.add_argument('--per-foot', type=int, default=40)
    args = parser.parse_args()
    main(args.nets_dir, args.out, args.device, args.seed, args.per_foot)
