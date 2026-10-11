"""Where a reference reads its context: the influence map w_j = d(prediction at the hole centre) / d(temperature at j).

To first order a hotspot h in the context moves the prediction by sum_j w_j h_j, so the absorbed fraction is
1 - rho ~ sum_j w_j h_j. The offset-corrected contralateral reference (a) is linear with w_j = 1/N over the shared
context, so for it this is exact. The U-Nets subtract the context mean from their input and add it back, so their
weights sum to one; the influence map is their gradient, averaged over the three seeds of each fold.

For each control foot and site the influence map is taken at the lattice point nearest the hotspot centre (the point
of mechanism.retention, same seed), for every hole radius. Recorded per reference: the sum of the weights, the
linearised absorbed fraction sum_j w_j h_j of each source size (columns leak_*), and the radial profile of the weights
in rings of distance from the hole centre.

    python -m mechanism.influence
"""

import argparse

import numpy as np
import pandas as pd
import torch

from data.inaoe import load
from detection import hotspots as H
from detection.alarms import EROSION_PX, S5, alarm_region
from detection.insert import HS, hotspot_profiles, site_centre
from reference.crossfit import EXPERIMENTS, SEEDS, folds
from reference.holes import RADII_CM, holes, lattice
from reference.unet import NETS, load_nets, unet_inputs

RING_CM = np.arange(0, 8.5, 0.5)   # ring edges for the radial profile, distance from the hole centre
DEPTH = S5['endpoint']['headline_stratum']['depth_mm']


def influence(nets, temp, mask, ref_temp, ref_mask, hole_stack, centres, both_feet, device, batch=128):
    """(n, H, W) gradient of the seed-mixture mean at each hole's centre with respect to the target temperature."""
    out = np.zeros(hole_stack.shape, np.float32)
    m, r, rm = (torch.as_tensor(a[None], device=device) for a in (mask, ref_temp, ref_mask))
    for net in nets:
        for s in range(0, len(hole_stack), batch):
            h = torch.as_tensor(hole_stack[s:s + batch], device=device)
            n = len(h)
            t = torch.as_tensor(np.broadcast_to(temp, h.shape).copy(), device=device).requires_grad_(True)
            x, mu = unet_inputs(t, m.expand(n, -1, -1), r.expand(n, -1, -1), rm.expand(n, -1, -1), h, both_feet)
            c = torch.as_tensor(centres[s:s + n], device=device)
            prediction = net(x)[0][torch.arange(n, device=device), c[:, 0], c[:, 1]] + mu[:, 0, 0]
            out[s:s + n] += torch.autograd.grad(prediction.sum(), t)[0].cpu().numpy() / len(nets)
    return out


def main(out, device, seed, references, test_shapes=()):
    data, scale = load()
    fold = folds(data['subject'], data['group'])
    profiles = hotspot_profiles([] if test_shapes else HS['source_diameter_cm'], [DEPTH], test_shapes)
    controls = np.where(data['group'] == 'CG')[0]
    rows, rings = [], []
    for fo in np.unique(fold[controls]):
        nets = load_nets(EXPERIMENTS / 'stage1/nets_student_t', fo, SEEDS, 'student_t', device, references)
        for i in controls[fold[controls] == fo]:
            temp, mask, ref_temp, ref_mask = (data[k][i].astype(np.float32) if k.endswith('temp') else data[k][i]
                                              for k in ['temp', 'mask', 'ref_temp', 'ref_mask'])
            region = alarm_region(mask, ref_mask, EROSION_PX)
            points = lattice(mask, ref_mask, S5['lattice_stride_grid_px']['value'])
            rr, cc = np.indices(mask.shape)
            for s, site in enumerate(HS['sites']):
                centre = site_centre(site, region, *scale[i], np.random.default_rng([seed, i, s]))
                c = points[np.argmin(np.hypot((points[:, 0] - centre[0]) * scale[i, 0], (points[:, 1] - centre[1]) * scale[i, 1]))]
                c = (int(c[0]), int(c[1]))
                distance = np.hypot((rr - c[0]) * scale[i, 0], (cc - c[1]) * scale[i, 1])
                shapes = {size if isinstance(size, str) else f'{size}cm':
                          H.insert(np.zeros(mask.shape), centre, 1.0, layers[HS['site_layers'][site]], *scale[i], stretch) * mask
                          for (size, _), (layers, stretch) in profiles.items()}
                hole_stack = holes(mask, [c] * len(RADII_CM), RADII_CM, *scale[i])
                maps = {v: influence(nets[v], temp, mask, ref_temp, ref_mask, hole_stack, np.array([c] * len(RADII_CM)), NETS[v]['both_feet'], device)
                        for v in references}
                for k, (radius, hole) in enumerate(zip(RADII_CM, hole_stack)):
                    shared = mask & ~hole & ref_mask
                    weights = {'a': np.where(shared, 1.0 / shared.sum(), 0.0), **{v: maps[v][k] for v in references}}
                    for m, w in weights.items():
                        context = mask & ~hole
                        rows.append(dict(foot=i, site=site, radius=radius, mean=m, weight_sum=w[context].sum(),
                                         **{f'leak_{name}': (w * shapes[name])[context].sum() / shapes[name][c] for name in shapes},
                                         **{f'h_{name}': shapes[name][c] for name in shapes}))
                        ring = np.digitize(distance, RING_CM) - 1
                        rings.append(np.bincount(ring[context], w[context], len(RING_CM)))
        print(f'fold {fo} done', flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out, index=False)
    np.save(str(out).replace('.csv', '_rings.npy'), np.array(rings))
    print('saved', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default=EXPERIMENTS / 's5/influence_CG.csv')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=20261004)
    parser.add_argument('--references', nargs='*', default=['c', 'd', 'r', 'l'])
    parser.add_argument('--test-shapes', nargs='*', default=[], choices=list(H.TEST_SHAPES), help='shapes of detection.hotspots.TEST_SHAPES only')
    args = parser.parse_args()
    main(args.out, args.device, args.seed, args.references, args.test_shapes)
