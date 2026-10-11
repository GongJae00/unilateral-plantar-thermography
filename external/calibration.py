"""External check on STANDUP T0 feet (records/standup_spec.json): calibration of the INAOE-trained references on another
camera and other patients, and the contralateral foot's share of the prediction by risk group.

Each INAOE fold is one detector: its U-Nets (three seeds), its out-of-fold variance tables and z scales from the INAOE
hotspot-free maps, and the INAOE control thresholds at 0.5 false peaks per foot. Every STANDUP foot is predicted by all
five, and per-foot quantities are averaged over them. Written per foot to experiments/.../external/standup_feet.csv.

    python -m external.calibration
"""

import argparse
import json

import numpy as np
import pandas as pd

from data.inaoe import load as load_inaoe
from detection.alarms import EROSION_PX, RULE_DEGC, S5, alarm_region, lattice_peaks, pixel_peaks
from detection.zmap import centre_table, fit_null, residual, zscore
from external.standup import load
from reference.crossfit import EXPERIMENTS, N_FOLDS, SEEDS, foot_jobs
from reference.holes import REPO
from reference.unet import NETS, load_nets, unet_at

CELLS = [('d', 'learned'), ('d', 'adaptive'), ('c', 'learned')]
SECONDARY_RADIUS_CM = 2.5


def foot_quantities(z, rows, cols, radius, region, scale_i, thresholds):
    """Per cell: false-peak count at the threshold, and per radius the count, sum and sum of squares of z."""
    out = {}
    for cell, values in z.items():
        name = '_'.join(cell)
        top = pd.DataFrame(dict(row=rows, col=cols, z=values)).groupby(['row', 'col']).z.max().reset_index()
        top = top[region[top.row, top.col]]
        peaks = lattice_peaks(top.row.to_numpy(), top.col.to_numpy(), top.z.to_numpy(), *scale_i)
        out[f'{name}_alarms'] = (peaks >= thresholds[cell]).sum()
        for r in np.unique(radius):   # sums give the SD over every centre of a group, as for INAOE
            at_r = values[radius == r]
            out[f'{name}_n_{r:g}'], out[f'{name}_z_{r:g}'], out[f'{name}_z2_{r:g}'] = len(at_r), at_r.sum(), (at_r ** 2).sum()
    return out


def main(out, device, limit=None):
    inaoe, inaoe_scale = load_inaoe()
    null = dict(np.load(EXPERIMENTS / 's5/null_maps.npz'))
    inaoe_at = centre_table(inaoe, inaoe_scale, null)
    fit = fit_null(null['target'], null, inaoe_at, null['group'][null['foot']] == 'CG')
    thresholds = json.loads((REPO / 'results/detection.json').read_text())['operating_point']['thresholds']
    thresholds = {cell: thresholds['_'.join(cell)] for cell in CELLS}

    pairs, scale = load()
    feet = np.arange(len(pairs['subject']))[:limit]
    jobs = {i: foot_jobs(pairs, scale, i, S5['lattice_stride_grid_px']['value']) for i in feet}
    rows = []
    for fo in range(N_FOLDS):
        nets = load_nets(EXPERIMENTS / 'stage1/nets_student_t', fo, SEEDS, 'student_t', device)
        for i in feet:
            holes_i, lattice_rows = jobs[i]
            centres = lattice_rows[:, 1:3].astype(int)
            radius = lattice_rows[:, 3]
            table = dict(foot=np.full(len(radius), i), row=centres[:, 0], col=centres[:, 1], radius=radius, fold=np.full(len(feet), fo))
            at = centre_table(pairs, scale, table)
            target = pairs['temp'][i][centres[:, 0], centres[:, 1]]
            pred = {}
            for v in nets:
                per_net = [np.stack(unet_at(net, pairs['temp'][i], pairs['mask'][i], pairs['ref_temp'][i], pairs['ref_mask'][i],
                                            holes_i, centres, NETS[v]['both_feet'], device)) for net in nets[v]]
                for n_q, quantity in enumerate(['mean', 'var', 'df']):
                    pred[f'{v}_{quantity}'] = np.stack([o[n_q] for o in per_net], 1)
            region = alarm_region(pairs['mask'][i], pairs['ref_mask'][i], EROSION_PX)
            z = {cell: zscore(fit, cell, target, pred, at) for cell in CELLS}
            record = dict(foot=i, subject=pairs['subject'][i], side=pairs['side'][i], group=pairs['group'][i], fold=fo,
                          inside=int(region[centres[:, 0], centres[:, 1]].sum()))
            record.update(foot_quantities(z, centres[:, 0], centres[:, 1], radius, region, scale[i], thresholds))
            pixel = pixel_peaks(pairs['temp'][i] - pairs['ref_temp'][i], region, *scale[i])
            record['rule_alarms'] = (pixel >= RULE_DEGC).sum()
            record['d_abs_residual'] = np.abs(residual(target, pred, 'd')).mean()
            record['d_predicted_scale'] = np.sqrt(pred['d_var']).mean()
            at_radius = radius == SECONDARY_RADIUS_CM
            for v in ['c', 'd']:
                record[f'{v}_abs_error_{SECONDARY_RADIUS_CM:g}'] = np.abs(residual(target, pred, v))[at_radius].mean()
            rows.append(record)
        print(f'fold {fo} done', flush=True)
    frame = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    print('saved', out, len(frame))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default=EXPERIMENTS / 'external/standup_feet.csv')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--limit', type=int, default=None, help='first n feet only (smoke test)')
    args = parser.parse_args()
    main(args.out, args.device, args.limit)
