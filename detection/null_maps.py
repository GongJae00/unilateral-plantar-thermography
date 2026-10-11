"""Hotspot-free maps: every mean reference at the detection lattice (records/s5_spec.json), every foot.

Same holes, folds and seeds as reference.crossfit; the U-Nets are the cross-fitted nets it saved, so nothing is
refitted here.

    python -m detection.null_maps
"""

import argparse
from multiprocessing import Pool

import numpy as np

from data.inaoe import load
from detection.alarms import S5
from reference.crossfit import EXPERIMENTS, SEEDS, folds, foot_jobs, nonlearned_foot
from reference.holes import regions
from reference.unet import NETS, load_nets, unet_at


def main(nets_dir, likelihood, out, device, references):
    data, scale = load()
    feet = np.arange(len(data['subject']))
    jobs = {i: foot_jobs(data, scale, i, S5['lattice_stride_grid_px']['value']) for i in feet}
    with Pool(16) as pool:
        nonlearned = pool.map(nonlearned_foot, [(data['temp'][i], data['mask'][i], data['ref_temp'][i], data['ref_mask'][i], *jobs[i])
                                                for i in feet], chunksize=1)
    print('non-learned done', flush=True)

    fold = folds(data['subject'], data['group'])
    learned = {}
    for fo in np.unique(fold):
        nets = load_nets(nets_dir, fo, SEEDS, likelihood, device, references)
        for i in feet[fold == fo]:
            foot_holes, rows = jobs[i]
            for v in references:
                learned[i, v] = np.stack([np.stack(unet_at(net, data['temp'][i], data['mask'][i], data['ref_temp'][i], data['ref_mask'][i],
                                                           foot_holes, rows[:, 1:3].astype(int), NETS[v]['both_feet'], device)) for net in nets[v]], 2)
        print(f'fold {fo} done', flush=True)

    rows = np.concatenate([jobs[i][1] for i in feet])
    r, c = rows[:, 1].astype(int), rows[:, 2].astype(int)
    foot = rows[:, 0].astype(int)
    nl = np.concatenate(nonlearned)
    arrays = {f'{v}_{q}': np.concatenate([learned[i, v][k] for i in feet]) for v in references for k, q in enumerate(['mean', 'var', 'df'])}
    region = np.concatenate([regions(data['mask'][i])[jobs[i][1][:, 1].astype(int), jobs[i][1][:, 2].astype(int)] for i in feet])
    np.savez_compressed(out, foot=foot, row=r, col=c, radius=rows[:, 3], region=region,
                        target=data['temp'][foot, r, c], a=nl[:, 0], b1=nl[:, 1], b2=nl[:, 2],
                        subject=data['subject'], group=data['group'], fold=fold, likelihood=likelihood, **arrays)
    print('saved', out, len(rows), 'centres')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--nets-dir', default=EXPERIMENTS / 'stage1/nets_student_t')
    parser.add_argument('--likelihood', default='student_t')
    parser.add_argument('--out', default=EXPERIMENTS / 's5/null_maps.npz')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--references', nargs='*', default=['c', 'd'])
    args = parser.parse_args()
    main(args.nets_dir, args.likelihood, args.out, args.device, args.references)
