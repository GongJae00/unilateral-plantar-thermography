"""Cross-fitted references at every lattice centre and hole radius of every foot.

For each foot, lattice centre and hole radius (records/full_foot_zmap.json) this records the observed centre
temperature, the non-learned references a, b1, b2, and each learned reference's predictive distribution for three
seeds. U-Nets are fitted with subject-grouped, group-stratified 5-fold cross-fitting, so every foot is predicted by
nets that never saw its subject; the non-learned references need no fitting.

    python -m reference.crossfit --likelihood student_t --nets-dir <dir> --out <centres.npz>
"""

import argparse
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from data.inaoe import load
from reference.holes import RADII_CM, SPEC, holes, lattice, regions
from reference.nonlearned import nonlearned_at
from reference.unet import NETS, train_unet, unet_at

SEEDS = [0, 1, 2]
N_FOLDS = 5
EXPERIMENTS = Path(os.environ['RESEARCH_DATA_ROOT']) / 'experiments/plantar-thermal-reference'


def folds(subjects, groups, seed=20261003):
    rng = np.random.default_rng(seed)
    fold = {}
    for g in np.unique(groups):
        members = rng.permutation(np.unique(subjects[groups == g]))
        fold.update({s: i % N_FOLDS for i, s in enumerate(members)})
    return np.array([fold[s] for s in subjects])


def foot_jobs(data, scale, i, stride=SPEC['lattice_stride_grid_px']):
    """Holes and centres for one foot, every radius."""
    centres = lattice(data['mask'][i], data['ref_mask'][i], stride)
    foot_holes = np.concatenate([holes(data['mask'][i], centres, radius, *scale[i]) for radius in RADII_CM])
    rows = [(i, c[0], c[1], radius) for radius in RADII_CM for c in centres]
    return foot_holes, np.array(rows)


def nonlearned_foot(args):
    temp, mask, ref_temp, ref_mask, foot_holes, rows = args
    return np.array([nonlearned_at(temp, mask, ref_temp, ref_mask, h, (int(r[1]), int(r[2]))) for h, r in zip(foot_holes, rows)])


def main(out, device, epochs, limit, likelihood, nets_dir, references, population='all'):
    data, scale = load()
    feet = np.arange(len(data['subject']))[:limit]
    jobs = {i: foot_jobs(data, scale, i) for i in feet}
    region = {i: regions(data['mask'][i]) for i in feet}

    with Pool(16) as pool:
        nonlearned = pool.map(nonlearned_foot, [(data['temp'][i], data['mask'][i], data['ref_temp'][i], data['ref_mask'][i], *jobs[i])
                                                for i in feet], chunksize=1)
    print('non-learned done', flush=True)

    fold = folds(data['subject'], data['group'])
    learned = {i: np.zeros((len(references), len(SEEDS), 3, len(jobs[i][1]))) for i in feet}
    for fo in range(N_FOLDS):
        # Spec sensitivity: the U-Nets fitted on control subjects only (records/s5_spec.json training_population).
        train_idx = np.where((fold != fo) & ((data['group'] == 'CG') | (population == 'all')))[0]
        test = [i for i in feet if fold[i] == fo]
        for s, seed in enumerate(SEEDS):
            for n_v, v in enumerate(references):
                both = NETS[v]['both_feet']
                net = train_unet(data, scale, train_idx, both, seed=1000 * fo + seed, device=device, epochs=epochs,
                                 likelihood=likelihood, linear=NETS[v]['linear'], corrupt=NETS[v]['corrupt'])
                if nets_dir:
                    torch.save(net.state_dict(), Path(nets_dir) / f'{v}_fold{fo}_seed{seed}.pt')
                for i in test:
                    foot_holes, rows = jobs[i]
                    learned[i][n_v, s] = unet_at(net, data['temp'][i], data['mask'][i], data['ref_temp'][i], data['ref_mask'][i],
                                                 foot_holes, rows[:, 1:3].astype(int), both, device)
        print(f'fold {fo} done', flush=True)

    records = []
    for i, nl in zip(feet, nonlearned):
        rows = jobs[i][1]
        r, c = rows[:, 1].astype(int), rows[:, 2].astype(int)
        records.append(dict(foot=np.full(len(rows), i), row=r, col=c, radius=rows[:, 3], region=region[i][r, c],
                            target=data['temp'][i][r, c], a=nl[:, 0], b1=nl[:, 1], b2=nl[:, 2],
                            **{f'{v}_{q}': learned[i][n_v, :, k].T for n_v, v in enumerate(references) for k, q in enumerate(['mean', 'var', 'df'])}))
    merged = {k: np.concatenate([rec[k] for rec in records]) for k in records[0]}
    np.savez_compressed(out, subject=data['subject'], group=data['group'], fold=fold, likelihood=likelihood, **merged)
    print('saved', out, len(merged['target']), 'centre predictions')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default=EXPERIMENTS / 'stage1/s3_centres_student_t.npz')   # read by reference.summary
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--limit', type=int, default=None, help='first n feet only (smoke test)')
    parser.add_argument('--likelihood', default='student_t', choices=['gaussian', 'beta_nll', 'student_t'])
    parser.add_argument('--nets-dir', default=None, help='save every fitted U-Net here')
    parser.add_argument('--references', nargs='*', default=['c', 'd'], help='learned references to fit (reference.unet.NETS)')
    parser.add_argument('--population', default='all', choices=['all', 'controls'], help='training subjects outside the fold')
    args = parser.parse_args()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    if args.nets_dir:
        Path(args.nets_dir).mkdir(parents=True, exist_ok=True)
    main(args.out, args.device, args.epochs, args.limit, args.likelihood, args.nets_dir, args.references, args.population)
