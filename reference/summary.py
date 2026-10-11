"""Prediction accuracy and calibration of every reference on held-out subjects, written to results/reference.json.

MAE of the hole-centre prediction is averaged within subject first, then across subjects. A U-Net's prediction is
the mean over seeds and its predictive distribution the equal-weight seed mixture. Calibration uses z, the
mixture's probability integral transform mapped to a normal quantile: coverage of the central 90% interval and the
SD of z, by foot region and radius. Relative MAE reductions get a subject-level bootstrap interval.

    python -m reference.summary
"""

import json

import numpy as np
import pandas as pd

from reference.crossfit import EXPERIMENTS
from reference.holes import REGION_NAMES, REPO
from reference.unet import predictive_z

REFERENCES = ['a', 'b1', 'b2', 'c', 'd']
N_BOOT = 2000


def reduction(x, y, rng):
    """Relative MAE reduction of x against y over subjects, with its bootstrap interval."""
    boot = [1 - x[k].mean() / y[k].mean() for k in (rng.integers(len(x), size=len(x)) for _ in range(N_BOOT))]
    return dict(reduction=round(float(1 - x.mean() / y.mean()), 4),
                interval=[round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)])


def main(centres, out):
    d = dict(np.load(centres))
    target = d['target']
    frame = pd.DataFrame(dict(subject=d['subject'][d['foot']], radius=d['radius'], region=pd.Series(d['region']).map(REGION_NAMES)))
    for m in ['a', 'b1', 'b2']:
        frame[m] = np.abs(d[m] - target)
    for v in ['c', 'd']:
        frame[v] = np.abs(d[f'{v}_mean'].mean(1) - target)
        frame[f'{v}_z'] = predictive_z(target, d[f'{v}_mean'], d[f'{v}_var'], d[f'{v}_df'])
    per_subject = frame.groupby(['radius', 'subject'])[REFERENCES].mean()

    rng = np.random.default_rng(0)
    gains = {}
    for radius, g in per_subject.groupby('radius'):
        best = 'b2' if g['b2'].mean() < g['b1'].mean() else 'b1'
        gains[f'{radius:g}cm'] = dict(best_nonlearned=best,
                                      learned_vs_best_nonlearned=reduction(g['d'].to_numpy(), g[best].to_numpy(), rng),
                                      contralateral_learned=reduction(g['d'].to_numpy(), g['c'].to_numpy(), rng))
    calibration = frame.groupby(['radius', 'region']).agg(cover90=('d_z', lambda z: (np.abs(z) < 1.645).mean()), z_sd=('d_z', 'std'))
    result = dict(
        mae_degC={f'{radius:g}cm': g.mean().round(4).to_dict() for radius, g in per_subject.groupby('radius')},
        gains=gains,
        two_foot_calibration=dict(
            cover90_range=[round(float(calibration.cover90.min()), 4), round(float(calibration.cover90.max()), 4)],
            z_sd_range=[round(float(calibration.z_sd.min()), 4), round(float(calibration.z_sd.max()), 4)],
            by_radius_region={f'{r:g}cm_{region}': row.round(4).to_dict() for (r, region), row in calibration.iterrows()}),
    )
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print('saved', out)


if __name__ == '__main__':
    main(EXPERIMENTS / 'stage1/s3_centres_student_t.npz', REPO / 'results/reference.json')
