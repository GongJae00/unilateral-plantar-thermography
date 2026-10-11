"""The STANDUP numbers (records/standup_spec.json), from the per-foot run of external.calibration, written to
results/external.json. Per-foot quantities are averaged over the five INAOE fold detectors first; intervals are
percentile intervals over 2000 subject cluster bootstrap resamples.

    python -m external.summary
"""

import json

import numpy as np
import pandas as pd
from scipy import stats

from reference.crossfit import EXPERIMENTS
from reference.holes import REPO

N_BOOT = 2000
DETECTORS = ['d_learned', 'd_adaptive', 'c_learned', 'rule']


def interval(values):
    return [round(float(np.percentile(values, 2.5)), 4), round(float(np.percentile(values, 97.5)), 4)]


def resample(frame, rng):
    """One subject cluster bootstrap draw: every foot of each drawn subject, as often as it was drawn."""
    subjects = frame.subject.unique()
    draw = rng.choice(subjects, len(subjects))
    return pd.concat([frame[frame.subject == s] for s in draw])


def with_interval(frame, statistic, rng):
    point = statistic(frame)
    boot = [statistic(resample(frame, rng)) for _ in range(N_BOOT)]
    return dict(value=round(float(point), 4), interval=interval(boot))


def main(out):
    feet = pd.read_csv(EXPERIMENTS / 'external/standup_feet.csv').drop(columns='fold').groupby(
        ['foot', 'subject', 'side', 'group']).mean().reset_index()
    # An image is dropped when either foot has fewer than 20 lattice points inside its alarm region.
    feet = feet[feet.groupby('subject').inside.transform('min') >= 20]
    rng = np.random.default_rng(20261007)
    radii = sorted({c.split('_')[-1] for c in feet.columns if c.startswith('d_learned_n_')})
    result = {'feet': feet.groupby('group').size().to_dict(), 'subjects': feet.groupby('group').subject.nunique().to_dict()}
    for group, g in feet.groupby('group'):
        result[group] = dict(
            alarms_per_foot={det: with_interval(g, lambda f, det=det: f[f'{det}_alarms'].mean(), rng) for det in DETECTORS},
            z_sd={f'{cell}_{r}cm': round(float(np.sqrt(g[f'{cell}_z2_{r}'].sum() / g[f'{cell}_n_{r}'].sum()
                                                        - (g[f'{cell}_z_{r}'].sum() / g[f'{cell}_n_{r}'].sum()) ** 2)), 4)
                  for cell in ['d_learned', 'd_adaptive'] for r in radii},
            scale_tracks_residual_spearman=round(float(stats.spearmanr(g.d_predicted_scale, g.d_abs_residual)[0]), 4))

    # Secondary: the contralateral foot's share, log MAE ratio of d to c per subject, R2 against R0 + R1.
    subjects = feet.groupby(['subject', 'group'])[['c_abs_error_2.5', 'd_abs_error_2.5']].mean().reset_index()
    subjects['log_ratio'] = np.log(subjects['d_abs_error_2.5'] / subjects['c_abs_error_2.5'])

    def r2_minus_rest(f):
        return f[f.group == 'R2'].log_ratio.mean() - f[f.group != 'R2'].log_ratio.mean()
    result['secondary_log_ratio_R2_minus_R0R1'] = with_interval(subjects, r2_minus_rest, rng)
    result['secondary_log_ratio_by_group'] = subjects.groupby('group').log_ratio.mean().round(4).to_dict()
    out.write_text(json.dumps(result, indent=1))
    print('saved', out)


if __name__ == '__main__':
    main(REPO / 'results/external.json')
