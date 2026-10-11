"""Score likelihood candidates for the U-Net's predictive distribution on hotspot-free hole centres.

The predictive distribution is the equal-weight mixture over seeds; for Student-t the stored
variance is the squared scale. Reported per candidate: log predictive density, CRPS (Monte Carlo),
MAE of the mixture mean, and calibration of the probability integral transform mapped to z:
coverage of the central 50/90/99% intervals and the rate of |z| > 3 (0.27% if calibrated).
Candidates are the `<name>_mean` keys of the input, in file order; the first is the reference.
Tables are given overall and by region, radius and fold. Differences from the reference candidate
get a subject-level bootstrap interval, because centres within a foot are correlated. The tail rate decides the choice,
because the tail sets the false-alarm rate. The input holds one `<candidate>_mean/_var/_df` set per candidate, each
fitted by reference.crossfit with the same folds, seeds and holes.

    python -m reference.likelihoods
"""

import argparse

import numpy as np
import pandas as pd
from scipy import stats

from reference.crossfit import EXPERIMENTS
from reference.holes import REGION_NAMES

N_BOOT = 2000


def score(d, lik, rng):
    y = d['target']
    mean, var, df = d[f'{lik}_mean'], d[f'{lik}_var'], d[f'{lik}_df']
    comp = stats.t(np.where(np.isinf(df), 1e6, df), loc=mean, scale=np.sqrt(var))
    pit = comp.cdf(y[:, None]).mean(1)
    z = stats.norm.ppf(np.clip(pit, 1e-9, 1 - 1e-9))
    k = rng.integers(mean.shape[1], size=(len(y), 100))
    draws = comp.rvs(random_state=rng, size=(100, *mean.shape)).transpose(1, 0, 2)[np.arange(len(y))[:, None], np.arange(100), k]
    return pd.DataFrame(dict(logp=np.log(comp.pdf(y[:, None]).mean(1)),
                             crps=np.abs(draws - y[:, None]).mean(1) - 0.5 * np.abs(draws[:, :50] - draws[:, 50:]).mean(1),
                             mae=np.abs(mean.mean(1) - y), cover50=np.abs(z) < 0.674, cover90=np.abs(z) < 1.645,
                             cover99=np.abs(z) < 2.576, tail3=np.abs(z) > 3))


def main(path, out):
    d = np.load(path)
    candidates = [k[:-5] for k in d.files if k.endswith('_mean')]
    reference = candidates[0]
    rng = np.random.default_rng(0)
    keys = pd.DataFrame(dict(region=pd.Series(d['region']).map(REGION_NAMES), radius=d['radius'], fold=d['fold'][d['foot']],
                             subject=d['subject'][d['foot']]))
    scores = {name: score(d, name, rng) for name in candidates}
    metrics = list(scores[reference].columns)
    tables = {}
    for by in [None, 'region', 'radius', 'fold']:
        rows = []
        for lik, s in scores.items():
            frame = pd.concat([keys, s], axis=1)
            for level, g in ([('all', frame)] if by is None else frame.groupby(by)):
                rows.append(dict(candidate=lik, **{by or 'set': level}, **g[metrics].mean().to_dict()))
        tables[by or 'all'] = pd.DataFrame(rows)
        print(tables[by or 'all'].round(4).to_string(index=False), '\n')

    subjects, idx = np.unique(keys.subject, return_inverse=True)
    sums = {name: np.stack([np.bincount(idx, s[m].astype(float), len(subjects)) for m in metrics], 1) for name, s in scores.items()}
    n = np.bincount(idx, minlength=len(subjects)).astype(float)
    boot = rng.integers(len(subjects), size=(N_BOOT, len(subjects)))
    rows = []
    for lik in candidates[1:]:
        diff = sums[lik] - sums[reference]
        point = diff.sum(0) / n.sum()
        draws = np.stack([diff[b].sum(0) / n[b].sum() for b in boot])
        lo, hi = np.percentile(draws, [2.5, 97.5], 0)
        rows += [dict(contrast=f'{lik} - {reference}', metric=m, diff=p, lo=a, hi=b) for m, p, a, b in zip(metrics, point, lo, hi)]
    tables['vs_reference'] = pd.DataFrame(rows)
    print(tables['vs_reference'].round(4).to_string(index=False))
    if out:
        pd.concat([t.assign(table=name) for name, t in tables.items()]).to_json(out, orient='records', indent=1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--centres', default=EXPERIMENTS / 'stage1/s3_likelihoods.npz')
    parser.add_argument('--out', default=EXPERIMENTS / 'stage1/s3_likelihoods_summary.json')
    args = parser.parse_args()
    main(args.centres, args.out)
