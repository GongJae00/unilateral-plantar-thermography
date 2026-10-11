"""Does the influence map predict the detection of lesion shapes it was never shown? (records/shape_spec.json)

predict: for each test shape of detection.hotspots.TEST_SHAPES, the retention of every reference at every hole radius
from its influence map (mechanism.influence --test-shapes, no hotspot inserted), and from it, with the hotspot-free
noise and thresholds, the first-order MDA and the best hole radius (mechanism.summary.first_order_mda). Run, and its
output hashed, before any test shape is inserted.
evaluate: the predicted retention against that measured by inserting the shapes (mechanism.retention --test-shapes),
and the predicted MDA and order of the references against the MDA measured by detection.mda on detection.insert
--test-shapes.

    python -m mechanism.shapes predict
    python -m mechanism.shapes evaluate
"""

import argparse
import json

import numpy as np
import pandas as pd
from scipy import stats

from detection.hotspots import TEST_SHAPES
from detection.summary import CENSOR, FLOOR, interval
from mechanism.summary import INFLUENCE_REFERENCES, PRIMARY, RUNS, adaptive_thresholds, first_order_mda, noise_and_retention_frame
from reference.holes import REPO

PREDICTIONS = RUNS / 'shape_predictions.json'


def predict():
    influence = pd.read_csv(RUNS / 'influence_shapes_CG.csv')
    z_star = adaptive_thresholds()
    result = {}
    for shape in TEST_SHAPES:
        h = float(influence.drop_duplicates(['foot', 'site'])[f'h_{shape}'].median())
        predicted = first_order_mda(noise_and_retention_frame(influence, f'leak_{shape}'), h, z_star)
        result[shape] = dict(h=round(h, 4), mda={m: round(p['mda'], 4) for m, p in predicted.items()},
                             best_radius={m: p['best_radius'] for m, p in predicted.items()},
                             order=sorted(predicted, key=lambda m: predicted[m]['mda']))
    PREDICTIONS.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


def evaluate(out):
    predictions = json.loads(PREDICTIONS.read_text())
    influence = pd.read_csv(RUNS / 'influence_shapes_CG.csv')
    measured = pd.read_csv(RUNS / 'retention_shapes_CG.csv')
    keys = ['foot', 'site', 'radius', 'mean']
    runs = pd.read_csv(RUNS / 'mda_shapes_CG.csv')
    runs = runs[runs.level == PRIMARY]
    mda = runs[runs['resample'] == -1].set_index(['detector', 'size']).mda
    resampled = runs[runs['resample'] >= 0].assign(censored=lambda f: f.mda.clip(FLOOR, CENSOR)).groupby(['detector', 'size']).censored
    z_star = adaptive_thresholds()
    result = {}
    for shape, predicted in predictions.items():
        joined = (influence[keys + [f'leak_{shape}']].merge(measured[measured['size'] == shape][keys + ['retention', 'sigma_degC']], on=keys)
                  .assign(predicted=lambda f: 1 - f[f'leak_{shape}']))
        retention = {f'{m}_{radius:g}cm': dict(r=round(float(np.corrcoef(g.predicted, g.retention)[0, 1]), 4),
                                               median_abs_error=round(float((g.predicted - g.retention).abs().median()), 4))
                     for (m, radius), g in joined.groupby(['mean', 'radius']) if m != 'a'}
        # The best radius on the measured retention, with the same noise and thresholds.
        measured_best = first_order_mda(joined.rename(columns={'retention': 'rho'}), predicted['h'], z_star)
        measured_mda = {m: float(mda[f'{m}_adaptive', shape]) for m in INFLUENCE_REFERENCES}
        result[shape] = dict(
            retention=retention,
            best_radius=dict(predicted=predicted['best_radius'], measured={m: p['best_radius'] for m, p in measured_best.items()}),
            mda=dict(predicted=predicted['mda'], measured={m: round(v, 4) for m, v in measured_mda.items()},
                     measured_interval={m: interval(resampled.get_group((f'{m}_adaptive', shape))) for m in INFLUENCE_REFERENCES},
                     measured_over_predicted={m: round(measured_mda[m] / predicted['mda'][m], 4) for m in INFLUENCE_REFERENCES}),
            order=dict(predicted=predicted['order'], measured=sorted(measured_mda, key=measured_mda.get),
                       kendall_tau=round(float(stats.kendalltau([predicted['mda'][m] for m in INFLUENCE_REFERENCES],
                                                                [measured_mda[m] for m in INFLUENCE_REFERENCES]).statistic), 4)))
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('step', choices=['predict', 'evaluate'])
    if parser.parse_args().step == 'predict':
        predict()
    else:
        evaluate(REPO / 'results/shapes.json')
