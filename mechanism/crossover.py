"""Where the left-right and learned branches cross, predicted from hotspot-free quantities (records/pooled_contrast_spec.json).

To first order a branch detects a hotspot of amplitude A at 90% sensitivity when A g = z* + z_0.9: z* is its threshold
at 0.5 false peaks per control foot and g the standardised rise per degC at the best candidate of the hotspot's zone.
For the left-right contrast evidence (detection.footprint), g is each template's correlation with the unit hotspot
divided by the template's hotspot-free SD, taken over the bank, with its median over control feet and sites; it uses
the hotspot's shape and hotspot-free feet only, no inserted hotspot is scored. The learned branch's first-order MDA is
that of mechanism.summary (results/mechanism.json factors; s5/shape_predictions.json for the 1.5 cm Gaussian). Written
to s5/crossover_CG.csv, which mechanism.summary reads.

    python -m mechanism.crossover
"""

import numpy as np
import pandas as pd
from scipy import stats

from data.inaoe import load
from detection.alarms import TOLERANCES_CM
from detection.detector import contrast_foot, lattice_points
from detection.footprint import FOOTPRINTS, unit_shape
from detection.insert import HS, hotspot_profiles, site_centre
from reference.crossfit import EXPERIMENTS

RUNS = EXPERIMENTS / 's5'
SOURCES = [(1.0, 3.0), ('gauss1.5', 3.0), (2.0, 3.0), (3.0, 3.0)]
POSITIONS_SEED = 20261004


def main():
    pairs, scale = load()
    null = dict(np.load(RUNS / 'null_maps.npz'))
    points = lattice_points(null)
    controls = np.where(pairs['group'] == 'CG')[0]
    profiles = hotspot_profiles([1.0, 2.0, 3.0], [3.0], ['gauss1.5'])
    feet = {i: contrast_foot(i, pairs, scale, points[i], profiles) for i in controls}
    sd = {t: [np.concatenate([f['null'][t][n] for f in feet.values()]).std() for n in range(len(FOOTPRINTS))] for t in TOLERANCES_CM}
    gains = {(str(source), t): [] for source, _ in SOURCES for t in TOLERANCES_CM}
    for i, f in feet.items():
        for s, site in enumerate(HS['sites']):
            centre = site_centre(site, f['region'], *f['scale'], np.random.default_rng([POSITIONS_SEED, i, s]))
            for source, depth in SOURCES:
                h = unit_shape(centre, source, depth, HS['site_layers'][site], *f['scale'], f['mask'], profiles)
                zone = (h >= 0.5)[f['candidates'][:, 0], f['candidates'][:, 1]]
                for t in TOLERANCES_CM:
                    gains[str(source), t].append(max((b.T @ h[f['region']])[zone].max(initial=-np.inf) / s for b, s in zip(f['bank'], sd[t])))
    thresholds = pd.read_csv(RUNS / 'detector_two_foot_CG.csv')
    thresholds = thresholds[(thresholds['resample'] == -1) & (thresholds.level == 0.5)].drop_duplicates('detector').set_index('detector').threshold
    rows = [dict(source=source, tolerance=t, threshold=thresholds[f'pooled_contrast{t:g}'], median_gain=np.median(g),
                 first_order_mda=(thresholds[f'pooled_contrast{t:g}'] + stats.norm.ppf(0.9)) / np.median(g))
            for (source, t), g in gains.items()]
    out = RUNS / 'crossover_CG.csv'
    pd.DataFrame(rows).to_csv(out, index=False)
    print('saved', out)


if __name__ == '__main__':
    main()
