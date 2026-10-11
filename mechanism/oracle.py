"""The leak-free oracle.

Every hole-based reference keeps its hotspot-free prediction while the observed temperature carries the
hotspot, so nothing leaks into the prediction (retention 1) and the noise and null thresholds are
unchanged. Comparing oracle and actual MDA isolates what leakage costs each detector, and whether the
contralateral share's growth with lesion size survives without leakage (then it comes from left-right
sharing at coarse scales, mechanism.scales) or vanishes (then it comes from the larger holes that leakage forces).
The pixel rules and the prewhitened filter use no hole, so their statistics are copied from the actual run.
"""

import argparse

import numpy as np
import pandas as pd

from data.inaoe import load
from detection.insert import foot_geometry, hotspot_profiles
from detection.zmap import CELLS, PREDICTIVE, cells_in, centre_table, fit_null, zscore
from reference.crossfit import EXPERIMENTS


def main(null_path, insertions_path, out, seed):
    data, scale = load()
    null = dict(np.load(null_path))
    foot = null['foot']
    at_all = centre_table(data, scale, null)
    fit = fit_null(null['target'], null, at_all, null['group'][foot] == 'CG')
    actual = pd.read_csv(insertions_path)
    profiles = hotspot_profiles(sorted(actual['size'].unique()), sorted(actual.depth.unique()))
    cells = cells_in(null)
    predictions = {key: v for key, v in null.items() if key in {m for m, _ in cells} or key.split('_')[0] in PREDICTIVE}
    rows = []
    for i in np.unique(actual.foot):
        k_foot = np.where(foot == i)[0]
        lattice_rows = np.stack([null['row'][k_foot], null['col'][k_foot], null['radius'][k_foot]], 1)
        for ins in foot_geometry(i, data['mask'][i], data['ref_mask'][i], lattice_rows, *scale[i], profiles, seed):
            zone = k_foot[ins['zone']]
            pred = {key: v[zone] for key, v in predictions.items()}
            at = {key: v[zone] for key, v in at_all.items()}
            h_at = ins['h'][null['row'][zone], null['col'][zone]]
            for amp in actual.amplitude.unique():
                record = dict(foot=i, site=ins['site'], size=ins['size'], depth=ins['depth'], amplitude=amp,
                              centre_row=ins['centre'][0], centre_col=ins['centre'][1])
                for cell in cells:
                    record['_'.join(cell)] = zscore(fit, cell, null['target'][zone] + amp * h_at, pred, at).max()
                rows.append(record)
        print('foot', i, flush=True)
    oracle = pd.DataFrame(rows)
    # Hole-based cells take the oracle's primary statistic; their sensitivity variants (<cell>@...) are not recomputed
    # and are dropped. Hole-free statistics are copied. The hotspot centre is a merge key, so a run drawn with another
    # seed does not merge.
    hole_based = {'_'.join(cell) for cell in CELLS}
    hole_free = [c for c in actual.columns if c.split('@')[0] not in hole_based]
    merged = actual[hole_free].merge(oracle, on=['foot', 'site', 'size', 'depth', 'amplitude', 'centre_row', 'centre_col'])
    merged.to_csv(out, index=False)
    print('saved', out, len(merged))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--null', default=EXPERIMENTS / 's5/null_maps.npz')
    parser.add_argument('--insertions', default=EXPERIMENTS / 's5/insertions_CG.csv')
    parser.add_argument('--out', default=EXPERIMENTS / 's5/oracle_CG.csv')
    parser.add_argument('--seed', type=int, default=20261004)
    args = parser.parse_args()
    main(args.null, args.insertions, args.out, args.seed)
