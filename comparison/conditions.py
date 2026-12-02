"""The comparison under the two conditions of lesions/conditions.py, at +2 degC (comparison.criteria.AMPLITUDE) with
located credit on INAOE: each detector's catch, and with its person-resampled interval the two-foot model minus the
strongest two-foot rule, the one-foot model minus the best one-foot rule, and the two-foot model minus the one-foot
model.

  mirrored warmth  the stored build (share 0) and each mirrored build, at the stored lesion-free thresholds
  cut feet         each cut build, its thresholds set on the cut lesion-free feet, beside the stored build read on the
                   same lesions (uncut)

Reads the stored tables and the condition builds and writes results/conditions.json:
    uv run python -m comparison.conditions --tables <stored build> --conditions <dir of lesions.conditions>
"""
import argparse
import json
from pathlib import Path

from comparison import criteria as C
from lesions import conditions as L

RESULTS = Path('results/conditions.json')


def readouts(table):
    entry = C.credits(table)[f'{C.AMPLITUDE:g}']
    return dict(catch=entry['catch']['located'],
                two_foot_model_minus_strongest_rule=entry['two_foot_rules_located']['all'],
                one_foot_model_minus_best_rule=entry['gap']['located']['all'],
                two_foot_model_minus_one_foot_model=entry['two_foot_minus_one_foot']['located']['all'])


def conditions(tables, folder, recipes=C.ALARM):
    stored = C.tables(tables, recipes)
    mirrored = {'0': readouts(stored[L.kept(stored).to_numpy()])}
    for share in L.MIRROR_SHARES:
        mirrored[f'{share:g}'] = readouts(C.tables(folder / f'mirror_{share:g}', recipes))

    cut_feet = {}
    for cut in L.CUTS:
        uncut = stored[L.kept(stored, L.CUT_ZONES[cut]).to_numpy()]
        cut_feet[cut] = dict(lesions=int((uncut.read == 'lesion').sum()),
                             cut=readouts(C.tables(folder / f'cut_{cut}', recipes)),
                             uncut=readouts(uncut))
    return C.plain({'mirrored warmth': mirrored, 'cut feet': cut_feet})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tables', type=Path, default=C.TABLES)
    parser.add_argument('--conditions', type=Path, required=True)
    args = parser.parse_args()
    RESULTS.write_text(json.dumps(conditions(args.tables, args.conditions), indent=1) + '\n')
    print('wrote', RESULTS)
