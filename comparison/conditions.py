"""The comparison under the conditions of lesions/conditions.py, at +2 degC (comparison.criteria.AMPLITUDE) with
located credit on INAOE: each detector's catch, and with its person-resampled interval the two-foot model minus the
strongest two-foot rule, the one-foot model minus the best one-foot rule, and the two-foot model minus the one-foot
model; under a cooled territory, which holds no lesion, the lesion-free alarm rate.

  mirrored warmth  the stored build (share 0) and each mirrored build, at the stored lesion-free thresholds
  cut feet         each cut build, its thresholds set on the cut lesion-free feet, beside the stored build read on the
                   same lesions (uncut)
  flat other foot  the two-foot mode on the stored build minus the same mode on the flat build, each at its own
                   lesion-free thresholds, on the same lesions: what the mode takes from the other foot's temperatures
  cooled territory each detector's share of lesion-free people alarmed with the territory cooled on the right foot or on
                   both, at the stored lesion-free thresholds, beside the stored share

Reads the stored tables and the condition builds and writes results/conditions.json:
    uv run python -m comparison.conditions --tables <stored build> --conditions <dir of lesions.conditions>
"""
import argparse
import json
from pathlib import Path


from comparison import criteria as C
from comparison import filters as F
from lesions import conditions as L

RESULTS = Path('results/conditions.json')


def readouts(table):
    entry = C.credits(table)[f'{C.AMPLITUDE:g}']
    return dict(catch=entry['catch']['located'],
                two_foot_model_minus_strongest_rule=entry['two_foot_rules_located']['all'],
                one_foot_model_minus_best_rule=entry['gap']['located']['all'],
                two_foot_model_minus_one_foot_model=entry['two_foot_minus_one_foot']['located']['all'])


def mirrored_warmth(stored, folder, recipes):
    out = {'0': readouts(stored[L.kept(stored).to_numpy()])}
    for share in L.MIRROR_SHARES:
        out[f'{share:g}'] = readouts(C.tables(folder / f'mirror_{share:g}', recipes))
    return out


def cut_feet(stored, folder, recipes):
    out = {}
    for cut in L.CUTS:
        uncut = stored[L.kept(stored, L.CUT_ZONES[cut]).to_numpy()]
        out[cut] = dict(lesions=int((uncut.read == 'lesion').sum()),
                        cut=readouts(C.tables(folder / f'cut_{cut}', recipes)),
                        uncut=readouts(uncut))
    return out


def flat_other_foot(stored, folder, recipes):
    """The two-foot mode minus itself on the flat build (registered as the detector 'flat'), its lesions and lesion-free
    reads matched by foot, zone and draw."""
    flat = C.tables(folder / 'flat_other_foot', recipes)
    match = ['foot', 'read', 'zone', 'k']
    official = stored[L.kept(stored).to_numpy()]
    flat = flat[[*match, *[c for c in flat.columns if c.startswith('net_')]]].rename(columns=lambda c: c.replace('net_', 'flat_', 1))
    scores = official[[*F.KEY, 'read', 'zone', 'k']].merge(flat, on=match, validate='one_to_one').drop(columns=['read', 'zone', 'k'])
    free, lesions = F.units_and_lesions(official, scores, {'flat': 'final'})
    return C.located_gap(free, lesions, 'final', ['flat'])


def cooled_territory(stored, folder, recipes):
    free = C.free_units(stored, 'INAOE')
    thresholds = {detector: C.detector_thresholds(free, C.SHARE, detector) for detector in C.DETECTORS}
    out = {}
    for name in L.COOLINGS:
        cooled = C.free_units(C.tables(folder / f'cooled_{name}', recipes), 'INAOE')
        out[name] = {d: dict(stored=C.fires(free, t).mean(), cooled=C.fires(cooled, t).mean()) for d, t in thresholds.items()}
    return out


def conditions(tables, folder, recipes=C.ALARM):
    stored = C.tables(tables, recipes)
    return C.plain({'mirrored warmth': mirrored_warmth(stored, folder, recipes),
                    'cut feet': cut_feet(stored, folder, recipes),
                    'flat other foot': flat_other_foot(stored, folder, recipes),
                    'cooled territory': cooled_territory(stored, folder, recipes)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tables', type=Path, default=C.TABLES)
    parser.add_argument('--conditions', type=Path, required=True)
    args = parser.parse_args()
    RESULTS.write_text(json.dumps(conditions(args.tables, args.conditions), indent=1) + '\n')
    print('wrote', RESULTS)
