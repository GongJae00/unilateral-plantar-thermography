"""The comparison on the altered feet of lesions/altered_feet.py, on INAOE at RISE: each detector's located share, both leads and the
model with both feet minus the model with one.

  mirrored warmth  the test build (share 0) and each mirrored build
  cut feet         each cut build, its thresholds set on the cut lesion-free feet, beside the test build read on the same
                   lesions (uncut)
  cooled territory the territory cooled on the right foot or on both: each detector's share of lesion-free people alarmed at
                   the reported thresholds, beside the reported share, and the comparison with the thresholds set again on
                   the cooled lesion-free feet; first the territory's share of a foot's cells, the median over the feet

Writes results/altered_feet.json:
    uv run python -m comparison.altered_feet
"""
import json
from pathlib import Path

import numpy as np

from comparison import criteria as C
from data.inaoe import REPORTED
from layer.cells import inaoe_pairs
from lesions import altered_feet as L
from lesions.build import RISE

RESULTS = Path('results/altered_feet.json')


def readouts(table):
    free, lesions = C.free_units(table), C.lesion_reads(table)
    return dict(located={d: C.located_share(found, lesions) for d, found in C.located_by(free, lesions, C.DETECTORS).items()},
                **{reading: C.lead(free, lesions, reading, rules) for reading, rules in C.RULES.items()},
                second_foot=C.lead(free, lesions, 'two_foot', ['one_foot']))


def mirrored_warmth(reported, folder):
    return {'0': readouts(reported)} | {f'{share:g}': readouts(C.tables(folder / f'mirror_{share:g}')) for share in L.MIRROR_SHARES}


def cut_feet(reported, folder):
    out = {}
    for cut, zones in L.CUT_ZONES.items():
        uncut = reported[~reported.zone.isin(zones)]
        out[cut] = dict(lesions=(uncut.read == 'lesion').sum(), cut=readouts(C.tables(folder / f'cut_{cut}')), uncut=readouts(uncut))
    return out


def cooled_territory(reported, folder):
    free = C.free_units(reported)
    thresholds = {detector: C.detector_thresholds(free, detector) for detector in C.DETECTORS}
    pairs, feet = inaoe_pairs()[0], reported.foot[reported.read == 'free']
    out = dict(share_of_foot=np.median((L.posterior_tibial(pairs).sum((1, 2)) / pairs['mask'].sum((1, 2)))[feet]))
    for name in L.COOLINGS:
        table = C.tables(folder / f'cooled_{name}')
        cooled = C.free_units(table)
        out[name] = dict(alarm_rate={d: dict(reported=C.fires(free, t).mean(), cooled=C.fires(cooled, t).mean()) for d, t in thresholds.items()},
                         **readouts(table))
    return out


def altered_readouts(directory, folder):
    table = C.tables(directory)
    reported = table[(table.dataset == 'INAOE') & ((table.read == 'free') | (table.rise_c == RISE) & (table.condition == 'pre_ulcer'))]
    return C.plain({'mirrored warmth': mirrored_warmth(reported, folder), 'cut feet': cut_feet(reported, folder),
                    'cooled territory': cooled_territory(reported, folder)})


if __name__ == '__main__':
    RESULTS.write_text(json.dumps(altered_readouts(REPORTED / 'test', REPORTED / 'altered_feet'), indent=1) + '\n')
    print('wrote', RESULTS)
