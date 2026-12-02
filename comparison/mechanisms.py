"""The comparison on the lesions of lesions/mechanisms.py, per mechanism at +2 degC (comparison.criteria.AMPLITUDE) with
located credit on INAOE, every detector at the rule's alarm rate on the build's lesion-free persons: each detector's
catch, and with its person-resampled interval the two-foot model minus the strongest two-foot rule, the one-foot model
minus the best one-foot rule, and the two-foot model minus the one-foot model. A whole-foot condition (infection,
osteomyelitis, Charcot) warms the foot away from the lesion's centre too, so located credit is the strict reading for it.

Reads the build's tables and writes results/mechanisms.json:
    uv run python -m comparison.mechanisms --tables <dir of lesions.mechanisms>
"""
import argparse
import json
from pathlib import Path

from comparison import criteria as C
from lesions.mechanisms import MECHANISMS

RESULTS = Path('results/mechanisms.json')
DETECTORS = ['final', 'one_net', *C.PLACED_RULES, *C.RULES]


def mechanism_readouts(directory, recipes=C.ALARM):
    table = C.tables(directory, recipes)
    free, lesions = C.free_units(table, 'INAOE'), C.lesion_reads(table, 'INAOE', C.AMPLITUDE)
    groups = {m: (lesions.mechanism == m).to_numpy() for m in MECHANISMS}
    share = lambda units: C.SHARE
    caught = C.alarms(free, lesions, C.SHARE, DETECTORS, credit='located')
    return dict(catch={m: {d: float(c[group].mean()) for d, (_, c) in caught.items()} for m, group in groups.items()},
                two_foot_model_minus_strongest_rule=C.comparison(free, lesions, share, groups, 'final', C.RULES, credit='located'),
                one_foot_model_minus_best_rule=C.comparison(free, lesions, share, groups, 'one_net', C.PLACED_RULES, credit='located'),
                two_foot_model_minus_one_foot_model=C.comparison(free, lesions, share, groups, 'final', ['one_net'], credit='located'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tables', type=Path, required=True)
    a = parser.parse_args()
    RESULTS.write_text(json.dumps(C.plain(mechanism_readouts(a.tables)), indent=1) + '\n')
    print('wrote', RESULTS)
