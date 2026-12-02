"""The comparison on the lesions of lesions/mechanisms.py, per mechanism at RISE on INAOE: each detector's located share, both
leads, and the model with both feet minus the model with one. A whole-foot condition (infection, osteomyelitis,
Charcot) warms the foot away from the lesion's center too, so locating it is the strict reading.

Writes results/mechanisms.json:
    uv run python -m comparison.mechanisms
"""
import json
from pathlib import Path

from comparison import criteria as C
from data.inaoe import REPORTED
from lesions.mechanisms import MECHANISMS

RESULTS = Path('results/mechanisms.json')


def mechanism_readouts(directory):
    table = C.tables(directory)
    free, lesions = C.free_units(table, 'INAOE'), C.lesion_reads(table)
    groups = {m: (lesions.mechanism == m).to_numpy() for m in MECHANISMS}
    found = C.located_by(free, lesions, C.DETECTORS)
    return C.plain(dict(located={m: {d: f[group].mean() for d, f in found.items()} for m, group in groups.items()},
                        **C.leads(free, lesions, groups), second_foot=C.comparison(free, lesions, groups, 'two_foot', ['one_foot'])))


if __name__ == '__main__':
    RESULTS.write_text(json.dumps(mechanism_readouts(REPORTED / 'mechanisms'), indent=1) + '\n')
    print('wrote', RESULTS)
