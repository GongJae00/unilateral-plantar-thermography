"""The comparison when the other foot is warm at the lesion's mirrored site by a share of the lesion's rise (lesions/planting/mirrored_warmth.py),
on INAOE's pre-ulcerative lesions at RISE, 0 being the test build. Per share, both leads and
what the other foot adds to the model.

Writes results/mirrored_warmth.json:
    uv run python -m comparison.performance.mirrored_warmth
"""
import json
from pathlib import Path

from comparison import criteria as C
from data.sets.inaoe import REPORTED
from lesions.planting.mirrored_warmth import SHARES

RESULTS = Path('results/mirrored_warmth.json')


def mirrored_readouts(directory, mirrored):
    tables = {0: C.tables(directory)} | {share: C.tables(mirrored / f'{share:g}') for share in SHARES}
    of_share = lambda free, lesions: C.overall_leads(free, lesions) | dict(second_foot=C.second_foot(free, lesions))
    return C.plain({f'{share:g}': of_share(C.free_units(table), C.lesion_reads(table)) for share, table in tables.items()})


if __name__ == '__main__':
    RESULTS.write_text(json.dumps(mirrored_readouts(REPORTED / 'test', REPORTED / 'mirrored_warmth'), indent=1) + '\n')
    print('wrote', RESULTS)
