"""The pre-ulcerative lesions of the main comparison with the other foot warm at the mirrored site, as when pre-ulcerative warming is
bilateral or the other foot is inflamed at the same site. The other foot gains SHARES of the lesion's rise, the lesion read minus the
foot's lesion-free read on the cells both cover, so that a share of 1 is the same lesion on both feet. It is otherwise unchanged and read
on the target's cells: its own outline, callus and blur are not simulated again. The lesion-free reads, and so every threshold, stay.

Derived from the test build:
    uv run python -m lesions.planting.mirrored_warmth --out <dir> [--source <lesions build>]
writes <dir>/0.5 and <dir>/1, each holding rows.csv and cache/ as lesions/planting/build.py writes them. The rules' statistics and the model's
outputs on them, which comparison/performance/mirrored_warmth.py reads, are written by
    OMP_NUM_THREADS=1 uv run python -m detectors.rules --tables <dir>/<share>
    uv run python -m alarm.score --tables <dir>/<share>
"""
import argparse
from pathlib import Path

import numpy as np

from data.sets.inaoe import REPORTED
from lesions.planting.build import main_reads, main_rows, stored_cells, stored_reads

SHARES = [0.5, 1.0]


def mirrored_build(source, folder, share):
    (folder / 'cache').mkdir(parents=True, exist_ok=True)
    rows = main_rows(stored_reads(source))
    for foot, reads in main_reads(rows).items():
        cells = stored_cells(source, foot, reads=reads)
        temp, mask = cells['temp'], cells['mask']
        rise = np.where(mask & mask[0], temp - temp[0], 0)        # over the lesion-free read, the first
        np.savez_compressed(folder / 'cache' / f'INAOE_{foot:03d}.npz', **cells | dict(
            ref=np.arange(len(reads)), ref_temp=(cells['ref_temp'][0] + share * rise).astype(np.float32), ref_mask=np.repeat(cells['ref_mask'][:1], len(reads), 0)))
    rows.assign(cache_row=rows.groupby('foot').cache_row.rank().astype(int) - 1).to_csv(folder / 'rows.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=REPORTED / 'test')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    for share in SHARES:
        mirrored_build(args.source, args.out / f'{share:g}', share)
