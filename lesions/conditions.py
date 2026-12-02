"""Three conditions the planted lesions are read under besides the stored build, each a build derived from it that keeps
INAOE's lesion-free reads and its +2 degC lesion reads (RISE).

  mirrored warmth  the other foot warm at the lesion's mirrored site, as when pre-ulcerative warming is bilateral or the
                   other foot is inflamed at the same site. The other foot's read gains mirror_share times the lesion's
                   own rise (the lesion read minus the foot's lesion-free read, on the cells both cover), so share 1 is
                   the same lesion on both feet. The other foot is otherwise the stored one, read on the target's cells:
                   its own outline, callus and blur are not simulated again.
  cut feet         a minor amputation of the great toe or of all toes: the cut cells leave the foot (temperature 0, as
                   outside any foot) and the lesions planted in the cut zones leave the build.
  flat other foot  the other foot's temperatures replaced by their mean over its outline, the outline kept: the input of
                   the two-foot mode without the other foot's temperature pattern, read over the same region at the same
                   toe share, so the two-foot mode on the stored build minus the mode here is what it takes from that
                   pattern.

The lesion-free reads keep their thresholds under mirrored warmth; cut feet and the flat other foot set theirs on their
own lesion-free feet.
    PYTHONPATH=. uv run python -m lesions.conditions --source <stored build> --out <dir>
writes <dir>/mirror_0.5, mirror_1, cut_hallux, cut_toes and flat_other_foot, each holding rows.csv, cache/ (as lesions/build.py writes
them) and malh12_sessions.csv (empty: INAOE only). The rule statistics and the net's readouts in both modes are written by
    PYTHONPATH=. OMP_NUM_THREADS=1 uv run python -m comparison.rules --tables <dir>/<condition>
    PYTHONPATH=. uv run python -m alarm.score --mode two_foot|one_foot --tables <dir>/<condition>
and comparison.conditions reads them.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data.inaoe import GRID
from layer.cells import TOE_ROWS

RISE = 2.0
MIRROR_SHARES = [0.5, 1.0]
CUTS = ['hallux', 'toes']
CUT_ZONES = {'hallux': {'hallux'}, 'toes': {'hallux', 'toes2_5'}}
HALLUX_COLS = int(round(0.4 * GRID[1]))    # the great toe's share of the toe rows' width


def cut_cells(cut):
    """The atlas cells a minor amputation removes: the great toe, or all five toes."""
    cells = np.zeros(GRID, bool)
    if cut == 'hallux':
        cells[:TOE_ROWS, :HALLUX_COLS] = True
    else:
        cells[:TOE_ROWS] = True
    return cells


def kept(rows, cut_zones=()):
    """INAOE's lesion-free reads and its +RISE lesion reads outside the cut zones."""
    lesion = (rows.read == 'lesion') & (pd.to_numeric(rows.amplitude, errors='coerce') == RISE)
    return (rows.dataset == 'INAOE') & ((rows.read == 'free') | (lesion & ~rows.zone.isin(cut_zones)))


def derived_build(source, folder, cut_zones, arrays):
    """rows.csv and cache/ of the kept reads, the lesion-free read first: each foot's cache holds the reads' stored
    temp, mask, zone and cm, with the arrays that arrays(stored cache, the reads' stored rows) gives in their place."""
    rows = pd.read_csv(source / 'rows.csv', keep_default_na=False, low_memory=False)
    rows = rows[kept(rows, cut_zones)].copy()
    (folder / 'cache').mkdir(parents=True, exist_ok=True)
    new_rows = []
    for foot, part in rows.groupby('foot'):
        stored = dict(np.load(source / 'cache' / f'INAOE_{int(foot):03d}.npz'))
        part = part.sort_values('read', key=lambda r: r != 'free')
        old = part.cache_row.astype(int).to_numpy()
        carried = {name: stored[name][old] for name in ('temp', 'mask', 'zone', 'cm')}
        np.savez_compressed(folder / 'cache' / f'INAOE_{int(foot):03d}.npz', **carried | arrays(stored, old))
        new_rows.append(part.assign(cache_row=np.arange(len(old))))
    pd.concat(new_rows).to_csv(folder / 'rows.csv', index=False)
    pd.DataFrame(dict(name=[], session=[])).to_csv(folder / 'malh12_sessions.csv', index=False)


def mirrored_build(source, folder, mirror_share):
    def arrays(stored, old):
        free = old[0]
        other_temp, other_mask = stored['ref_temp'][stored['ref'][free]], stored['ref_mask'][stored['ref'][free]]
        rises = [np.where(stored['mask'][row] & stored['mask'][free], stored['temp'][row] - stored['temp'][free], 0) for row in old[1:]]
        return dict(ref=np.arange(len(old)), ref_temp=np.stack([other_temp] + [other_temp + mirror_share * rise for rise in rises]).astype(np.float32),
                    ref_mask=np.repeat(other_mask[None], len(old), 0))
    derived_build(source, folder, (), arrays)


def cut_build(source, folder, cut):
    def arrays(stored, old):
        mask = stored['mask'][old] & ~cut_cells(cut)
        return dict(temp=np.where(mask, stored['temp'][old], 0).astype(np.float32), mask=mask, ref=np.arange(len(old)),
                    ref_temp=stored['ref_temp'][stored['ref'][old]], ref_mask=stored['ref_mask'][stored['ref'][old]])
    derived_build(source, folder, CUT_ZONES[cut], arrays)


def flat_build(source, folder):
    def arrays(stored, old):
        flat = [np.where(mask, temp[mask].mean(), 0) for temp, mask in zip(stored['ref_temp'], stored['ref_mask'])]
        return dict(ref=stored['ref'][old], ref_temp=np.stack(flat).astype(np.float32), ref_mask=stored['ref_mask'])
    derived_build(source, folder, (), arrays)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    for share in MIRROR_SHARES:
        mirrored_build(args.source, args.out / f'mirror_{share:g}', share)
    for cut in CUTS:
        cut_build(args.source, args.out / f'cut_{cut}', cut)
    flat_build(args.source, args.out / 'flat_other_foot')
