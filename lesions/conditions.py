"""Four conditions the planted lesions are read under, each a build derived from the reported lesions build that keeps INAOE's
lesion-free reads and its lesion reads at RISE.

  mirrored warmth  the other foot warm at the lesion's mirrored site, as when pre-ulcerative warming is bilateral or the
                   other foot is inflamed at the same site. The other foot's read gains mirror_share times the lesion's
                   own rise (the lesion read minus the foot's lesion-free read, on the cells both cover), so share 1 is
                   the same lesion on both feet. The other foot is otherwise unchanged, read on the target's cells:
                   its own outline, callus and blur are not simulated again.
  cut feet         a minor amputation of the great toe or of all toes: the cut cells leave the foot (temperature 0, as
                   outside any foot) and the lesions planted in the cut zones leave the build.
  flat other foot  the other foot's temperatures replaced by their mean over its outline, the outline kept: the input of
                   the two-foot reading without the other foot's temperature pattern, read over the same region at the same
                   toe alarm rate, so the two-foot reading of the reported build minus that of this one is what it takes from
                   that pattern.
  cooled territory the posterior tibial territory (the medial calcaneal and both plantar angiosomes, INAOE's own
                   masks of the foot: about four fifths of the sole, all but the lateral heel) cooled by COOLING_DEGC
                   on average on the right foot or on both, as in peripheral arterial disease, each foot's other-foot
                   plane being its partner's read, cooled with it. A lesion keeps its rise over the skin around it, though
                   a foot short of blood may warm less when it is inflamed.

Mirrored warmth leaves the lesion-free reads, and so the thresholds, as they were; the other conditions set theirs on their
own lesion-free feet. The builds are written by

    uv run python -m lesions.conditions --out <dir> [--source <lesions build>]

as <dir>/mirror_0.5, mirror_1, cut_hallux, cut_toes, flat_other_foot, cooled_one_foot and cooled_both_feet, each holding
rows.csv and cache/ (as lesions/build.py writes them). Their rule statistics and the model's outputs in its two readings,
which comparison.conditions reads, are written by

    OMP_NUM_THREADS=1 uv run python -m detectors.rules --tables <dir>/<condition>
    uv run python -m alarm.score --reading two_foot|one_foot --tables <dir>/<condition>
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from data.inaoe import ANGIOSOMES, REPORTED
from layer.atlas import GRID
from layer.cells import TOE_ROWS, inaoe_pairs
from lesions.build import RISE, stored_cells

MIRROR_SHARES = [0.5, 1.0]
CUT_ZONES = {'hallux': {'hallux'}, 'toes': {'hallux', 'toes2_5'}}
HALLUX_COLS = int(round(0.4 * GRID[1]))    # the great toe's share of the toe rows' width
COOLING_DEGC = 2.0          # the low end of how much colder an obstructed limb is than the other limb (Nam et al. 2024, Int Wound J 21:e14431)
COOLING_SIGMA_CM = 1.5      # the cooled field's edge
POSTERIOR_TIBIAL = ['MCA', 'MPA', 'LPA']
COOLINGS = {'one_foot': {'R'}, 'both_feet': {'L', 'R'}}    # the sides cooled


def cut_cells(cut):
    """The atlas cells a minor amputation removes: the great toe, or all five toes."""
    cells = np.zeros(GRID, bool)
    if cut == 'hallux':
        cells[:TOE_ROWS, :HALLUX_COLS] = True
    else:
        cells[:TOE_ROWS] = True
    return cells


def stored_rows(source, cut_zones=()):
    """The rows, as written, of INAOE's lesion-free reads and of its lesion reads at RISE outside the cut zones."""
    rows = pd.read_csv(source / 'rows.csv', keep_default_na=False, low_memory=False)
    at_rise = (rows.read == 'lesion') & (pd.to_numeric(rows.amplitude, errors='coerce') == RISE) & ~rows.zone.isin(cut_zones)
    return rows[(rows.dataset == 'INAOE') & ((rows.read == 'free') | at_rise)].copy()


def derived_build(source, folder, rows, arrays):
    """rows.csv and cache/ of the given reads, the lesion-free read first: each foot's cache holds the reads' stored
    temp, mask, zone and cm, with the arrays that arrays(stored cache, the reads' stored rows, foot) gives in their place."""
    (folder / 'cache').mkdir(parents=True, exist_ok=True)
    new_rows = []
    for foot, part in rows.groupby('foot'):
        stored = stored_cells(source, int(foot))
        part = part.sort_values('read', key=lambda r: r != 'free')
        old = part.cache_row.astype(int).to_numpy()
        carried = {name: stored[name][old] for name in ('temp', 'mask', 'zone', 'cm')}
        np.savez_compressed(folder / 'cache' / f'INAOE_{int(foot):03d}.npz', **carried | arrays(stored, old, foot))
        new_rows.append(part.assign(cache_row=np.arange(len(old))))
    pd.concat(new_rows).to_csv(folder / 'rows.csv', index=False)


def mirrored_build(source, folder, mirror_share):
    def arrays(stored, old, foot):
        free = old[0]
        other_temp, other_mask = stored['ref_temp'][stored['ref'][free]], stored['ref_mask'][stored['ref'][free]]
        rises = [np.where(stored['mask'][row] & stored['mask'][free], stored['temp'][row] - stored['temp'][free], 0) for row in old[1:]]
        return dict(ref=np.arange(len(old)), ref_temp=np.stack([other_temp] + [other_temp + mirror_share * rise for rise in rises]).astype(np.float32),
                    ref_mask=np.repeat(other_mask[None], len(old), 0))
    derived_build(source, folder, stored_rows(source), arrays)


def cut_build(source, folder, cut):
    def arrays(stored, old, foot):
        mask = stored['mask'][old] & ~cut_cells(cut)
        return dict(temp=np.where(mask, stored['temp'][old], 0).astype(np.float32), mask=mask, ref=np.arange(len(old)),
                    ref_temp=stored['ref_temp'][stored['ref'][old]], ref_mask=stored['ref_mask'][stored['ref'][old]])
    derived_build(source, folder, stored_rows(source, CUT_ZONES[cut]), arrays)


def flat_build(source, folder):
    def arrays(stored, old, foot):
        flat = [np.where(mask, temp[mask].mean(), 0) for temp, mask in zip(stored['ref_temp'], stored['ref_mask'])]
        return dict(ref=stored['ref'][old], ref_temp=np.stack(flat).astype(np.float32), ref_mask=stored['ref_mask'])
    derived_build(source, folder, stored_rows(source), arrays)


def posterior_tibial(pairs):
    return pairs['angio'][:, [ANGIOSOMES.index(a) for a in POSTERIOR_TIBIAL]].any(1) & pairs['mask']


def cooling_field(valid, territory, cm):
    """-COOLING_DEGC over the territory with a Gaussian edge: its indicator smoothed by COOLING_SIGMA_CM and divided by
    the smoothed foot, so the edge does not fade at the outline, zero off the foot, and scaled so that the territory's
    mean is exactly -COOLING_DEGC."""
    sigma = (COOLING_SIGMA_CM / cm[0], COOLING_SIGMA_CM / cm[1])
    inside, foot = ndimage.gaussian_filter(territory.astype(float), sigma), ndimage.gaussian_filter(valid.astype(float), sigma)
    smooth = np.divide(inside, foot, out=np.zeros_like(inside), where=valid)
    return (-COOLING_DEGC * smooth / smooth[territory].mean()).astype(np.float32)


def cooled_build(source, folder, sides):
    """The reads with the cooling field on the feet of the given sides, each foot's other-foot plane being its partner's
    lesion-free read with the partner's field. The fields are drawn on the stored pairs, whose outlines and cell sizes are
    the stored lesion-free reads'."""
    rows = stored_rows(source)
    free = rows[rows.read == 'free']
    pairs, scale = inaoe_pairs()
    territory = posterior_tibial(pairs)
    fields = {foot: cooling_field(pairs['mask'][foot], territory[foot], scale[foot]) for foot in free.foot[free.side.isin(sides)]}
    partner = {}
    for foot, other in free.groupby('unit').foot.agg(list):
        partner[foot], partner[other] = other, foot

    def arrays(stored, old, foot):
        other = stored['ref'][old[:1]]
        return dict(temp=(stored['temp'][old] + stored['mask'][old] * fields.get(foot, 0)).astype(np.float32), ref=np.zeros(len(old), int),
                    ref_temp=(stored['ref_temp'][other] + fields.get(partner[foot], 0)).astype(np.float32),
                    ref_mask=stored['ref_mask'][other])
    derived_build(source, folder, rows, arrays)


def condition_builds(source, out):
    for share in MIRROR_SHARES:
        mirrored_build(source, out / f'mirror_{share:g}', share)
    for cut in CUT_ZONES:
        cut_build(source, out / f'cut_{cut}', cut)
    flat_build(source, out / 'flat_other_foot')
    for name, sides in COOLINGS.items():
        cooled_build(source, out / f'cooled_{name}', sides)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=REPORTED / 'lesions')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    condition_builds(args.source, args.out)
