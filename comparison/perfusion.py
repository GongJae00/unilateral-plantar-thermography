"""The comparison on the lesions whose peak inflamed skin could make, on INAOE: those that need at most INFLAMED times the
dermis's resting perfusion (lesions/perfusion.py), the ratio of the mean laser Doppler fluxes of inflamed and normal skin
that Newton et al. measured in the tuberculin reaction (Int J Microcirc Clin Exp 1996).

  first_order  the finite volumes of lesions/perfusion.py against the Fourier solution that plants the lesions, both to first
               order, for the round sources of SOURCES: their peaks' ratio and the largest difference of their profiles within
               PROFILE_M, as a share of the peak. A wider and deeper source, as some of the heel's, differs by up to 5 % at the
               peak, which a lesion's map is scaled to, since the plane repeats after 25.6 cm and the volumes end at 11 cm
  by_rise      at each peak rise, the share of the lesions within that perfusion, and both leads on them

Writes results/perfusion.json:
    uv run python -m comparison.perfusion
"""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from comparison import criteria as C
from data.inaoe import REPORTED
from lesions import hotspots as H
from lesions.field import N_FINE, X_COL, X_ROW, surface_rise, with_callus
from lesions.perfusion import LESION, RADII, RISES, skin_rises

RESULTS = Path('results/perfusion.json')
INFLAMED = 10.5
WITHIN = (INFLAMED - 1) * H.DERMIS[1]      # 1/s, the rise above the resting dermis
PROFILE_M = 0.04
SOURCES = dict(diameter_cm=(0.6, 1.0, 2.0, 4.0), depth_mm=(1.0, 3.0, 6.0), callus_mm=(0.0, 1.5), site=tuple(H.SITES))


def first_order(diameter_cm, depth_mm, callus_mm, site):
    """(ratio of the two solutions' peaks, largest difference of their profiles) for one round source."""
    thick_mm = min(2.0, 2 * depth_mm - 0.6)
    source = np.exp(-np.log(2) * (np.hypot(X_ROW, X_COL) / (diameter_cm / 200)) ** 2)
    plane = surface_rise(source, depth_mm + callus_mm, thick_mm, with_callus(H.SITES[site], callus_mm), np.ones_like(source))
    fourier = np.interp(RADII, X_COL[0, N_FINE // 2:], plane[N_FINE // 2, N_FINE // 2:])
    volumes, _ = skin_rises(diameter_cm, depth_mm, thick_mm, callus_mm, site, [])
    return volumes[0] / fourier[0], np.abs(volumes / volumes[0] - fourier / fourier[0])[RADII < PROFILE_M].max()


def at_rise(table, free, needs, rise):
    lesions = C.lesion_reads(table, rise)
    within = lesions[LESION].merge(needs, on=LESION, how='left', validate='one_to_one')[f'{rise:g}'].to_numpy() <= WITHIN
    return dict(share=within.mean()) | C.leads(free, lesions, dict(within=within))


def perfusion_readouts(directory):
    ratios, differences = zip(*(first_order(*source) for source in itertools.product(*SOURCES.values())))
    table, needs = C.tables(directory), pd.read_csv(directory / 'perfusion.csv')
    free = C.free_units(table, 'INAOE')
    return C.plain(dict(first_order=dict(sources=len(ratios), peak_ratio=[min(ratios), max(ratios)], profile=max(differences)),
                        by_rise={f'{rise:g}': at_rise(table, free, needs, rise) for rise in RISES}))


if __name__ == '__main__':
    RESULTS.write_text(json.dumps(perfusion_readouts(REPORTED / 'lesions'), indent=1) + '\n')
    print('wrote', RESULTS)
