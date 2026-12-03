"""The perfusion rise that a planted lesion's peak needs. lesions/field.py warms the skin to first order in the perfusion rise
dw, where the blood gives its heat to tissue still at its resting temperature, and sets the peak in degC afterwards. The
tissue that has warmed takes up less heat, so the peak needs a larger dw. Here the rise T' above the resting tissue is solved
with that term, the second on the left,

    -div(k grad T') + (w + dw s) rho c T' = dw s rho c D theta(z),        k dT'/dz = h T' at the skin,

for a round Gaussian source s of the lesion's diameter, depth, thickness and callus, in the layers of lesions/hotspots.py and
with the resting deficit D theta(z) of lesions/field.py, as finite volumes about the source's axis. T' is proportional to D.
The lesion's own shape, skin and camera enter through its dw_per_degc, the first-order rise per degC of peak.

Adds perfusion.csv to the tables of a lesions build, one row per lesion: the perfusion rise (1/s) that each of RISES needs.
    OMP_NUM_THREADS=1 uv run python -m lesions.perfusion --tables <lesions build> [--workers 16]
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from lesions import hotspots as H
from lesions.build import RISE, stored_reads
from lesions.field import CONFIG, deficit_profile, with_callus

RISES = CONFIG['amplitudes_c']
LESION = ['foot', 'zone', 'k']
SOURCE = ['diameter_cm', 'depth_mm', 'thick_mm', 'callus_mm']
PERFUSION_RISES = np.array([0.25, 0.5, 1, 2, 4, 7, 10.5, 15, 22, 35, 60, 100]) * 1e-3     # 1/s, at which the peak is solved


def spaced(fine_to, step, to, growth):
    """Cell edges from 0 in equal steps to fine_to and then growing steps past `to`, in meters."""
    edges = list(np.arange(0, fine_to + step / 2, step))
    while edges[-1] < to:
        step *= growth
        edges.append(edges[-1] + step)
    return np.array(edges)


R_EDGES = spaced(30e-3, 0.5e-3, 110e-3, 1.12)
RADII = (R_EDGES[1:] + R_EDGES[:-1]) / 2


def depth_edges(layers, low, high):
    """Cell edges in depth, finest down to the source, with the layers' boundaries and the source's two faces among them."""
    faces = np.r_[np.cumsum([t for _, _, t in layers[:-1]]), low, high]
    edges = spaced(8e-3 + max(high - 6e-3, 0), 0.25e-3, 60e-3, 1.15)
    return np.unique(np.r_[0, edges[np.abs(edges[:, None] - faces).min(1) > 0.08e-3], faces])


def skin_rises(diameter_cm, depth_mm, thick_mm, callus_mm, site, perfusion_rises):
    """The skin's rise on RADII per kelvin of skin deficit: (to first order, per unit perfusion rise; with the warmed tissue's
    term, at each of perfusion_rises)."""
    layers = with_callus(H.SITES[site], callus_mm)
    middle = (depth_mm + callus_mm) / 1000
    low, high = max(middle - thick_mm / 2000, 0.3e-3), middle + thick_mm / 2000
    edges = depth_edges(layers, low, high)
    z, dz, area = (edges[1:] + edges[:-1]) / 2, np.diff(edges), np.pi * np.diff(R_EDGES ** 2)
    layer = np.searchsorted(np.cumsum([0.0] + [t for _, _, t in layers[:-1]]), z, side='right') - 1
    k, w = (np.array([layers[i][quantity] for i in layer]) for quantity in (0, 1))
    volume = area[:, None] * dz
    cell = np.arange(volume.size).reshape(volume.shape)

    to_skin = 1 / (1 / H.H_SURFACE + dz[0] / (2 * k[0]))                                      # W/m2K from the first cell's middle to the air
    down = area[:, None] / (dz[:-1] / (2 * k[:-1]) + dz[1:] / (2 * k[1:]))
    outward = (2 * np.pi * R_EDGES[1:-1] / np.diff(RADII))[:, None] * (k * dz)
    losses = volume * w * H.RHO_C_BLOOD
    losses[:, 0] += area * to_skin
    resting = sp.diags(losses.ravel()).tocsc()
    for one, other, conductance in ((cell[:, :-1], cell[:, 1:], down), (cell[:-1], cell[1:], outward)):
        ends = sp.csc_matrix((np.r_[np.ones(one.size), -np.ones(one.size)], (np.tile(np.arange(one.size), 2), np.r_[one.ravel(), other.ravel()])),
                             shape=(one.size, cell.size))
        resting = resting + ends.T @ sp.diags(conductance.ravel()) @ ends

    shape = np.exp(-np.log(2) * (RADII / (diameter_cm / 200)) ** 2)[:, None] * ((z > low) & (z < high))
    exchange = (volume * shape * H.RHO_C_BLOOD).ravel()
    heat = exchange * np.tile(deficit_profile(layers, z), len(RADII))
    skin = lambda matrix, source: splu(matrix.tocsc()).solve(source).reshape(volume.shape)[:, 0] * to_skin / H.H_SURFACE
    return skin(resting, heat), np.array([skin(resting + sp.diags(dw * exchange), dw * heat) for dw in perfusion_rises])


def needed(lesion):
    """The perfusion rise (1/s) that each of RISES needs for one lesion, inf beyond the largest of PERFUSION_RISES."""
    first_order, rises = skin_rises(*(lesion[name] for name in SOURCE), 'heel' if lesion['zone'] == 'heel' else 'forefoot', PERFUSION_RISES)
    peaks = rises[:, 0] / first_order[0] / lesion['dw_per_degc']
    return {name: lesion[name] for name in LESION} | dict(zip(map('{:g}'.format, RISES), np.interp(RISES, np.r_[0, peaks], np.r_[0, PERFUSION_RISES], right=np.inf)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tables', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    reads = stored_reads(args.tables)
    lesions = reads[(reads.read == 'lesion') & (reads.dataset == 'INAOE') & (reads.amplitude == RISE)]
    with Pool(args.workers) as pool:
        rows = pool.map(needed, lesions[[*LESION, *SOURCE, 'dw_per_degc']].to_dict('records'), chunksize=8)
    pd.DataFrame(rows).to_csv(args.tables / 'perfusion.csv', index=False)
    print('wrote', args.tables / 'perfusion.csv')
