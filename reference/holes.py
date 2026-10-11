"""Where the reference predicts: holes of fixed physical radius around lattice centres, and the foot regions.

Every reference sees the same hole, an ellipse whose semi-axes are radius / grid_row_cm and radius / grid_col_cm of
the foot, around a lattice centre on pixels covered by both feet (records/full_foot_zmap.json). The prediction is read
at the hole's centre pixel.
"""

import json
from pathlib import Path

import numpy as np
from scipy import ndimage

REPO = Path(__file__).resolve().parents[1]
SPEC = json.loads((REPO / 'records/full_foot_zmap.json').read_text())
RADII_CM = SPEC['hole_radius_cm']
TOE_ROWS = 26
EDGE_PX = 3


def holes(mask, centres, radius_cm, row_cm, col_cm):
    """(n, H, W) holes inside the foot mask around grid centres (n, 2). `mask` is one foot (H, W) or one per hole;
    `radius_cm`, `row_cm` and `col_cm` are scalars or one per hole."""
    centres = np.asarray(centres)
    rr, cc = np.ogrid[:mask.shape[-2], :mask.shape[-1]]
    r0, c0, radius, rcm, ccm = (np.reshape(v, (-1, 1, 1)) for v in (centres[:, 0], centres[:, 1], radius_cm, row_cm, col_cm))
    return (((rr - r0) * rcm / radius) ** 2 + ((cc - c0) * ccm / radius) ** 2 <= 1) & mask


def lattice(mask, ref_mask, stride=SPEC['lattice_stride_grid_px']):
    """Hole centres: a regular grid over pixels covered by both feet."""
    sr, sc = stride
    rr, cc = np.where(mask & ref_mask)
    keep = (rr % sr == sr // 2) & (cc % sc == sc // 2)
    return np.stack([rr[keep], cc[keep]], 1)


REGION_NAMES = {0: 'toe_end', 1: 'edge_band', 2: 'interior'}


def regions(mask):
    """0 toe end, 1 edge band, 2 interior (definitions in records/full_foot_zmap.json)."""
    label = np.full(mask.shape, 2)
    label[~ndimage.binary_erosion(mask, iterations=EDGE_PX)] = 1
    label[:TOE_ROWS] = 0
    return np.where(mask, label, -1)
