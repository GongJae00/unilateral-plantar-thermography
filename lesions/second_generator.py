"""A second lesion law, written independently of the first one (lesions/field.py, lesions/hotspots.py). The model is trained on
warm spots of the first one's bioheat physics, so its lead over the clinical rules is read again on lesions drawn from
other physics. lesions/build.py places, adds and reads them as any others, at the same centers as the main comparison's.

One lesion is one inflamed tissue volume under the sole (physical units; the ranges are configs/lesions.json's
'second_generator'):
  kernel        steady Pennes bioheat in a half-space of tissue, k lap(theta) - w c theta + q = 0, with an insulated skin
                (image source): the surface rise from a point source of depth d at in-plane distance rho is
                g = exp(-R / Lp) / R, R = sqrt(rho^2 + d^2), Lp = sqrt(k / (w c)) the perfusion length. The surface is
                insulated because the Biot number h Lp / k, about 10 W/m2K * 0.01 m / 0.45 W/mK = 0.2, is far below 1. Lp is
                log-uniform over lp_mm: at the conductivity of dermis, 0.445 W/mK, its ends are a perfusion of 4.6e-3 and
                0.5e-3 1/s, inside the range of Chanmugam 2012's Table 1 (PMC4574910), from resting fat, 0.08e-3, to an
                inflammatory lesion, 6.95e-3.
  depth         a lesion's depth scale is log-uniform over depth_mm, from the dermis to the bone under a metatarsal head, and
                each sub-source's depth is max(min_depth_mm, scale exp(N(0, depth_jitter^2))). Depth sets the spread: a lone
                point source has its half-peak radius near sqrt(3) d when Lp >> d.
  extent        K sub-sources, K uniform on n_sources, with in-plane offsets N(0, diag(sa^2, sb^2)) rotated by phi uniform on
                (0, pi); sa log-uniform over spread_mm, sa / sb uniform over aspect; their weights log-normal with SD
                weight_sd, normalized to sum to 1. Sizes follow van Netten 2013's ulcer and callus regions (1.2 cm2, 0.6-1.8
                cm2), one callus of theirs across three metatarsal heads (elongated), and Oe 2017's warm area spreading beyond
                a callus (larger).
  peak          the rise sum_i w_i g_i is kept on the foot's tissue, cut where the tissue ends and not led around a toe gap, and
                scaled to a maximum of 1. There is no callus and no camera.
"""
import numpy as np

from data.inaoe import MM_PER_CSV_PIXEL
from lesions.field import CONFIG

SETTINGS = CONFIG['second_generator']
PARAMETERS = ['n_sources', 'spread_mm', 'law_aspect', 'depth_mm', 'lp_mm']     # the draws a build's rows record
PIXEL_CM2 = (MM_PER_CSV_PIXEL / 10) ** 2


def log_uniform(rng, low, high):
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def lesion_spec(zone, rng):
    """One lesion's parameters, the same law in every zone: the sub-sources' offsets_mm, depths_mm and weights, and the
    PARAMETERS they were drawn by (depth_mm is the depth scale)."""
    n_sources = int(rng.integers(SETTINGS['n_sources'][0], SETTINGS['n_sources'][1] + 1))
    spread_mm = log_uniform(rng, *SETTINGS['spread_mm'])
    minor_spread_mm = spread_mm / rng.uniform(*SETTINGS['aspect'])
    angle = rng.uniform(0, np.pi)
    offsets = rng.normal(size=(n_sources, 2)) * [spread_mm, minor_spread_mm]
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    offsets = offsets @ rotation.T
    if n_sources == 1:
        offsets[:] = 0.0                       # a lone source sits at the drawn center
    depth_mm = log_uniform(rng, *SETTINGS['depth_mm'])
    depths = np.maximum(SETTINGS['min_depth_mm'], depth_mm * np.exp(rng.normal(0, SETTINGS['depth_jitter'], n_sources)))
    weights = np.exp(rng.normal(0, SETTINGS['weight_sd'], n_sources))
    lp_mm = log_uniform(rng, *SETTINGS['lp_mm'])
    return dict(offsets_mm=offsets, depths_mm=depths, weights=weights / weights.sum(),
                n_sources=n_sources, spread_mm=spread_mm, law_aspect=spread_mm / minor_spread_mm, depth_mm=depth_mm, lp_mm=lp_mm)


def surface_rise(shape, center, spec):
    """The kernel's unscaled surface rise on an image of `shape`; the sub-sources' offsets are (row, column) mm around the
    center pixel."""
    rows, cols = np.mgrid[0:shape[0], 0:shape[1]]
    y = (rows - center[0]) * MM_PER_CSV_PIXEL
    x = (cols - center[1]) * MM_PER_CSV_PIXEL
    field = np.zeros(shape)
    for (dy, dx), depth, weight in zip(spec['offsets_mm'], spec['depths_mm'], spec['weights']):
        distance = np.sqrt((y - dy) ** 2 + (x - dx) ** 2 + depth ** 2)
        field += weight * np.exp(-distance / spec['lp_mm']) / distance
    return field


def shape_measures(warming, tissue):
    """The warming's half-peak area (cm2), its aspect (from the second moments of its pixels, each a unit square), and its
    edge: the equivalent radius at a quarter of the peak minus that at three quarters, in mm and as a share of the half-peak
    radius (0.77 for a Gaussian, 1.73 for a lone shallow point source)."""
    above = {p: tissue & (warming >= p * warming[tissue].max()) for p in (0.25, 0.5, 0.75)}
    radius_mm = {p: np.sqrt(a.sum() * PIXEL_CM2 / np.pi) * 10 for p, a in above.items()}
    rows, cols = np.nonzero(above[0.5])
    second_moments = np.cov(rows, cols, bias=True) + np.eye(2) / 12
    small, large = np.linalg.eigvalsh(second_moments)
    edge_mm = radius_mm[0.25] - radius_mm[0.75]
    return dict(half_peak_cm2=above[0.5].sum() * PIXEL_CM2, half_peak_aspect=float(np.sqrt(large / small)),
                edge_width_mm=edge_mm, edge_spread=edge_mm / radius_mm[0.5])


def lesion_field(spec, temp, mask, tissue, center, site, pixel_mm, rng):
    """(warming with peak 1 on the foot, no cooling, the warming's shape), in the form of lesions.field.lesion_field."""
    warming = np.where(tissue, surface_rise(tissue.shape, center, spec), 0.0)
    warming = warming * (1.0 / warming[tissue].max())
    return warming, 0.0, shape_measures(warming, tissue)
