"""A second lesion law, written apart from the first one (lesions/simulation/law.py, lesions/simulation/heat.py), on which no model is trained. The
model's training lesions share the physics of the main comparison's, so its lead over the clinical rules is read again on
lesions drawn from other physics.

One lesion is one inflamed tissue volume under the sole (physical units; the ranges are configs/lesions.json's
'second_simulation'):
  kernel        steady Pennes bioheat in a half-space of tissue, k lap(theta) - w c theta + q = 0, with an insulated skin
                (image source): the surface rise from a point source of depth d at in-plane distance rho is
                g = exp(-R / Lp) / R, R = sqrt(rho^2 + d^2), Lp = sqrt(k / (w c)) the perfusion length. The surface is
                insulated because the Biot number h Lp / k, about 10 W/m2K * 0.01 m / 0.45 W/mK = 0.2, is far below 1. Lp is
                log-uniform over lp_mm: at the conductivity of dermis, 0.445 W/mK, its ends are a perfusion of 4.6e-3 and
                0.5e-3 1/s, inside the range of Chanmugam 2012's Table 1 (PMC4574910), from resting fat, 0.08e-3, to an
                inflammatory lesion, 6.95e-3.
  depth         a lesion's depth scale is log-uniform over depth_mm, from under the dermis to the bone under a metatarsal
                head, and each sub-source's depth is max(min_depth_mm, scale exp(N(0, depth_jitter^2))).
  extent        K sub-sources, K uniform on n_sources, with in-plane offsets N(0, diag(sa^2, sb^2)) rotated by phi uniform on
                (0, pi); sa log-uniform over spread_mm, sa / sb uniform over aspect; their weights log-normal with SD
                weight_sd, normalized to sum to 1. The ranges give widths at half of the peak of 1.4 to 3.8 cm, the published
                lesions' (configs/lesions.json, pre_ulcer), over one or a few peaks.
  peak          the rise sum_i w_i g_i is kept on the foot's tissue, cut where the tissue ends and not led around a toe gap, and
                scaled to a maximum of 1. There is no callus, no camera and no greatest perfusion.
"""
import numpy as np

from lesions.simulation.law import CONFIG

SETTINGS = CONFIG['second_simulation']
PARAMETERS = ['n_sources', 'spread_mm', 'aspect', 'depth_mm', 'lp_mm']     # the draws a build's rows record


def log_uniform(rng, low, high):
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def draw_lesion(rng):
    """One lesion's parameters, the same law in every zone: the sub-sources' offsets_mm, depths_mm and weights, and the
    PARAMETERS they were drawn by (depth_mm is the depth scale)."""
    n_sources, spread_mm, aspect = int(rng.integers(*SETTINGS['n_sources'], endpoint=True)), log_uniform(rng, *SETTINGS['spread_mm']), rng.uniform(*SETTINGS['aspect'])
    angle = rng.uniform(0, np.pi)
    offsets = rng.normal(size=(n_sources, 2)) * [spread_mm, spread_mm / aspect] @ np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    depth_mm = log_uniform(rng, *SETTINGS['depth_mm'])
    depths = np.maximum(SETTINGS['min_depth_mm'], depth_mm * np.exp(rng.normal(0, SETTINGS['depth_jitter'], n_sources)))
    weights = np.exp(rng.normal(0, SETTINGS['weight_sd'], n_sources))
    return dict(offsets_mm=offsets, depths_mm=depths, weights=weights / weights.sum(),
                n_sources=n_sources, spread_mm=spread_mm, aspect=aspect, depth_mm=depth_mm, lp_mm=log_uniform(rng, *SETTINGS['lp_mm']))


def warmth(lesion, tissue, center, pixel_mm):
    """The lesion's surface rise with peak 1 on an image; the sub-sources' offsets are (row, column) mm around the center pixel."""
    rows, cols = np.indices(tissue.shape)
    rise = np.zeros(tissue.shape)
    for (down, across), depth, weight in zip(lesion['offsets_mm'], lesion['depths_mm'], lesion['weights']):
        distance = np.sqrt(((rows - center[0]) * pixel_mm - down) ** 2 + ((cols - center[1]) * pixel_mm - across) ** 2 + depth ** 2)
        rise += weight * np.exp(-distance / lesion['lp_mm']) / distance
    return np.where(tissue, rise, 0.0) / rise[tissue].max()
