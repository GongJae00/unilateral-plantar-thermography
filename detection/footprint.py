"""Footprint-matched evidence: a residual map read over the footprint that a lesion of a given width leaves in it.

Each reference fails at the scale where its own error lives, and each is read with the footprint its residual carries.
The misregistration-tolerant left-right difference (detection.alarms.tolerant_difference) holds a lesion as its surface
shape, buried in misregistration noise at fine scales and in the feet's offset at the scale of the foot; it is read
after removing the foot's mean difference, with the lesion's footprint made zero-mean locally, so the statistic sees
local contrast (records/pooled_contrast_spec.json). A reference's standardised residual over holes holds a lesion as
its shape at each hole's centre less what that hole's prediction absorbed; through the reference's influence maps
(mechanism.influence) that pattern is dz_j = (s(p_j) - J_j . s) / sigma_j, and it is read with that forward-model
footprint (records/onefoot_union_spec.json). Templates are unit-norm; each statistic is divided by its SD on
hotspot-free control feet, and the evidence at a lattice point is the larger over the template bank.
"""

import numpy as np
from scipy import ndimage

from detection import hotspots as H
from detection.alarms import tolerant_difference

FOOTPRINTS = [(1.0, 3.0), (3.0, 3.0)]   # the template bank: 1 and 3 cm sources at 3 mm


def unit_shape(centre, source, depth, layer, row_cm, col_cm, mask, profiles):
    """Surface rise of a unit-amplitude hotspot of the given source and depth centred at a grid point, inside the mask."""
    layers, stretch = profiles[source, depth]
    return H.insert(np.zeros(mask.shape), centre, 1.0, layers[layer], row_cm, col_cm, stretch) * mask


def layer_of(point, shape):
    """The sole's layer model at a grid point: the heel from three quarters of the grid's length down, else the forefoot."""
    return 'heel' if point[0] >= 0.75 * shape[0] else 'forefoot'


def contrast_templates(candidates, region, mask, row_cm, col_cm, profiles):
    """Per footprint of the bank, a (region pixels, candidates) array of unit-norm templates that read local contrast:
    the footprint at each candidate minus its Gaussian blur at twice the half-maximum radius (measured on the footprint
    at the first candidate), then minus its mean over the region."""
    bank = []
    for source, depth in FOOTPRINTS:
        shapes = [unit_shape(tuple(q), source, depth, layer_of(q, mask.shape), row_cm, col_cm, mask, profiles) for q in candidates]
        radius_px = np.sqrt((shapes[0] >= 0.5).sum() * row_cm * col_cm / np.pi) / np.array([row_cm, col_cm])
        t = np.stack([(h - ndimage.gaussian_filter(h, 2 * radius_px))[region] for h in shapes], 1)
        t = t - t.mean(0)
        bank.append(t / np.linalg.norm(t, axis=0))
    return bank


def contrast_difference(temp, ref_temp, ref_mask, region, tolerance_cm, row_cm, col_cm):
    """The misregistration-tolerant left-right difference over the region's pixels, minus its mean, the feet's offset."""
    d = tolerant_difference(temp, ref_temp, ref_mask, tolerance_cm, row_cm, col_cm)[region]
    return d - d.mean()


def forward_templates(candidates, centres, J, sigma, mask, row_cm, col_cm, profiles, absorption=True):
    """Per footprint of the bank, a (holes, candidates) array of unit-norm forward-model templates: the change
    (s(p_j) - J_j . s) / sigma_j that a unit hotspot of that footprint centred at each candidate leaves in the
    standardised residual of hole j (centres: (holes, 2) grid points; J: (holes, H * W) influence maps; sigma: degC per
    unit z). Without `absorption`, the direct template s(p_j) / sigma_j, the control that ignores what holes absorb."""
    flat = centres[:, 0] * mask.shape[1] + centres[:, 1]
    bank = []
    for source, depth in FOOTPRINTS:
        shapes = np.stack([unit_shape(tuple(q), source, depth, layer_of(q, mask.shape), row_cm, col_cm, mask, profiles).ravel()
                           for q in candidates], 1)
        t = (shapes[flat] - J @ shapes) / sigma[:, None] if absorption else shapes[flat] / sigma[:, None]
        bank.append(t / np.linalg.norm(t, axis=0))
    return bank


def evidence(correlations, sd):
    """The footprint-matched statistic at each candidate: the larger over the bank of each template's correlation with
    the residual (template.T @ residual, one array per footprint) divided by that template's hotspot-free SD. A hotspot
    of amplitude A adds A times its own correlation with each template, so callers can pass null + A * gain."""
    return np.max([c / s for c, s in zip(correlations, sd)], 0)
