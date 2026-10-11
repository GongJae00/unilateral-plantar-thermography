"""Synthetic plantar hotspots: the surface shape of a buried heat source in a layered sole.

Steady Pennes perturbation per 2-D Fourier mode kappa, layer i: k_i (T'' - kappa^2 T) - w_i rho_b c_b T = -q(z).
Each layer has decay rate mu_i = sqrt(kappa^2 + w_i rho_b c_b / k_i). Admittances (outgoing flux / T)
are carried through the layers; a unit source at depth d gives T(d) = 1 / (Y_up + Y_down), which is then
propagated to the skin. The source is a Gaussian disc of given FWHM, uniform over a thickness of
min(3 mm, 2d - 1 mm) about d. Only the surface shape is used: amplitude is set separately as the peak
surface rise, so the generator decides width, not strength.
"""

import numpy as np
from scipy.special import j0

RHO_C_BLOOD = 4.0e6
H_SURFACE = 8.0
KAPPA = np.linspace(0, 3000, 3001)[1:]
RADIUS_M = np.linspace(0, 0.06, 601)

# Shapes never used to fit or tune anything, for testing predictions made from influence maps (mechanism.shapes):
# a Gaussian source between the evaluated sizes, an annular source, and a 1 cm source elongated along the foot.
TEST_SHAPES = {'gauss1.5': dict(source_fwhm_cm=1.5), 'ring': dict(source_fwhm_cm=0.5, ring_radius_cm=1.0),
               'elongated': dict(source_fwhm_cm=1.0, stretch=2.5)}

# (conductivity W/m/K, perfusion 1/s, thickness m); the last layer is semi-infinite.
EPIDERMIS = (0.21, 0.0, 0.6e-3)
DERMIS = (0.45, 1.1e-3, 1.5e-3)
SITES = {
    'forefoot': [EPIDERMIS, DERMIS, (0.21, 0.0036e-3, 10e-3), (0.60, 0.3e-3, np.inf)],
    'heel': [EPIDERMIS, DERMIS, (0.21, 0.0036e-3, 17e-3), (0.75, 0.0, np.inf)],
}


def split(layers, depth):
    """Layers as (k, w, thickness) slabs from the skin down, with an interface inserted at the source depth.
    Returns the slabs above the source and those below (the last below is semi-infinite)."""
    above, below, top = [], [], 0.0
    for k, w, t in layers:
        bottom = top + t
        if bottom <= depth:
            above.append((k, w, t))
        elif top >= depth:
            below.append((k, w, t))
        else:
            above.append((k, w, depth - top))
            below.append((k, w, bottom - depth))
        top = bottom
    return above, below


def mu(k, w):
    return np.sqrt(KAPPA ** 2 + w * RHO_C_BLOOD / k)


def through(y, k, w, t):
    """Admittance seen across a slab of thickness t whose far side has admittance y."""
    km, th = k * mu(k, w), np.tanh(mu(k, w) * t)
    return km * (y + km * th) / (km + y * th)


def transfer(depth, layers, h=H_SURFACE):
    """Skin temperature per Fourier mode for a unit point source at the given depth (m)."""
    above, below = split(layers, depth)
    y_up = [np.full_like(KAPPA, h)]
    for k, w, t in above:
        y_up.append(through(y_up[-1], k, w, t))
    k_n, w_n, _ = below[-1]
    y_down = k_n * mu(k_n, w_n)
    for k, w, t in reversed(below[:-1]):
        y_down = through(y_down, k, w, t)
    temp = 1.0 / (y_up[-1] + y_down)
    for (k, w, t), y_top in zip(reversed(above), reversed(y_up[:-1])):
        m = mu(k, w)
        temp = temp / (np.cosh(m * t) + y_top / (k * m) * np.sinh(m * t))
    return temp


def ring_spectrum(ring_radius_cm, width_fwhm_cm):
    """Hankel transform of an annular source, a Gaussian in r of the given FWHM around the ring radius."""
    r = RADIUS_M
    q = np.exp(-0.5 * ((r - ring_radius_cm / 100) / (width_fwhm_cm / 100 / 2.3548)) ** 2)
    return (q * r * j0(KAPPA[:, None] * r)).sum(1)


def surface_profile(source_fwhm_cm, depth_mm, site, n_slices=7, ring_radius_cm=None):
    """Radial surface temperature on RADIUS_M, normalised to a maximum of 1. The source is a Gaussian disc of the given
    FWHM, or with `ring_radius_cm` an annulus of that radius whose radial width is the given FWHM."""
    sigma = source_fwhm_cm / 100 / 2.3548
    thick = min(3.0, 2 * depth_mm - 1.0) / 1000
    depths = depth_mm / 1000 + np.linspace(-thick / 2, thick / 2, n_slices)
    source = np.exp(-0.5 * (KAPPA * sigma) ** 2) if ring_radius_cm is None else ring_spectrum(ring_radius_cm, source_fwhm_cm)
    spectrum = np.mean([transfer(d, SITES[site]) for d in depths], 0) * source
    profile = (spectrum * KAPPA * j0(KAPPA * RADIUS_M[:, None])).sum(1)
    return profile / profile.max()


def fwhm_cm(profile):
    return 2 * np.interp(0.5, profile[::-1], RADIUS_M[::-1]) * 100


def insert(temp, centre, amplitude, profile, row_cm, col_cm, stretch=1.0):
    """Add a hotspot with the given surface peak amplitude at a grid centre, using the foot's per-axis pixel size.
    `stretch` > 1 elongates the radial shape by that factor along the foot's length."""
    rr, cc = np.ogrid[:temp.shape[0], :temp.shape[1]]
    r = np.hypot((rr - centre[0]) * row_cm / stretch, (cc - centre[1]) * col_cm) / 100
    return temp + amplitude * np.interp(r, RADIUS_M, profile, right=0.0)
