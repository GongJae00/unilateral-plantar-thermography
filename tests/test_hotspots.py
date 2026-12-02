import numpy as np
from scipy.special import j0

from lesions import hotspots as H


def test_uniform_half_space_matches_closed_form():
    """Identical layers reduce to a half-space: T = exp(-beta d) / (k beta + h)."""
    k, w = 0.45, 1.1e-3
    layers = [(k, w, 2e-3), (k, w, 3e-3), (k, w, np.inf)]
    beta = np.sqrt(H.KAPPA ** 2 + w * H.RHO_C_BLOOD / k)
    for depth in [1e-3, 2.5e-3, 6e-3]:
        expected = np.exp(-beta * depth) / (k * beta + H.H_SURFACE)
        np.testing.assert_allclose(H.transfer(depth, layers), expected, rtol=1e-10)


def test_insulated_conduction_point_source():
    """No perfusion, insulated skin (h = 0): a point source at depth d gives 1 / (2 pi k sqrt(r^2 + d^2)) at the
    surface for its image-doubled field, i.e. T_hat = exp(-kappa d) / (k kappa)."""
    k, depth = 0.45, 5e-3
    t_hat = H.transfer(depth, [(k, 0.0, np.inf)], h=0.0)
    np.testing.assert_allclose(t_hat, np.exp(-H.KAPPA * depth) / (k * H.KAPPA), rtol=1e-10)
    r = 0.01
    dk = H.KAPPA[1] - H.KAPPA[0]
    numeric = (t_hat * H.KAPPA * j0(H.KAPPA * r)).sum() * dk / (2 * np.pi)
    assert abs(numeric - 1 / (2 * np.pi * k * np.hypot(r, depth))) / (1 / (2 * np.pi * k * np.hypot(r, depth))) < 0.02


def test_deeper_sources_spread_wider():
    profiles = [H.surface_profile(1.0, depth, 'forefoot') for depth in [1.5, 3, 6, 10]]
    widths = [2 * np.interp(0.5, profile[::-1], H.RADIUS_M[::-1]) * 100 for profile in profiles]        # full width at half maximum, cm
    assert all(a < b for a, b in zip(widths, widths[1:]))
    assert 1.0 < widths[0] < 1.8


def test_unit_hotspot_peaks_at_its_center_and_follows_the_cell_size():
    """Peak 1 at the center cell, zero off the mask, and with cells twice as long as wide, half as many cells along rows."""
    profile = H.surface_profile(1.0, 3, 'forefoot')
    mask = np.ones((401, 401), bool)
    mask[:, :100] = False
    spot = H.unit_hotspot((200, 200), profile, 0.1, 0.05, mask)
    assert spot[200, 200] == 1.0 and spot.max() == 1.0 and not spot[:, :100].any()
    along, across = (spot[:, 200] >= 0.5).sum(), (spot[200] >= 0.5).sum()
    assert abs(across / along - 2.0) < 0.1
