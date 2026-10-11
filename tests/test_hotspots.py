import numpy as np
from scipy.special import j0

from detection import hotspots as H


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
    widths = [H.fwhm_cm(H.surface_profile(1.0, d, 'forefoot')) for d in [1.5, 3, 6, 10]]
    assert all(a < b for a, b in zip(widths, widths[1:]))
    assert 1.0 < widths[0] < 1.8


def test_stretch_elongates_along_the_foot_only():
    """With equal pixel sizes, the half-maximum extent along rows is `stretch` times that along columns."""
    profile = H.surface_profile(1.0, 3, 'forefoot')
    spot = H.insert(np.zeros((401, 401)), (200, 200), 1.0, profile, 0.05, 0.05, stretch=2.5)
    along, across = (spot[:, 200] >= 0.5).sum(), (spot[200] >= 0.5).sum()
    assert abs(along / across - 2.5) < 0.05


def test_thin_ring_source_peaks_off_centre_at_shallow_depth():
    """An annular source of 1 cm radius seen through 1.5 mm of tissue keeps its maximum near the ring, above the centre."""
    profile = H.surface_profile(0.3, 1.5, 'forefoot', ring_radius_cm=1.0)
    assert 0.8 < H.RADIUS_M[np.argmax(profile)] * 100 < 1.05
    assert profile[0] < 0.75
