"""lesions/simulation/heat.py against finite volumes about the axis of a round lesion, which share nothing with its Green's functions but the
layers and the resting deficit's profile: the skin's peak and profile with the warmed tissue's term, at two perfusion rises."""
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from lesions.simulation import heat

PERFUSIONS = np.array([2e-3, heat.MOST_PERFUSION])


def spaced(fine_to, step, to, growth):
    """Cell edges from 0 in equal steps to fine_to and then growing steps past `to`, in meters."""
    edges = list(np.arange(0, fine_to + step / 2, step))
    while edges[-1] < to:
        step *= growth
        edges.append(edges[-1] + step)
    return np.array(edges)


R_EDGES = spaced(30e-3, 0.5e-3, 110e-3, 1.12)
RADII = (R_EDGES[1:] + R_EDGES[:-1]) / 2


def finite_volumes(diameter_cm, depth_mm, thick_mm, callus_mm, sole):
    """The skin's warmth on RADII per degC of deficit at each of PERFUSIONS."""
    layers = heat.with_callus(sole, callus_mm)
    middle = (depth_mm + callus_mm) / 1000
    low, high = max(middle - thick_mm / 2000, 0.3e-3), middle + thick_mm / 2000
    faces = np.r_[np.cumsum([t for _, _, t in layers[:-1]]), low, high]
    edges = spaced(8e-3 + max(high - 6e-3, 0), 0.25e-3, heat.DEEP_M, 1.15)
    edges = np.unique(np.r_[0, edges[(np.abs(edges[:, None] - faces).min(1) > 0.08e-3) & (edges < heat.DEEP_M - 0.5e-3)], faces, heat.DEEP_M])
    z, dz, area = (edges[1:] + edges[:-1]) / 2, np.diff(edges), np.pi * np.diff(R_EDGES ** 2)
    layer = np.searchsorted(np.cumsum([0.0] + [t for _, _, t in layers[:-1]]), z, side='right') - 1
    k, w = (np.array([layers[i][quantity] for i in layer]) for quantity in (0, 1))
    volume = area[:, None] * dz
    cell = np.arange(volume.size).reshape(volume.shape)

    to_air = 1 / (1 / heat.H_SKIN + dz[0] / (2 * k[0]))      # W/m2K from the first cell's middle
    down = area[:, None] / (dz[:-1] / (2 * k[:-1]) + dz[1:] / (2 * k[1:]))
    outward = (2 * np.pi * R_EDGES[1:-1] / np.diff(RADII))[:, None] * (k * dz)
    losses = volume * w * heat.RHO_C
    losses[:, 0] += area * to_air
    losses[:, -1] += area * k[-1] / (dz[-1] / 2)            # to the core
    resting = sp.diags(losses.ravel()).tocsc()
    for one, other, conductance in ((cell[:, :-1], cell[:, 1:], down), (cell[:-1], cell[1:], outward)):
        ends = sp.csc_matrix((np.r_[np.ones(one.size), -np.ones(one.size)], (np.tile(np.arange(one.size), 2), np.r_[one.ravel(), other.ravel()])),
                             shape=(one.size, cell.size))
        resting = resting + ends.T @ sp.diags(conductance.ravel()) @ ends

    shape = np.exp(-np.log(2) * (RADII / (diameter_cm / 200)) ** 2)[:, None] * ((z > low) & (z < high))
    exchange = (volume * shape * heat.RHO_C).ravel()
    gained = exchange * np.tile(heat.deficit_profile(layers, z), len(RADII))
    return np.array([splu((resting + sp.diags(p * exchange)).tocsc()).solve(p * gained).reshape(volume.shape)[:, 0] * to_air / heat.H_SKIN for p in PERFUSIONS])


@pytest.mark.parametrize('diameter_cm, depth_mm, thick_mm, callus_mm, sole',
                         [(1.0, 1.0, 1.4, 0.0, 'forefoot'), (2.0, 3.0, 2.0, 1.5, 'forefoot'), (4.0, 6.0, 2.0, 0.0, 'heel'), (3.0, 9.0, 4.0, 0.0, 'heel'),
                          (6.0, 6.0, 8.0, 0.0, 'forefoot')])
def test_warmth_equals_finite_volumes(diameter_cm, depth_mm, thick_mm, callus_mm, sole):
    at = (np.arange(heat.PLANE) - heat.PLANE // 2) * heat.STEP_M
    shape = np.exp(-np.log(2) * (np.hypot(at[:, None], at[None]) / (diameter_cm / 200)) ** 2).astype(np.float32)
    slab = heat.slab_kernels(depth_mm + callus_mm, thick_mm, heat.with_callus(sole, callus_mm))
    plane = heat.skin_warmth(shape, np.ones_like(shape), slab, PERFUSIONS)[:, heat.PLANE // 2, heat.PLANE // 2:]
    for line, volumes in zip(plane, finite_volumes(diameter_cm, depth_mm, thick_mm, callus_mm, sole)):
        assert line[0] == pytest.approx(volumes[0], rel=0.02)
        assert np.interp(RADII[RADII < 0.1], at[heat.PLANE // 2:], line / line[0]) == pytest.approx(volumes[RADII < 0.1] / volumes[0], abs=0.01)


def test_warmth_ends_inside_the_plane():
    """At the heel, where no blood under the fat carries heat away, a lesion's warmth falls to the core before it reaches the plane's edge."""
    at = (np.arange(heat.PLANE) - heat.PLANE // 2) * heat.STEP_M
    shape = np.exp(-np.log(2) * (np.hypot(at[:, None], at[None]) / 0.02) ** 2).astype(np.float32)
    warmth, = heat.skin_warmth(shape, np.ones_like(shape), heat.slab_kernels(8.0, 4.0, heat.SOLE['heel']), PERFUSIONS[1:])
    assert np.abs(warmth[0]).max() < 1e-3 * warmth.max()


def test_warmth_saturates_below_arterial_temperature():
    """The warmed tissue takes up less heat: five times the perfusion warms the skin by less than five times as much, and none of it
    above the deficit."""
    shape = np.ones((heat.PLANE, heat.PLANE), np.float32)
    once, five_times = heat.skin_warmth(shape, 10 * shape, heat.slab_kernels(2.0, 2.0, heat.SOLE['forefoot']), np.array([1e-3, 5e-3])).max((1, 2))
    assert once < five_times < min(5 * once, 10)


def test_resting_deficit_falls_from_the_skin_to_the_core():
    theta = heat.deficit_profile(heat.SOLE['heel'], np.linspace(0, heat.DEEP_M, 200))
    assert theta[0] == pytest.approx(1) and theta[-1] == pytest.approx(0) and (np.diff(theta) < 0).all()


def test_warmth_is_resolved(monkeypatch):
    """A step half as long and more than twice the depths through the slab change the skin's warmth by at most 1 % of its peak, at a small lesion and a
    deep one."""
    def solve():
        at = (np.arange(heat.PLANE) - heat.PLANE // 2) * heat.STEP_M
        every = round(1e-3 / heat.STEP_M)
        for diameter_cm, depth_mm, thick_mm, sole in ((1.0, 2.0, 2.0, 'forefoot'), (2.5, 8.0, 4.0, 'heel')):
            shape = np.exp(-np.log(2) * (np.hypot(at[:, None], at[None]) / (diameter_cm / 200)) ** 2).astype(np.float32)
            yield heat.skin_warmth(shape, np.ones_like(shape), heat.slab_kernels(depth_mm, thick_mm, heat.SOLE[sole]), PERFUSIONS)[:, ::every, ::every]

    coarse = list(solve())
    step, plane = heat.STEP_M / 2, heat.PLANE * 2
    modes = 2 * np.pi * np.fft.fftfreq(plane, step)
    depths, shares = np.polynomial.legendre.leggauss(7)
    for name, value in dict(STEP_M=step, PLANE=plane, DEPTHS=depths, SHARES=shares, MODES=np.hypot(modes[:, None], modes[None, :plane // 2 + 1])).items():
        monkeypatch.setattr(heat, name, value)
    for one, other in zip(coarse, solve()):
        assert np.abs(one - other).max() < 0.01 * other.max()
