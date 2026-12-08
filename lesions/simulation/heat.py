"""The warmth that inflamed tissue under the sole makes at the skin: the steady Pennes bioheat equation in a layered sole.

Inflammation raises the perfusion by P s(x) in a slab of tissue, s the lesion's shape with peak 1. The blood arrives at arterial
temperature, so the slab gains P s rho c (T_art - T) of heat per volume. At rest tissue lies D theta(z) below arterial
temperature, D the deficit seen at the skin and theta the deficit's profile through the layers, and it warms by T' itself, so

    -div(k grad T') + w rho c T' = P s rho c (D theta(z) - T'),        k dT'/dz = h T' at the skin,  T' = 0 at the core,

the core, DEEP_M under the skin, being at arterial temperature in either solution.

Cool skin therefore warms more for the same inflammation, and the more the tissue has warmed the less it gains: a lesion's
peak grows more slowly than its perfusion, and its warm area widens. T' at the depths of a Gauss rule through the slab solves
a linear system whose kernels are the layers' Green's functions between those depths, products per in-plane Fourier mode.
Conjugate gradients solve it, and the skin's warmth follows from the heat that the slab takes up.
"""
import numpy as np
from scipy import fft
from scipy.linalg import solve_banded

RHO_C = 4.0e6              # blood's heat capacity per volume, J/m3K
H_SKIN = 8.0               # W/m2K from the skin to the air
T_ART = 37.0
# (conductivity W/mK, perfusion 1/s, thickness m) from the skin down; the last layer reaches the core.
DERMIS = (0.45, 1.1e-3, 1.5e-3)
SOLE = dict(forefoot=[(0.21, 0.0, 0.6e-3), DERMIS, (0.21, 0.0036e-3, 10e-3), (0.60, 0.3e-3, np.inf)],
            heel=[(0.21, 0.0, 0.6e-3), DERMIS, (0.21, 0.0036e-3, 17e-3), (0.75, 0.0, np.inf)])
KERATIN = (0.21, 0.0)      # callus: the epidermis's conductivity, no perfusion
# The inflamed skin of a tuberculin reaction carried 10.5 times the blood flow of normal skin (Newton et al. 1996).
MOST_PERFUSION = 9.5 * DERMIS[1]

STEP_M, PLANE = 0.5e-3, 512              # the plane a lesion is solved on, 25.6 cm wide
_k = 2 * np.pi * fft.fftfreq(PLANE, STEP_M)
MODES = np.hypot(_k[:, None], _k[None, :PLANE // 2 + 1])
MODES[0, 0] = 1e-3                       # the mean has no decay rate in a layer without perfusion
RADIAL_MODES = np.r_[1e-3, np.geomspace(1, 1e4, 800)]
DEPTHS, SHARES = np.polynomial.legendre.leggauss(3)      # the depths a slab is read at, -1 its top and 1 its bottom, and twice their shares of it
COARSE = 2                               # the slab's own warmth, smoother than the shape that makes it, is solved at every second point
DEEP_M, N_DEPTHS = 0.04, 801             # the core's depth, and the depths the resting deficit is solved at
TOLERANCE = 1e-3                         # of the conjugate gradients, relative


def with_callus(sole, callus_mm):
    return [(*KERATIN, callus_mm / 1000), *SOLE[sole]] if callus_mm > 0 else SOLE[sole]


def deficit_profile(layers, depths_m):
    """theta(z), T_art - T(z) at rest as a share of its value at the skin: k theta'' = w rho c theta, 1 at the skin and 0 at DEEP_M."""
    z = np.linspace(0, DEEP_M, N_DEPTHS)
    dz = z[1]
    layer = np.searchsorted(np.cumsum([t for _, _, t in layers[:-1]]), z, side='right')
    k, w = (np.array([layers[i][quantity] for i in layer]) for quantity in (0, 1))
    between = 2 * k[:-1] * k[1:] / (k[:-1] + k[1:]) / dz ** 2
    main = np.r_[1, -between[:-1] - between[1:] - w[1:-1] * RHO_C, 1]
    theta = solve_banded((1, 1), [np.r_[0, 0, between[1:]], main, np.r_[between[:-1], 0, 0]], np.eye(N_DEPTHS)[0])
    return np.interp(depths_m, z, theta)


def cut(layers, depth):
    """(the layers above a depth, the layers below it)."""
    above, below, top = [], [], 0.0
    for k, w, thickness in layers:
        inside = min(max(depth - top, 0.0), thickness)
        if inside > 0:
            above.append((k, w, inside))
        if thickness > inside:
            below.append((k, w, thickness - inside))
        top += thickness
    return above, below


def green(depth, source, layers):
    """Temperature at a depth per unit heat per area in a plane at the source's depth, no shallower, for each of RADIAL_MODES.
    An admittance, heat flow per temperature, is carried through the layers from the skin down and from the core up; they add
    at the source, and the temperature decays from there toward the skin."""
    decay = lambda k, w: np.sqrt(RADIAL_MODES ** 2 + w * RHO_C / k)

    def through(admittance, k, w, thickness):
        own, share = k * decay(k, w), np.tanh(decay(k, w) * thickness)
        return own * (admittance + own * share) / (own + admittance * share)

    above, below = cut(layers, source)
    over, between = cut(above, depth)
    upward = [np.full_like(RADIAL_MODES, H_SKIN)]
    for layer in [*over, *between]:
        upward.append(through(upward[-1], *layer))
    k, w, _ = below[-1]
    to_core = DEEP_M - source - sum(thickness for _, _, thickness in below[:-1])
    downward = k * decay(k, w) / np.tanh(decay(k, w) * to_core)
    for layer in reversed(below[:-1]):
        downward = through(downward, *layer)
    temperature = 1 / (upward[-1] + downward)
    for (k, w, thickness), admittance in zip(reversed(between), reversed(upward[len(over):-1])):
        angle = np.minimum(decay(k, w) * thickness, 300)
        temperature = temperature / (np.cosh(angle) + admittance / (k * decay(k, w)) * np.sinh(angle))
    return temperature


def on_modes(radial, modes):
    return np.interp(modes, RADIAL_MODES, radial).astype(np.float32)


def slab_kernels(depth_mm, thick_mm, layers):
    """What a slab of tissue needs, by its middle depth and thickness: the kernels between its depths and from them to the skin, on the
    coarse plane's modes; the kernel from the heat that the resting deficit brings to the skin, on the plane's; and theta at the depths.
    Each depth's temperature and heat carry the square root of the thickness it stands for, which makes the kernels between depths symmetric."""
    depths = np.maximum(depth_mm + thick_mm / 2 * DEPTHS, 0.3) / 1000
    thickness = np.sqrt(SHARES / 2 * thick_mm / 1000)
    coarse = MODES[np.r_[:PLANE // (2 * COARSE), -(PLANE // (2 * COARSE)):0], :PLANE // (2 * COARSE) + 1]
    between = np.array([[on_modes(t * u * green(min(a, b), max(a, b), layers), coarse) for b, u in zip(depths, thickness)] for a, t in zip(depths, thickness)])
    to_skin = np.array([green(0.0, depth, layers) for depth in depths]) * thickness[:, None]
    theta = deficit_profile(layers, depths) * thickness
    return dict(between=between, to_skin=np.array([on_modes(kernel, coarse) for kernel in to_skin]), resting_to_skin=on_modes(theta @ to_skin, MODES),
                theta=theta.astype(np.float32))


def spread(heat, kernel):
    return fft.irfft2(fft.rfft2(heat) * kernel, s=heat.shape)


def on_fine(warmth_modes):
    """A map of the plane from its modes on the coarse plane, beyond which it has none."""
    n, modes = PLANE // (2 * COARSE), np.zeros(MODES.shape, warmth_modes.dtype)
    modes[:n, :n], modes[-n:, :n] = warmth_modes[:n, :n], warmth_modes[-n:, :n]
    return COARSE ** 2 * fft.irfft2(modes, s=(PLANE, PLANE))


def cooled_from_the_surface(sink, layers):
    """How far the skin cools around a sink of heat at its surface, as a share of the most."""
    cooled = spread(sink, on_modes(green(0.0, 0.0, layers), MODES))
    return cooled / cooled.max()


def first_order(shape, deficit, kernels):
    """The skin's warmth per unit perfusion rise (K per 1/s) if the slab did not warm."""
    return RHO_C * spread(shape * deficit, kernels['resting_to_skin'])


def skin_warmth(shape, deficit, kernels, perfusions):
    """The skin's warmth (degC) over the plane at each of some ascending perfusion rises (1/s) in a slab; shape is the rise's
    share at each point of the plane and deficit D there. With v = sqrt(s) T' the slab's warmth solves
    (1 + P rho c sqrt(s) G sqrt(s)) v = P rho c sqrt(s) G theta s D, G the kernels between the slab's depths."""
    at_rest = spread(shape * deficit, kernels['resting_to_skin'])
    points = np.s_[::COARSE, ::COARSE]
    root, resting = np.sqrt(shape[points]), kernels['theta'][:, None, None] * (shape * deficit)[points]
    between_depths = lambda heat: root * fft.irfft2(np.einsum('ijkl,jkl->ikl', kernels['between'], fft.rfft2(heat)), s=root.shape)
    drive = between_depths(resting)
    out, v = [], np.zeros_like(drive)
    for perfusion in perfusions:
        gain = perfusion * RHO_C
        operator = lambda u: u + gain * between_depths(root * u)
        residual = gain * drive - operator(v)
        direction, size = residual, np.vdot(residual, residual)
        while size > TOLERANCE ** 2 * np.vdot(gain * drive, gain * drive):
            image = operator(direction)
            step = size / np.vdot(direction, image)
            v, residual = v + step * direction, residual - step * image
            size, last = np.vdot(residual, residual), size
            direction = residual + size / last * direction
        out.append(gain * (at_rest - on_fine(np.einsum('jkl,jkl->kl', kernels['to_skin'], fft.rfft2(root * v)))))
    return np.array(out)
