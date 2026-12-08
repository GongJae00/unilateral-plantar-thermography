"""The warming under the skin of a planted lesion, on a section across the foot through its center: lesions/simulation/heat.py's solution read at every
depth instead of at the skin alone."""
import numpy as np
from scipy import fft
from scipy.sparse.linalg import LinearOperator, cg

from lesions.simulation import heat, law

DEPTHS_MM = np.arange(0, 1000 * heat.DEEP_M + 0.5, 0.5)
ACROSS_MM = law.ACROSS[0, ::heat.COARSE] * 10
SHEETS, WEIGHTS = np.polynomial.legendre.leggauss(16)      # the depths of the slab that its heat is spread over, -1 its top and 1 its bottom


def slab_heat(shape, deficit, kernels, perfusion):
    """The heat per volume that the inflamed slab takes up at each of heat.DEPTHS on the coarse plane, times the root that heat.slab_kernels weights it by."""
    points, gain = np.s_[::heat.COARSE, ::heat.COARSE], perfusion * heat.RHO_C
    root, resting = np.sqrt(shape[points]), kernels['theta'][:, None, None] * (shape * deficit)[points]
    between = lambda q: fft.irfft2(np.einsum('ijkl,jkl->ikl', kernels['between'], fft.rfft2(q)), s=root.shape)
    size = resting.size
    operator = LinearOperator((size, size), lambda v: v + gain * (root * between(root * v.reshape(resting.shape))).ravel())
    warmth, _ = cg(operator, gain * (root * between(resting)).ravel(), rtol=1e-4)
    return gain * (resting - root * warmth.reshape(resting.shape))


def section(lesion, skin_c, rise_c):
    """The warming (degC) at DEPTHS_MM below the skin, or below the callus on it, and ACROSS_MM from the lesion's center, when the skin warms by
    rise_c at most on a foot whose skin lies at skin_c everywhere: the slab's own and that of the whole foot, as law.at_rise adds them. With it,
    the share of the tissue ACROSS_MM that is inflamed."""
    layers = heat.with_callus(lesion['sole'], lesion['callus_mm'])
    depth, deficit_c = lesion['depth_mm'] + lesion['callus_mm'], heat.T_ART - skin_c
    kernels, deficit = heat.slab_kernels(depth, lesion['thick_mm'], layers), np.full(law.ALONG.shape, deficit_c)
    shape, closed = law.sized_shape(lesion, kernels), lesion['whole_foot'] * rise_c / deficit_c
    peaks = heat.skin_warmth(shape, deficit, kernels, law.PERFUSIONS).max((1, 2))
    q = slab_heat(shape, deficit, kernels, np.interp((1 - lesion['whole_foot']) * rise_c / (1 - closed), np.r_[0, peaks], np.r_[0, law.PERFUSIONS]))
    q = q / np.sqrt(heat.SHARES / 2 * lesion['thick_mm'] / 1000)[:, None, None]
    q = np.einsum('sd,dkl->skl', np.vander(SHEETS, 3) @ np.linalg.inv(np.vander(heat.DEPTHS, 3)), q)      # the parabola through the three depths, at SHEETS
    sources, weights = np.maximum(depth + lesion['thick_mm'] / 2 * SHEETS, 0.3) / 1000, WEIGHTS / 2 * lesion['thick_mm'] / 1000
    n = heat.PLANE // (2 * heat.COARSE)
    modes, spectrum = heat.MODES[np.r_[:n, -n:0], :n + 1], fft.rfft2(q)
    through = lambda z: sum(w * heat.on_modes(heat.green(min(z, s), max(z, s), layers), modes) * part for w, s, part in zip(weights, sources, spectrum))
    own = np.array([fft.irfft2(through(z), s=q.shape[1:])[n] for z in DEPTHS_MM / 1000])
    return (1 - closed) * own + closed * deficit_c * heat.deficit_profile(layers, DEPTHS_MM / 1000)[:, None], shape[heat.PLANE // 2, ::heat.COARSE]
