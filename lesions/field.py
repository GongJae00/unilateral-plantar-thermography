"""What a virtual lesion adds to the image: a pre-ulcerative hotspot as inflamed tissue in the layered sole, seen by the
capture's camera and kept on the foot's tissue (protocol addendum 8; the physics of lab/lesion_physics.py, N103).

detection.hotspots solves the steady layered Pennes perturbation per Fourier mode for a radially symmetric source. Its
transfer depends only on |k|, so any in-plane source is a 2-D FFT times that transfer. Each part of the surface pattern
has a physical cause:
- shape: one to three anisotropic lobes per lesion, oriented by the zone's anatomy, with an irregular boundary from a
  smoothed random field; equivalent diameter and depth drawn per lesion (lesion_spec, configs/lesions.json);
- kind: with configs/lesion_kinds.json laid over the configuration (lesions/build.py --kinds), a lesion is focal as
  above, or a diffuse area, a band, separate spots or a ring (lesion_kind), since real warm areas are not all round
  spots; without it every lesion is focal, as the tables of lesion_v3_reading were built;
- inflammation as perfusion: a rise dw in the lesion volume adds the source dw rho_b c_b (T_art - T(x, y, z)), first
  order in dw, so tissue further below arterial temperature, such as a cool toe, warms more for the same inflammation.
  T below the skin follows the 1-D layered deficit profile scaled by each point's observed skin deficit T_art - T_skin;
- warm field: real pre-ulcerative and infected feet show the focal core on a broader warm area several cm across
  (PMC7487596 Fig 3, PMC5795719 Fig 4, PMC10725647 Fig 6), here a broad dermal perfusion rise under the core;
- callus: a keratin layer over the lesion (conductivity of epidermis, no perfusion) both insulates the lesion and
  cools the skin under it at rest (PMC10708640: callus reads 0.7-1.4 degC below the skin around it);
- camera: the surface field on a 0.25 mm plane, blurred by the capture's pixel footprint and an optics Gaussian, then
  read at each image pixel centre;
- tissue: the warming and the cooling stay on valid foot pixels (inside the outline and not cut by the layer's gate,
  such as a toe gap) and fall off with the path length through them, so no warmth lies on background or jumps the air
  of a toe gap to the next toe.
The amplitude stays the peak surface rise in degC on the foot (the kept map has maximum 1); the perfusion rise that
gives a 1 degC peak is reported beside it (dw_per_degc).
"""
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.linalg import solve_banded
from skimage.graph import MCP_Geometric

from detection import hotspots as H

CONFIG = json.loads((Path(__file__).parents[1] / 'configs/lesions.json').read_text())
DX_M = 0.25e-3
N_FINE = 1024                     # 25.6 cm plane: the heel's unperfused bone layer gives long tails that a smaller periodic plane wraps
T_ART = 37.0
OPTICS_SIGMA_PX = 0.4             # optics blur in camera pixels, beside the pixel footprint
CALLUS = (0.21, 0.0)              # keratin: conductivity of epidermis, no perfusion
CALLUS_EDGE_MM = 1.0              # lateral spread of the callus edge in the cooling map
FIELD_DEPTH_MM, FIELD_THICK_MM = 1.5, 1.5   # the broad warm field sits in the dermis

_k = 2 * np.pi * np.fft.fftfreq(N_FINE, DX_M)
KX, KY = np.meshgrid(_k, _k, indexing='ij')
K_ABS = np.hypot(KX, KY)
_xs = (np.arange(N_FINE) - N_FINE // 2) * DX_M
X_ROW, X_COL = np.meshgrid(_xs, _xs, indexing='ij')   # row = along the foot, col = across, metres from the centre


def lesion_spec(zone, rng):
    """One lesion's parameters drawn from configs/lesions.json's laws for its zone; the draw order fixes the stream."""
    low, high = CONFIG['diameter_cm'][zone]
    spec = dict(diameter_cm=float(np.exp(rng.uniform(np.log(low), np.log(high)))), aspect=rng.uniform(1.0, 2.0),
                orientation=rng.normal(0, 0.4) if zone in ('hallux', 'heel', 'toes2_5') else rng.uniform(0, np.pi),
                n_lobes=int(rng.choice([1, 2, 3], p=[0.6, 0.3, 0.1])), lobe_spread=0.6,
                roughness=rng.uniform(0.0, 0.5), rough_scale_cm=rng.uniform(0.2, 0.6))
    dermal = rng.uniform() < 0.5
    spec['depth_mm'] = rng.uniform(1.0, 3.0) if dermal else rng.uniform(3.0, CONFIG['deep_top_mm'][zone])
    spec['thick_mm'] = min(rng.uniform(1.0, 3.0), 2 * spec['depth_mm'] - 0.6)
    callus = CONFIG['callus']
    spec['callus_mm'] = rng.uniform(*callus['thickness_mm']) if rng.uniform() < callus['p'][zone] else 0.0
    spec['depth_class'] = 'dermal' if dermal else 'deep'
    spec['callus_diameter_cm'] = rng.uniform(*callus['diameter_cm'])
    field = CONFIG['warm_field']
    present = rng.uniform() < field['p']
    spec['field_diameter_cm'] = rng.uniform(*field['diameter_cm'])
    spec['field_offset_cm'] = rng.normal(0, field['offset_sd_fraction'] * spec['field_diameter_cm'] / 2, 2)
    spec['field_ratio'] = rng.uniform(*field['surface_ratio']) if present else 0.0
    return lesion_kind(spec, zone, np.random.default_rng(rng.integers(2 ** 63))) if 'kinds' in CONFIG else spec


def lesion_kind(spec, zone, rng):
    """The lesion as one of the kinds of configs/lesion_kinds.json, each equally likely, with the kind's own shape laws
    in place of the focal draw's; depth, callus and the rest stay as drawn unless the kind sets them.
      focal       the draw above; on a toe without a preferred direction or a warm field, since a toe is warm from edge
                  to edge, and on the hallux no wider than the toe
      diffuse     one flat-topped dermal warm area several cm across
      band        a streak, across the foot at the metatarsal heads and in any direction elsewhere
      multifocal  two or three dermal spots, each further from the first than they are wide
      ring        a dermal annulus of callus size; conduction fills its centre, so the skin shows a plateau with a dip"""
    kinds = CONFIG['kinds']
    kind = spec['kind'] = str(rng.choice(list(kinds)))
    law, toe = kinds[kind], zone in ('hallux', 'toes2_5')
    log_uniform = lambda low, high: float(np.exp(rng.uniform(np.log(low), np.log(high))))
    if kind == 'focal':
        if toe:
            spec |= dict(orientation=rng.uniform(0, np.pi), aspect=rng.uniform(*law['toe_aspect']), field_ratio=0.0)
        if zone == 'hallux':
            spec['diameter_cm'] = log_uniform(*law['hallux_diameter_cm'])
        return spec
    spec |= dict(field_ratio=0.0, n_lobes=1, roughness=spec['roughness'] if kind == 'band' else 0.0, diameter_cm=rng.uniform(*law['toe_diameter_cm' if toe and 'toe_diameter_cm' in law else 'diameter_cm']))
    if kind == 'diffuse':
        spec['aspect'] = rng.uniform(*law['aspect'])
    elif kind == 'band':
        spec |= dict(aspect=rng.uniform(*law['aspect']),
                     orientation=rng.normal(np.pi / 2, law['across_sd_rad']) if zone.startswith('MTH') else rng.uniform(0, np.pi))
    elif kind == 'multifocal':
        spec |= dict(aspect=1.0, n_lobes=int(rng.integers(law['spots'][0], law['spots'][1] + 1)))
    elif kind == 'ring':
        spec |= dict(aspect=1.0, ring_width_cm=rng.uniform(*law['width_cm']))
    if 'depth_mm' in law:
        spec |= dict(depth_mm=rng.uniform(*law['depth_mm']), depth_class='dermal')
        spec['thick_mm'] = min(spec['thick_mm'], 2 * spec['depth_mm'] - 0.6)
    return spec


def _mu(kappa, k, w):
    return np.sqrt(kappa ** 2 + w * H.RHO_C_BLOOD / k)


def _through(y, kappa, k, w, t):
    km, th = k * _mu(kappa, k, w), np.tanh(_mu(kappa, k, w) * t)
    return km * (y + km * th) / (km + y * th)


def transfer_k(kappa, depth, layers, h=H.H_SURFACE):
    """detection.hotspots.transfer at arbitrary wavenumbers (1/m): skin temperature for a unit point source at depth."""
    kappa = np.maximum(kappa, 1e-3)
    above, below = H.split(layers, depth)
    y_up = [np.full_like(kappa, h)]
    for k, w, t in above:
        y_up.append(_through(y_up[-1], kappa, k, w, t))
    k_n, w_n, _ = below[-1]
    y_down = k_n * _mu(kappa, k_n, w_n)
    for k, w, t in reversed(below[:-1]):
        y_down = _through(y_down, kappa, k, w, t)
    temp = 1.0 / (y_up[-1] + y_down)
    for (k, w, t), y_top in zip(reversed(above), reversed(y_up[:-1])):
        m = _mu(kappa, k, w)
        temp = temp / (np.cosh(m * t) + y_top / (k * m) * np.sinh(m * t))
    return temp


def with_callus(layers, callus_mm):
    return [(*CALLUS, callus_mm / 1000), *layers] if callus_mm > 0 else list(layers)


def deficit_profile(layers, depths_m, bottom_m=0.04, n=801):
    """Shape of T_art - T(z) below the skin at rest, 1 at the surface: the steady 1-D layered Pennes deficit,
    k theta'' = w rho_b c_b theta, with theta(0) = 1 and theta(bottom) = 0 (the deep tissue at arterial temperature)."""
    z = np.linspace(0, bottom_m, n)
    tops = np.cumsum([0.0] + [t for _, _, t in layers[:-1]])
    idx = np.clip(np.searchsorted(tops, z, side='right') - 1, 0, len(layers) - 1)
    k = np.array([layers[i][0] for i in idx])
    w = np.array([layers[i][1] for i in idx])
    dz = z[1] - z[0]
    k_half = 2 * k[:-1] * k[1:] / (k[:-1] + k[1:])
    main = np.zeros(n)
    lower, upper = np.zeros(n - 1), np.zeros(n - 1)
    main[1:-1] = -(k_half[:-1] + k_half[1:]) / dz ** 2 - w[1:-1] * H.RHO_C_BLOOD
    lower[:-1] = k_half[:-1] / dz ** 2
    upper[1:] = k_half[1:] / dz ** 2
    main[0] = main[-1] = 1.0
    rhs = np.zeros(n)
    rhs[0] = 1.0
    theta = solve_banded((1, 1), np.vstack([np.r_[0, upper], main, np.r_[lower, 0]]), rhs)
    return np.interp(depths_m, z, theta)


def skin_conductance(layers, bottom_m=0.04, n=801):
    """Conductance (W/m2K) from tissue at arterial temperature to the skin surface in the 1-D layered model at rest:
    k theta'(0) of the deficit profile, the heat the surface draws per kelvin of skin deficit."""
    dz = bottom_m / (n - 1)
    return layers[0][0] * (1 - deficit_profile(layers, dz, bottom_m, n)) / dz


def callus_cooling(layers, callus_mm, skin_temp, h=H.H_SURFACE):
    """Fall of the skin temperature (degC, negative) when a keratin layer of callus_mm covers skin at skin_temp, in the
    1-D steady model: T_art - T_skin = (T_art - T_air) h / (h + G), the ambient T_air recovered from the observed skin
    and G the tissue conductance; the callus adds its resistance t/k in series with 1/G."""
    g = skin_conductance(layers)
    g_callus = 1 / (1 / g + callus_mm / 1000 / CALLUS[0])
    drive = (T_ART - skin_temp) * (h + g) / h
    return -drive * (h / (h + g_callus) - h / (h + g))


def lobes(spec, rng):
    """In-plane source shape on the fine plane, peak 1: for a focal lesion or a band, 1-3 anisotropic Gaussian lobes and an
    irregular boundary; for the other kinds of lesion_kind, a flat-topped area, separate round spots, or an annulus.
    Diameter in cm is the equivalent half-maximum diameter (a ring's, that of its ridge); orientation 0 runs along the
    foot; the lobe spread is a fraction of the radius."""
    radius = spec['diameter_cm'] / 200
    kind = spec.get('kind', 'focal')
    if kind in ('diffuse', 'ring'):
        theta = spec['orientation']
        u, v = X_ROW * np.cos(theta) + X_COL * np.sin(theta), -X_ROW * np.sin(theta) + X_COL * np.cos(theta)
        r = np.hypot(u / np.sqrt(spec['aspect']), v * np.sqrt(spec['aspect']))
        if kind == 'diffuse':
            return np.exp(-np.log(2) * (r / radius) ** 4)          # flat top, half maximum at the radius
        return np.exp(-0.5 * ((r - radius) / (spec['ring_width_cm'] / 100 / 2.355)) ** 2)
    if kind == 'multifocal':
        law, field = CONFIG['kinds']['multifocal'], np.zeros((N_FINE, N_FINE))
        for j in range(spec['n_lobes']):
            distance, angle = (0.0, 0.0) if j == 0 else (rng.uniform(*law['distance_radii']) * radius, rng.uniform(0, 2 * np.pi))
            a, b = X_ROW - distance * np.cos(angle), X_COL - distance * np.sin(angle)
            field += (1.0 if j == 0 else rng.uniform(*law['weight'])) * np.exp(-0.5 * (a ** 2 + b ** 2) / (radius / 1.1774) ** 2)
        return field / field.max()
    s_major = radius * np.sqrt(spec['aspect']) / 1.1774          # half-maximum radius -> sigma
    s_minor = radius / np.sqrt(spec['aspect']) / 1.1774
    field = np.zeros((N_FINE, N_FINE))
    for j in range(spec['n_lobes']):
        offset = np.zeros(2) if j == 0 else rng.normal(0, spec['lobe_spread'] * radius, 2)
        theta = spec['orientation'] + (0 if j == 0 else rng.normal(0, 0.4))
        weight = 1.0 if j == 0 else rng.uniform(0.4, 0.9)
        a, b = X_ROW - offset[0], X_COL - offset[1]
        u, v = a * np.cos(theta) + b * np.sin(theta), -a * np.sin(theta) + b * np.cos(theta)
        field += weight * np.exp(-0.5 * ((u / s_major) ** 2 + (v / s_minor) ** 2))
    if spec['roughness'] > 0:
        noise = ndimage.gaussian_filter(rng.normal(size=(N_FINE, N_FINE)), spec['rough_scale_cm'] / 100 / DX_M, mode='wrap')
        noise /= noise.std()
        field *= np.exp(spec['roughness'] * noise)
    return field / field.max()


def surface_rise(source2d, depth_mm, thick_mm, layers, deficit, n_slices=7):
    """Steady skin-surface rise per unit perfusion rise (K per 1/s) on the fine plane, for an in-plane source shape
    spread uniformly over a thickness about a depth. deficit is the skin deficit T_art - T_skin on the fine plane: the
    perfusion source at depth z is dw rho c theta(z) (T_art - T_skin), theta the 1-D deficit shape."""
    depths = depth_mm / 1000 + np.linspace(-thick_mm / 2, thick_mm / 2, n_slices) / 1000
    depths = np.maximum(depths, 0.3e-3)
    q_hat = np.fft.fft2(np.fft.ifftshift(source2d * deficit)) * DX_M ** 2
    slab = thick_mm / 1000 / n_slices
    weights = deficit_profile(layers, depths) * H.RHO_C_BLOOD
    total = np.zeros_like(K_ABS)
    for d, wgt in zip(depths, weights):
        total += wgt * slab * transfer_k(K_ABS, d, layers)
    return np.fft.fftshift(np.real(np.fft.ifft2(q_hat * total))) / DX_M ** 2


def camera(field, pixel_mm):
    """The capture camera's view on the fine plane: its pixel footprint (a box of pixel_mm) and the optics blur."""
    px = pixel_mm / 1000 / DX_M
    blurred = ndimage.uniform_filter(field, size=max(int(round(px)), 1), mode='constant')
    return ndimage.gaussian_filter(blurred, OPTICS_SIGMA_PX * px, mode='constant')


def to_image(fine, centre, shape, pixel_cm):
    """A fine-plane field centred at an image pixel, read at every image pixel centre (bilinear)."""
    rr, cc = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing='ij')
    fr = (rr - centre[0]) * pixel_cm / 100 / DX_M + N_FINE // 2
    fc = (cc - centre[1]) * pixel_cm / 100 / DX_M + N_FINE // 2
    return ndimage.map_coordinates(fine, [fr, fc], order=1, cval=0.0)


def skin_on_fine(temp, mask, centre, pixel_cm):
    """The foot's observed skin temperature on the fine plane around an image centre (outside the outline: the nearest
    outline pixel's), and where the fine plane lies inside the outline."""
    filled = temp.copy()
    if (~mask).any():
        idx = ndimage.distance_transform_edt(~mask, return_distances=False, return_indices=True)
        filled = temp[tuple(idx)]
    fr = (X_ROW / (pixel_cm / 100)) + centre[0]
    fc = (X_COL / (pixel_cm / 100)) + centre[1]
    inside = ndimage.map_coordinates(mask.astype(float), [fr, fc], order=1, cval=0.0) > 0.5
    return ndimage.map_coordinates(filled, [fr, fc], order=1, mode='nearest'), inside


def lesion_map(spec, temp, mask, centre, layer, pixel_mm, rng):
    """(unit-peak image map of the warming inside the outline, perfusion rise of the core (1/s) giving a 1 degC peak,
    callus cooling in degC, added at every amplitude and zero without callus, fine_edge_share). The warming is the core
    plus, when field_ratio > 0, a broad dermal field whose own surface peak is field_ratio times the core's.
    fine_edge_share is the warming's largest |value| on the fine plane's edge ring as a share of its peak: the plane
    reads 0 beyond +-12.8 cm, so a tail still above 0 there (the heel's bone layer) ends in a straight cut, and the
    share lets a robustness check drop those lesions."""
    pixel_cm = pixel_mm / 10
    callus_mm = spec['callus_mm']
    layers = with_callus(H.SITES[layer], callus_mm)
    skin, inside = skin_on_fine(temp, mask, centre, pixel_cm)
    deficit = np.clip(T_ART - skin, 0.5, None)

    warming = surface_rise(lobes(spec, rng) * inside, spec['depth_mm'] + callus_mm, spec['thick_mm'], layers, deficit)
    if spec['field_ratio'] > 0:
        radius = spec['field_diameter_cm'] / 200
        a, b = X_ROW - spec['field_offset_cm'][0] / 100, X_COL - spec['field_offset_cm'][1] / 100
        source = np.exp(-0.5 * (a ** 2 + b ** 2) / (radius / 1.1774) ** 2) * inside
        field = surface_rise(source, FIELD_DEPTH_MM + callus_mm, FIELD_THICK_MM, layers, deficit)
        warming = warming + spec['field_ratio'] * warming.max() / field.max() * field
    ring = np.concatenate([warming[0], warming[-1], warming[1:-1, 0], warming[1:-1, -1]])
    fine_edge_share = float(np.abs(ring).max() / np.abs(warming).max())
    grid = to_image(camera(warming, pixel_mm), centre, mask.shape, pixel_cm) * mask
    peak = grid.max()

    cooling = np.zeros(mask.shape)
    if callus_mm > 0:
        radius = max(spec['callus_diameter_cm'], spec['diameter_cm']) / 200
        disc = ndimage.gaussian_filter((np.hypot(X_ROW, X_COL) <= radius).astype(float), CALLUS_EDGE_MM / 1000 / DX_M)
        cooling_fine = camera(disc * callus_cooling(H.SITES[layer], callus_mm, skin) * inside, pixel_mm)
        cooling = to_image(cooling_fine, centre, mask.shape, pixel_cm) * mask
    return grid / peak, 1.0 / peak, cooling, fine_edge_share


def tissue_detour(valid, centre):
    """Extra path length (pixels) from the centre to each pixel when the path has to stay on valid foot pixels, over
    the same 8-connected path in open space: 0 wherever a straight path runs through tissue, the detour around a toe
    gap for a pixel across it, inf where no tissue path exists. Comparing with the open-space path cancels the
    8-connected metric's own excess over the Euclidean distance (up to 8 %)."""
    rows, cols = np.where(valid)
    box = np.s_[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    start = [(int(round(centre[0])) - rows.min(), int(round(centre[1])) - cols.min())]
    through_tissue, _ = MCP_Geometric(np.where(valid[box], 1.0, np.inf)).find_costs(start)
    open_space, _ = MCP_Geometric(np.ones(through_tissue.shape)).find_costs(start)
    detour = np.full(valid.shape, np.inf)
    detour[box] = through_tissue - open_space
    return detour


def along_tissue(field, valid, centre, detour):
    """The field read at the tissue path length instead of the straight distance r: each valid pixel's value times
    P(r + detour) / P(r), P the field's own radial profile (mean |field| over valid pixels per one-pixel ring about
    the centre, made non-increasing). Heat conducts through tissue, not across the air of a toe gap, so a neighbouring
    toe keeps only what reaches it through the web; where the straight path is tissue the field is unchanged."""
    r = np.hypot(*(np.indices(field.shape) - np.reshape(centre, (2, 1, 1))))
    ring = r.astype(int)[valid]
    counts = np.bincount(ring)
    sums = np.bincount(ring, weights=np.abs(field[valid]))
    profile = np.minimum.accumulate(np.where(counts > 0, sums / np.maximum(counts, 1), np.inf))
    profile = np.where(np.isfinite(profile), profile, 0.0)
    at = lambda d: np.interp(d, np.arange(len(profile)), profile, right=0.0)
    straight = at(r)
    return np.where(valid & (straight > 0), field * at(r + detour) / np.where(straight > 0, straight, 1.0), 0.0)


def lesion_field(spec, temp, mask, valid, centre, layer, pixel_mm, rng):
    """One lesion on one foot, kept on its tissue: (warming with peak 1 on the foot, dw_per_degc, cooling, valid_share,
    fine_edge_share). valid: the foot pixels heat may occupy. The kept warming is rescaled to peak 1, so the amplitude
    stays the peak surface rise on the foot; valid_share is the share of the warming's mass inside the outline that was
    kept."""
    h, dw_per_degc, cooling, fine_edge_share = lesion_map(spec, temp, mask, centre, layer, pixel_mm, rng)
    detour = tissue_detour(valid, centre)
    kept = along_tissue(h, valid, centre, detour)
    return (kept / kept.max(), dw_per_degc / kept.max(), along_tissue(cooling, valid, centre, detour),
            kept.sum() / h.sum(), fine_edge_share)
