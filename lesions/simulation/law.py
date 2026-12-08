"""The lesion law: six conditions that warm the foot of a person with diabetes (configs/lesions.json, each condition's ranges with their
sources), and what a lesion of each adds to a thermogram.

A lesion is inflamed tissue, a shape in a slab of the sole (lesions/simulation/heat.py). draw_lesion draws its condition's parameters:
  width      of its warmth at the skin, at half of the peak. The shape under the skin is sized so that conduction, the layers
             and a callus widen it to that (sized_shape); a deep lesion reads no narrower than its depth lets it
  shape      a spot of one to three Gaussian lobes with an irregular edge, or an area with a flat top; on a share of lesions
             with fainter inflammation in the tissue around it
  callus     a keratin layer over it, thinning out to its edge, which insulates the lesion and cools the skin over it at rest
  wound      a bed without epidermis that evaporates: a sink of heat at the surface, whose cooling the tissue spreads to the skin
             around it, and which keeps part of the lesion's warmth from showing
  foot       the warming of the whole foot that comes with it, as a share of the rise at the lesion: a perfusion rise over the
             foot closes a share of each point's gap to arterial temperature, so a cool toe warms more than a warm arch

solve gives the lesion on one thermogram and at_rise its images at a peak rise. The camera blurs the skin's warmth by its pixel
and optics, and the warmth stays on the foot's tissue, around a gap between toes and not across it. The rise at the lesion is
the peak of its own warmth plus the foot's there. No lesion exceeds the perfusion of inflamed skin (heat.MOST_PERFUSION), which
sets its greatest_rise.
"""
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from skimage.graph import MCP_Geometric

from lesions.planting.placement import TOE_ZONES
from lesions.simulation import heat

CONFIG = json.loads(Path('configs/lesions.json').read_text())
CONDITIONS = CONFIG['conditions']
NARROWEST_CM = 0.3                 # the smallest shape under the skin
OPTICS_PIXELS = 0.4                # sigma of the camera's optics blur, beside its pixel's footprint
UNEVEN = 0.06                      # SD of each of the waves (two to five around it) by which a callus's or a wound's outline departs from an oval
LEAST_DEFICIT_C = 0.5
PERFUSIONS = heat.MOST_PERFUSION * np.geomspace(0.03, 1, 9)      # at which a lesion is solved; its rises lie between them
PARAMETERS = ['width_cm', 'aspect', 'depth_mm', 'thick_mm', 'callus_mm', 'callus_cm', 'surround', 'surround_cm', 'wound_cm', 'wound_cooling_c',
              'wound_suppression', 'whole_foot']     # the draws a build's rows record

_at = (np.arange(heat.PLANE, dtype=np.float32) - heat.PLANE // 2) * heat.STEP_M * 100
ALONG, ACROSS = np.meshgrid(_at, _at, indexing='ij')             # cm from the lesion's center, along the foot and across it


def sites(condition):
    """{zone of lesions/planting/placement.py: the share of the condition's lesions in it}; the sites of ulcers unless it has its own."""
    shares = CONDITIONS[condition].get('sites', CONFIG['ulcer_sites']['share'])
    return {zone: share / sum(shares.values()) for zone, share in shares.items() if share > 0}


def log_normal(rng, law):
    return float(np.clip(law['median'] * law['gsd'] ** rng.normal(), *law['range']))


def draw_lesion(condition, zone, rng):
    """A lesion's parameters in a zone, by its condition's laws; a part that the lesion does not have is zero."""
    law, toe, sole = CONDITIONS[condition], zone in TOE_ZONES, 'heel' if zone == 'heel' else 'forefoot'
    occurs = lambda part: rng.uniform() < law.get(part, dict(share=0))['share']
    lesion = dict(sole=sole, area=law['area'], aspect=rng.uniform(*law['aspect']), orientation=rng.uniform(0, np.pi),
                  lobes=1 + rng.choice(3, p=law.get('lobes', [1, 0, 0])), roughness=rng.uniform(*law.get('roughness', [0, 0])),
                  texture_cm=rng.uniform(0.2, 0.6), shape_seed=int(rng.integers(2 ** 63)),
                  wound_cm=0.0, wound_cooling_c=0.0, wound_suppression=0.0, callus_mm=0.0, surround=0.0, surround_cm=0.0, whole_foot=0.0)

    top = rng.uniform(*law['deep_top_mm'][sole]) if rng.uniform() < law['deep_share'] else CONFIG['dermis_top_mm']
    lesion['thick_mm'] = rng.uniform(*law['thick_mm'])
    lesion['depth_mm'] = top + lesion['thick_mm'] / 2

    open_wound = occurs('wound')
    if open_wound:
        wound = law['wound']
        lesion |= dict(wound_cm=log_normal(rng, wound['diameter_cm']), wound_cooling_c=log_normal(rng, wound['cooling_c']),
                       wound_suppression=rng.uniform(*wound['suppression']))
    lesion['width_cm'] = lesion['wound_cm'] + 2 * rng.uniform(*law['rim_cm']) if 'rim_cm' in law else log_normal(rng, law['width_cm'])
    if toe:
        toe_width = rng.uniform(*CONFIG['toe_width_cm'][zone])
        lesion |= dict(width_cm=min(lesion['width_cm'], toe_width), wound_cm=min(lesion['wound_cm'], 0.7 * toe_width))

    callus = CONFIG['callus']
    if not open_wound and rng.uniform() < law['callus'] * callus['site_share'][zone]:
        lesion['callus_mm'] = rng.uniform(*callus['thickness_mm'])
    lesion['callus_cm'] = max(rng.uniform(*callus['diameter_cm']), lesion['width_cm'])
    if not toe and occurs('surround'):
        lesion |= dict(surround=rng.uniform(*law['surround']['of_peak']), surround_cm=rng.uniform(*law['surround']['width_cm']))
    lesion['surround_at_cm'] = rng.normal(0, 0.125 * lesion['surround_cm'], 2)
    if occurs('whole_foot'):
        lesion['whole_foot'] = rng.uniform(*law['whole_foot']['of_rise'])
    return lesion


def disc(width_cm, at_cm=(0.0, 0.0)):
    return np.exp(-np.log(2) * ((ALONG - at_cm[0]) ** 2 + (ACROSS - at_cm[1]) ** 2) / (width_cm / 2) ** 2)


def oval(lesion, width_cm, at_cm=(0.0, 0.0), angle=0.0):
    """The distance from a point in units of the lesion's oval of that width."""
    along, across, elongation = ALONG - at_cm[0], ACROSS - at_cm[1], np.sqrt(lesion['aspect'])
    u, v = along * np.cos(angle) + across * np.sin(angle), across * np.cos(angle) - along * np.sin(angle)
    return np.hypot(u / elongation, v * elongation) / (width_cm / 2)


def patch(lesion, width_cm, steepness):
    """An area with a flat top, 1 inside and half at an uneven outline of that width: a callus or a wound's bed."""
    rng, around = np.random.default_rng(lesion['shape_seed'] + 2), np.arctan2(ACROSS, ALONG)
    outline = 1 + sum(rng.normal(0, UNEVEN) * np.cos(waves * around + rng.uniform(0, 2 * np.pi)) for waves in range(2, 6))
    return np.exp(-np.log(2) * (oval(lesion, width_cm, angle=lesion['orientation']) / outline) ** steepness)


def edge_texture(lesion):
    """The factor by which inflammation varies over the lesion, which makes its edge irregular."""
    if lesion['roughness'] == 0:
        return 1.0
    noise = np.random.default_rng(lesion['shape_seed'] + 1).normal(size=ALONG.shape).astype(np.float32)
    smooth = ndimage.gaussian_filter(noise, lesion['texture_cm'] / 100 / heat.STEP_M, mode='wrap')
    return np.exp(lesion['roughness'] * smooth / smooth.std())


def shape(lesion, width_cm, texture):
    """The lesion under the skin, peak 1, its width the diameter at half maximum of one lobe; the same draws at every width."""
    rng, radius = np.random.default_rng(lesion['shape_seed']), width_cm / 2
    core = oval(lesion, width_cm, angle=lesion['orientation'])
    if lesion['area']:
        return np.exp(-np.log(2) * core ** 4)
    out = np.exp(-np.log(2) * core ** 2)
    for _ in range(lesion['lobes'] - 1):
        at, angle = rng.normal(0, 0.6, 2) * radius, lesion['orientation'] + rng.normal(0, 0.4)
        out += rng.uniform(0.4, 0.9) * np.exp(-np.log(2) * oval(lesion, width_cm, at, angle) ** 2)
    out = out * texture
    return out / out.max()


def half_width(warmth, pixel_cm=heat.STEP_M * 100):
    """The diameter of the disc with the area on which a map reaches half of its peak."""
    return 2 * np.sqrt((warmth >= 0.5 * warmth.max()).sum() / np.pi) * pixel_cm


def sized_shape(lesion, kernels):
    """The lesion's shape under the skin whose warmth is width_cm wide at the skin, with the fainter inflammation around it."""
    even, texture = np.ones_like(ALONG), edge_texture(lesion)
    widths = np.geomspace(NARROWEST_CM, max(lesion['width_cm'], 2 * NARROWEST_CM), 7)
    at_skin = [half_width(heat.first_order(shape(lesion, width, texture), even, kernels)) for width in widths]
    core = shape(lesion, np.interp(lesion['width_cm'], at_skin, widths), texture)
    if lesion['surround'] > 0:
        around = disc(lesion['surround_cm'], lesion['surround_at_cm'])
        core += lesion['surround'] * heat.first_order(core, even, kernels).max() / heat.first_order(around, even, kernels).max() * around
    return core / core.max()


def on_plane(image, center, pixel_cm, **reading):
    """An image around one of its pixels, on the lesion's plane."""
    return ndimage.map_coordinates(image.astype(np.float32), [ALONG / pixel_cm + center[0], ACROSS / pixel_cm + center[1]], order=1, **reading)


def seen(warmth, center, shape, pixel_cm):
    """A map of the plane as the camera sees it, on the image: averaged over a pixel's footprint and blurred by the optics."""
    pixel = pixel_cm / 100 / heat.STEP_M
    blurred = ndimage.gaussian_filter(ndimage.uniform_filter(warmth, max(int(round(pixel)), 1), mode='constant'), OPTICS_PIXELS * pixel, mode='constant')
    rows, cols = np.indices(shape)
    return ndimage.map_coordinates(blurred, [(rows - center[0]) * pixel + heat.PLANE // 2, (cols - center[1]) * pixel + heat.PLANE // 2], order=1)


def tissue_detour(tissue, center):
    """How much longer (pixels) the path from the center to each pixel is when it stays on the foot's tissue than in open space: 0
    where the straight path runs through tissue, the way around the gap for a pixel across a toe gap, inf with no path."""
    rows, cols = np.where(tissue)
    box = np.s_[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    start = [(int(center[0]) - rows.min(), int(center[1]) - cols.min())]
    through_tissue, _ = MCP_Geometric(np.where(tissue[box], 1.0, np.inf)).find_costs(start)
    open_space, _ = MCP_Geometric(np.ones(through_tissue.shape)).find_costs(start)
    detour = np.full(tissue.shape, np.inf)
    detour[box] = through_tissue - open_space
    return detour


def along_tissue(field, tissue, center, detour):
    """A field around the center on the foot's tissue, read at the length of the path through it: each value times P(r + detour) /
    P(r), P the field's own radial profile, the mean |field| per one-pixel ring made non-increasing."""
    r = np.hypot(*(np.indices(field.shape) - np.reshape(center, (2, 1, 1))))
    ring = r.astype(int)[tissue]
    counts, sums = np.bincount(ring), np.bincount(ring, weights=np.abs(field[tissue]))
    profile = np.minimum.accumulate(np.where(counts > 0, sums / np.maximum(counts, 1), np.inf))
    profile = np.where(np.isfinite(profile), profile, 0.0)
    at = lambda distance: np.interp(distance, np.arange(len(profile)), profile, right=0.0)
    straight = at(r)
    return np.where(tissue & (straight > 0), field * at(r + detour) / np.where(straight > 0, straight, 1.0), 0.0)


def callus_cooling(layers, callus_mm, skin):
    """How far (degC, negative) a keratin layer cools skin at a temperature: between the arteries and the air the callus's
    resistance joins that of the tissue, 1 / G with G = k theta'(0), and the skin's, 1 / h."""
    step = 1e-4
    g = layers[0][0] * (1 - heat.deficit_profile(layers, step)) / step
    covered = 1 / (1 / g + callus_mm / 1000 / heat.KERATIN[0])
    to_air = (heat.T_ART - skin) * (heat.H_SKIN + g) / heat.H_SKIN
    return to_air * (heat.H_SKIN / (heat.H_SKIN + g) - heat.H_SKIN / (heat.H_SKIN + covered))


def solve(lesion, temp, mask, tissue, center, pixel_mm):
    """The lesion centered at an image pixel of a thermogram: its cooling in degC, the same at every rise; its own warmth on the
    image at each of PERFUSIONS, after none; and what at_rise takes from the foot: the gap between its skin and the arteries, and
    the pixel where the lesion's warmth peaks."""
    pixel_cm, layers = pixel_mm / 10, heat.SOLE[lesion['sole']]
    inside = on_plane(mask, center, pixel_cm, mode='constant') > 0.5
    nearest_skin = ndimage.distance_transform_edt(~mask, return_distances=False, return_indices=True)
    deficit = np.maximum(heat.T_ART - on_plane(temp[tuple(nearest_skin)], center, pixel_cm, mode='nearest'), LEAST_DEFICIT_C)
    detour = tissue_detour(tissue, center)
    kept = lambda warmth: along_tissue(seen(warmth, center, mask.shape, pixel_cm), tissue, center, detour)
    cooling, bed = np.zeros(mask.shape), np.zeros(mask.shape)
    if lesion['callus_mm'] > 0:
        covered = callus_cooling(layers, lesion['callus_mm'], heat.T_ART - deficit)
        cooling = kept(patch(lesion, lesion['callus_cm'], 4) * covered * inside)
        deficit = deficit - covered          # at the surface of the callus, where the layers' profile starts
    if lesion['wound_cm'] > 0:
        bed = kept(heat.cooled_from_the_surface(patch(lesion, lesion['wound_cm'], 8) * inside, layers))
        cooling = cooling - lesion['wound_cooling_c'] * bed

    kernels = heat.slab_kernels(lesion['depth_mm'] + lesion['callus_mm'], lesion['thick_mm'], heat.with_callus(lesion['sole'], lesion['callus_mm']))
    warmth = heat.skin_warmth(sized_shape(lesion, kernels) * inside, deficit, kernels, PERFUSIONS)
    images = np.array([np.zeros(mask.shape), *(kept(w) * (1 - lesion['wound_suppression'] * bed) for w in warmth)])
    return dict(cooling=cooling, images=images, peaks=images.max((1, 2)), gap=skin_gap(temp, mask), whole_foot=lesion['whole_foot'],
                at_peak=np.unravel_index(images[-1].argmax(), mask.shape))


def skin_gap(temp, mask):
    """How far a foot's skin lies below arterial temperature, which the warming of the whole foot closes a share of."""
    return np.maximum(heat.T_ART - temp, LEAST_DEFICIT_C) * mask


def greatest_rise(solution):
    """The peak rise at heat.MOST_PERFUSION, where the lesion's own warmth over what the whole foot leaves open and the whole foot's add up."""
    own, gap, share = solution['peaks'][-1], solution['gap'][solution['at_peak']], solution['whole_foot']
    return own / (1 - share + share * own / gap)


def at_rise(solution, rise):
    """What the lesion adds at a peak rise up to the greatest: its own warmth, interpolated between the perfusions solved, and the warming of
    the whole foot."""
    closed = solution['whole_foot'] * rise / solution['gap'][solution['at_peak']]      # the share of the foot's gap that closes
    solved = np.interp((1 - solution['whole_foot']) * rise, (1 - closed) * solution['peaks'], np.arange(len(solution['peaks'])))
    below = min(int(solved), len(PERFUSIONS) - 1)
    part = solved - below
    own = (1 - closed) * ((1 - part) * solution['images'][below] + part * solution['images'][below + 1])
    return own, closed * solution['gap']
