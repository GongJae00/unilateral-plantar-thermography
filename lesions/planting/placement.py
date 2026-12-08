"""Where a planted lesion sits: a center drawn by anatomy on any foot, in nine zones.

A foot's frame is the rigid atlas fit of its trimmed outline (data.layer.atlas.cell_points): u runs along the foot from the
toe tip (0) to the heel (1), v across it from the medial edge (0); every foot has left-foot geometry. Three landmarks
are read on the trimmed outline in that frame: the medial and the lateral widest points of the forefoot (first and
fifth metatarsal heads) and the heel's back point. The metatarsal-head zones lie along the line between the two widest
points. The toe zones lie in a band behind the outline's front edge, which an outline keeps at the toe tips even where
it runs over the toe gaps, and no closer than BALL_GAP_U to the head line, so that a toe center does not sit on the ball.
On a column whose front edge lies within the band's shallowest depth plus BALL_GAP_U of the head line, the band keeps its
shallowest depth instead. The midfoot lies between the head line and the heel, the heel zone ahead of its back point. Zones
are boxes in those coordinates, so a center inside its box is inside its zone by construction.

A center is drawn uniformly in its zone's box and kept only on a reliable foot pixel of the trimmed outline: reliability
above 0.5 (at least 2 mm inside, since the edge ramp reaches 1 at 4 mm) with the gate at PLACEMENT_GATE_DROP_C, so a steep
pixel colder than its surround, such as a toe gap, is never a center. Otherwise it is drawn again.
"""
import numpy as np
from scipy import ndimage
from skimage.measure import find_contours

from data.layer.atlas import cell_points, cells_origin
from data.layer.cells import reliability, trimmed_outline

PLACEMENT_GATE_DROP_C = 0.0       # stricter than the layer's 0.5: no center on any steep pixel colder than its surround
# Where along the foot the widest points are searched: around the heads, near 0.30 medially and 0.37 laterally, and ahead of
# the arch's side and the fifth metatarsal's base, which are wider on some feet.
MEDIAL_U, LATERAL_U = (0.20, 0.36), (0.24, 0.42)
BALL_GAP_U = 0.06        # toe centers at least this far in front of the head line (about 1.5 cm on a 25 cm foot)

# Forefoot zones on the metatarsal-head line: t from the medial widest point (0) to the lateral one (1), du the offset
# along the foot from the line (negative: toward the toes). Toe zones: t across as for the heads, depth behind the
# outline's front edge at that column (hallux pad 0.6-2.3 cm behind the tip, lesser toes 0.5-1.5 cm).
LINE_ZONES = {'MTH1': ([0.10, 0.26], [-0.03, 0.03]),
              'MTH2': ([0.30, 0.42], [-0.05, 0.01]),
              'MTH3_4': ([0.46, 0.70], [-0.04, 0.02]),
              'MTH5': ([0.76, 0.90], [-0.02, 0.04])}
TOE_ZONES = {'hallux': ([0.08, 0.36], [0.025, 0.09]),
             'toes2_5': ([0.42, 0.90], [0.02, 0.06])}
# Midfoot: f from the head line's mean u (0) to the heel's back point (1), v across the fitted width.
MIDFOOT_ZONES = {'midfoot_central': ([0.22, 0.48], [0.35, 0.60]),
                 'midfoot_lateral': ([0.22, 0.52], [0.70, 0.85])}
HEEL_ZONE = ([-0.17, -0.07], [-0.14, 0.14])    # u from the heel's back point, v from its v
ZONES = [*TOE_ZONES, *LINE_ZONES, *MIDFOOT_ZONES, 'heel']
MAX_TRIES = 200


def largest(mask, neighbors=None):
    components, _ = ndimage.label(mask, neighbors)
    return components == np.bincount(components.ravel())[1:].argmax() + 1


def foot_frame(temp, mask, pixel_mm):
    """The pixels a center may take (reliable) and those a lesion's heat may occupy (tissue: inside the outline and kept by
    the layer's gate; the rim is kept, so that a lesion does not depend on the layer's 4 mm trust ramp). A center lies on the
    tissue's one large piece: not in a hole that the outline leaves between toes, nor on a few pixels apart. Also the uv -> image map
    of the trimmed outline's rigid atlas fit, its three landmarks in uv and its front edge. The fit converts the atlas
    truncation with the capture's own pixel size (the layer's cells use data.layer.cells' fit pixel instead)."""
    trimmed = largest(ndimage.binary_fill_holes(trimmed_outline(temp, mask, pixel_mm)))
    cells = cell_points(trimmed, pixel_mm)
    origin, basis = cells_origin(cells), cells[1]
    contour = max(find_contours(np.pad(trimmed, 1).astype(float), 0.5), key=len) - 1
    uv = (contour - origin) @ np.linalg.inv(basis)

    medial_band = (uv[:, 0] > MEDIAL_U[0]) & (uv[:, 0] < MEDIAL_U[1])
    lateral_band = (uv[:, 0] > LATERAL_U[0]) & (uv[:, 0] < LATERAL_U[1])
    medial = uv[medial_band][uv[medial_band, 1].argmin()]
    lateral = uv[lateral_band][uv[lateral_band, 1].argmax()]
    heel = uv[uv[:, 0].argmax()]

    # The outline's front edge: the smallest u in each of 50 bins across the foot, read between bins by interpolation.
    bins = np.linspace(0, 1, 51)
    distal = uv[uv[:, 0] < 0.5]
    front = np.array([distal[(distal[:, 1] >= a) & (distal[:, 1] < b), 0].min(initial=np.inf) for a, b in zip(bins[:-1], bins[1:])])
    known = np.isfinite(front)
    front_u = lambda v: np.interp(v, ((bins[:-1] + bins[1:]) / 2)[known], front[known])

    tissue = (reliability(temp, mask, pixel_mm) > 0) & mask
    return dict(reliable=(reliability(temp, trimmed, pixel_mm, PLACEMENT_GATE_DROP_C) > 0.5) & largest(tissue, np.ones((3, 3))), tissue=tissue,
                origin=origin, basis=basis, medial=medial, lateral=lateral, heel=heel, front_u=front_u)


def zone_point(frame, zone, between):
    """The uv point of the zone's box at between(low, high) on each side, in the coordinates the zone is defined in."""
    medial, lateral, heel = frame['medial'], frame['lateral'], frame['heel']
    if zone in LINE_ZONES:
        t_range, du_range = LINE_ZONES[zone]
        return medial + between(*t_range) * (lateral - medial) + np.array([between(*du_range), 0.0])
    if zone in TOE_ZONES:
        t_range, depth_range = TOE_ZONES[zone]
        line_u, v = medial + between(*t_range) * (lateral - medial)
        front = frame['front_u'](v)
        deepest = max(min(front + depth_range[1], line_u - BALL_GAP_U), front + depth_range[0])
        return np.array([between(front + depth_range[0], deepest), v])
    if zone in MIDFOOT_ZONES:
        f_range, v_range = MIDFOOT_ZONES[zone]
        line_u = (medial[0] + lateral[0]) / 2
        return np.array([line_u + between(*f_range) * (heel[0] - line_u), between(*v_range)])
    du_range, dv_range = HEEL_ZONE
    return heel + np.array([between(*du_range), between(*dv_range)])


def draw(frame, zone, rng):
    """The image row and column of a center: the first of at most MAX_TRIES points drawn in the zone that lands on a reliable
    pixel."""
    reliable = frame['reliable']
    for _ in range(MAX_TRIES):
        row, col = np.round(frame['origin'] + zone_point(frame, zone, rng.uniform) @ frame['basis']).astype(int)
        if 0 <= row < reliable.shape[0] and 0 <= col < reliable.shape[1] and reliable[row, col]:
            return np.array([row, col])


def nearest_zone(frame, pixels):
    """The zone whose middle lies nearest to each pixel (row, column) in the foot's uv coordinates, scaled to its length and width."""
    uv = (pixels - frame['origin']) @ np.linalg.inv(frame['basis'])
    middles = np.array([zone_point(frame, zone, lambda low, high: (low + high) / 2) for zone in ZONES])
    size = np.linalg.norm(frame['basis'], axis=1)
    return np.array(ZONES)[np.hypot(*((uv[:, None] - middles) * size).transpose(2, 0, 1)).argmin(1)]


def lesion_center(zone):
    """A lesion's center on the cells: the centroid of its zone, in cells."""
    return np.argwhere(zone).mean(0)


def peak_distance(cell, zone, cm):
    """Distance in cm from a cell to the lesion: 0 on it, else the distance to its center; cm is the (row, col) cell size."""
    return 0.0 if zone[tuple(cell)] else float(np.hypot(*((np.array(cell) - lesion_center(zone)) * cm)))


def map_peak(values, zone, cm):
    """(largest value of a map, distance in cm from its cell to the lesion); NaN distance where no value is finite."""
    peak = np.unravel_index(values.argmax(), values.shape)
    return values[peak], peak_distance(peak, zone, cm) if np.isfinite(values[peak]) else np.nan
