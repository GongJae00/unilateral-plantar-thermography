"""Where a virtual lesion sits: a centre drawn by anatomy on any foot, in nine zones (protocol addendum 8).

A foot's frame is the rigid atlas fit of its trimmed outline (layer.atlas.cell_points): u runs along the foot from the
toe tip (0) to the heel (1), v across it from the medial edge (0); every foot has left-foot geometry. Three landmarks
are read on the trimmed outline in that frame: the medial and the lateral widest points of the forefoot (first and
fifth metatarsal heads) and the heel's back point. The metatarsal-head zones lie along the line between the two widest
points. The toe zones lie in a band behind the outline's front edge, which an outline keeps at the toe tips even where
it runs over the toe gaps, and no closer than BALL_GAP_U to the head line, so a toe centre does not sit on the ball; on a column whose front edge lies within the band's shallowest depth plus BALL_GAP_U of the head line, the band
keeps its shallowest depth and the gap is not kept. The midfoot lies between the head line and the heel, the heel zone ahead of its back point. Zones are boxes in
those coordinates, so a centre inside its box is inside its zone by construction.

A centre is drawn uniformly in its zone's box and kept only on a reliable foot pixel of the trimmed outline: reliability
above 0.5 (at least 2 mm inside, since the edge ramp reaches 1 at 4 mm) with the gate at PLACEMENT_GATE_DROP_C, so a steep
pixel colder than its surround, such as a toe gap, is never a centre. Otherwise it is drawn again.
"""
import numpy as np
from scipy import ndimage
from skimage.measure import find_contours

from data.inaoe import GRID
from layer.atlas import cell_points
from layer.cells import reliability, trimmed_outline

MAX_TRIES = 200
PLACEMENT_GATE_DROP_C = 0.0       # stricter than the layer's 0.5: no centre on any steep pixel colder than its surround
MEDIAL_U, LATERAL_U = (0.20, 0.36), (0.24, 0.42)   # landmark search windows along the foot
BALL_GAP_U = 0.06        # toe centres at least this far in front of the head line (about 1.5 cm on a 25 cm foot)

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


def largest(mask):
    components, _ = ndimage.label(mask)
    return components == np.bincount(components.ravel())[1:].argmax() + 1


def foot_frame(temp, mask, pixel_mm):
    """The trimmed outline's reliable pixels, the uv -> image map of its rigid atlas fit, and its three landmarks in uv.
    The fit converts the atlas truncation with the capture's own pixel size (the layer's cells use
    layer.cells' fit pixel instead)."""
    trimmed = largest(ndimage.binary_fill_holes(trimmed_outline(temp, mask, pixel_mm)))
    points, basis = cell_points(trimmed, pixel_mm)
    origin = points[0] - np.array([0.5 / GRID[0], 0.5 / GRID[1]]) @ basis
    contour = max(find_contours(np.pad(trimmed, 1).astype(float), 0.5), key=len) - 1
    uv = (contour - origin) @ np.linalg.inv(basis)

    # Search windows: with 0.20-0.50 the widest point fell on the arch side or, laterally, on the fifth metatarsal
    # base in 8-26 % of feet (head line up to 4 cm behind the ball); the heads sit near u 0.30 medially, 0.37 laterally.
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

    reliable = reliability(temp, trimmed, pixel_mm, PLACEMENT_GATE_DROP_C) > 0.5
    return dict(trimmed=trimmed, reliable=reliable, origin=origin, basis=basis, contour=contour,
                medial=medial, lateral=lateral, heel=heel, front_u=front_u)


def zone_point(frame, zone, rng):
    """One uv point drawn uniformly in the zone's box, in the coordinates the zone is defined in."""
    medial, lateral, heel = frame['medial'], frame['lateral'], frame['heel']
    if zone in LINE_ZONES:
        t_range, du_range = LINE_ZONES[zone]
        return medial + rng.uniform(*t_range) * (lateral - medial) + np.array([rng.uniform(*du_range), 0.0])
    if zone in TOE_ZONES:
        t_range, depth_range = TOE_ZONES[zone]
        line_u, v = medial + rng.uniform(*t_range) * (lateral - medial)
        front = frame['front_u'](v)
        deepest = max(min(front + depth_range[1], line_u - BALL_GAP_U), front + depth_range[0])
        return np.array([rng.uniform(front + depth_range[0], deepest), v])
    if zone in MIDFOOT_ZONES:
        f_range, v_range = MIDFOOT_ZONES[zone]
        line_u = (medial[0] + lateral[0]) / 2
        return np.array([line_u + rng.uniform(*f_range) * (heel[0] - line_u), rng.uniform(*v_range)])
    du_range, dv_range = HEEL_ZONE
    return heel + np.array([rng.uniform(*du_range), rng.uniform(*dv_range)])


def draw(frame, zone, rng):
    """(image row and column of a centre on a reliable foot pixel, draws used); the centre is None when MAX_TRIES draws
    found no reliable pixel in the zone."""
    reliable = frame['reliable']
    for tries in range(1, MAX_TRIES + 1):
        row, col = np.round(frame['origin'] + zone_point(frame, zone, rng) @ frame['basis']).astype(int)
        if 0 <= row < reliable.shape[0] and 0 <= col < reliable.shape[1] and reliable[row, col]:
            return np.array([row, col]), tries
    return None, MAX_TRIES


def peak_distance(cell, zone, cm):
    """Distance in cm from a cell to the lesion's centre, the centroid of its zone's cells; cm is the (row, col) cell size."""
    return float(np.hypot(*((np.array(cell) - np.argwhere(zone).mean(0)) * cm)))
