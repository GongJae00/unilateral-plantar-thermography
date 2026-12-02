"""Thermal captures of two other cameras, both feet in one image, each foot on its consensus outline.

IAC-TecMed (19 people, each at T0, T5, T10 and T15) gives an outline per foot drawn on the registered visual
image. malh12 (CINVESTAV foot soles) gives none: its outlines were made for this study by SAM2 on the visual image,
prompted with a box around each foot, and the 88 of 108 captures whose outlines passed its quality check are used
(MALH12_OUTLINES). Either outline can leak onto background or leg skin, so which pixels are foot is decided by both: the
given outline AND the foot that the thermal segmenter, a U-Net trained on outlines hand-drawn on thermal images, finds
there. The segmenter's pixels first go to the nearer given foot, because where two soles touch it returns one blob for
both (malh12 IR100001, IR100066).

Where the edge sits is then read from the thermal image (foot_outline), since the visual-image outline lies 1-2 pixels
off by parallax and the segmenter, working at 256 px, smooths the toes. A camera blurs the step from skin to ground into
a ramp, and the step lies where the ramp crosses half way between the skin a few millimetres inside and the ground a few
millimetres outside, both taken locally. Within EDGE_SEARCH_MM of the edge, a pixel is foot when it lies on the skin's
side of that half level and not past the skin level itself, since a heel support warmer than the sole is another object.
Where the two levels are close (a leg or the other foot touching, a toe as cold as the floor) the image has no edge and
the pixels both outlines call foot stand. Toes and their gaps are narrower than the millimetres the levels are averaged
over, so in the toe end, which starts from either outline, the edge is the ridge of the temperature gradient between
sure foot and sure ground (a marker watershed); for a blurred step that ridge is the ramp's midpoint, the half level
again. The consensus outline is the result: the connected region holding the deep sole, its interior holes filled.

A capture is left out when its two outlines disagree about the foot itself rather than its rim: Dice below MIN_DICE over
either foot, or below MIN_TOE_DICE within either toe end, where a whole row of toes is at stake yet weighs too little in
the foot's Dice to move it. IAC 4 of 76 and malh12 9 of 88 are left out.

The foot on the image's right is named 'L' and read as it is; the foot on the image's left is named 'R' and mirrored,
so both feet have left-foot geometry (medial edge at low columns), as data.inaoe.load_foot gives INAOE's. For IAC the
names follow its mask files (RGB_Mask_L is on the image's right); for malh12, whose outlines carry only image sides,
they are the same convention.

Pixel size. IAC: the foot length from the EUR shoe size in the metadata, over the left foot's outline length in rows,
one value per capture. malh12: the README's 28 cm over 240 rows, the camera standing at a fixed distance.
"""
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image
from scipy import ndimage
from skimage.segmentation import watershed

RUNS = Path(__file__).resolve().parents[1] / 'runs'
IAC = RUNS / 'datasets/iac_tecmed/extracted/Processed'
IAC_TIMES = ['T0', 'T5', 'T10', 'T15']
MALH12 = RUNS / 'datasets/cinvestav_footsoles/extracted'
MALH12_OUTLINES = RUNS / 'explore_2026-11-09/segmentation/malh12_masks_qc'
SEGMENTER = RUNS / 'explore_2026-11-11/seg_pt3_standup/combined'   # the segmenter's stored outputs
MALH12_PIXEL_MM = 280 / 240
MIN_DICE = 0.90        # below it the dataset outline and the segmenter disagree about the foot itself, not its rim
MIN_TOE_DICE = 0.80    # the same within the toe end, set by eye on the outlines of the feet below it, not on any score

EDGE_SEARCH_MM = 4.0   # how far the edge may move from the pixels both outlines call foot
LEVEL_MM = (3.0, 7.0)  # skin and ground are sampled this far inside and outside the outline
LEVEL_SIGMA_MM = 6.0   # the local average over which each level is taken
MIN_SAMPLE_SHARE = 0.05  # the share of a level's local average that sampled pixels must fill
MIN_CONTRAST_C = 1.5   # below this skin-ground difference, either sign, the image has no edge to follow
SKIN_TOLERANCE_C = 0.5 # how far past the skin level a pixel may read before it is another warm object
CORE_MM = 10.0         # the deep sole, which every outline keeps
TOE_END = 0.25         # the front share of the foot's length where a toe one outline dropped is taken from the other
GRADIENT_SIGMA_MM = 1.5
PARALLAX_MM = 2.0      # the visual-image outline's parallax error: how deep the toe-end ridge may cut into the
                       # pixels both outlines call foot


def iac_foot_length_cm(person):
    metadata = (IAC / person / f'Metadata_{person}.csv').read_text(encoding='latin-1').splitlines()
    fields = dict(line.split(';', 1) for line in metadata if ';' in line)
    return float(fields['Foot size (EUR)']) / 1.5 - 1.5


def iac_capture(name):
    """One IAC capture by name, such as 'ADM001_T0'."""
    person, time = name.split('_')
    temp = tifffile.imread(IAC / person / f'{person}_Tmap_{time}.tiff').astype(float)
    outlines = {side: np.array(Image.open(IAC / person / f'{person}_RGB_Mask_{side}_{time}.png')) > 0 for side in 'LR'}
    pixel_mm = iac_foot_length_cm(person) * 10 / (np.ptp(np.where(outlines['L'].any(1))[0]) + 1)
    return consensus_capture('IAC', name, person, temp, outlines['R'], outlines['L'], pixel_mm)


def malh12_capture(name):
    """One malh12 capture by name, such as 'IR000062'."""
    temp = np.loadtxt(MALH12 / 'CSV' / f'{name}.csv', delimiter=',')
    outlines = np.load(MALH12_OUTLINES / f'{name}.npz')
    return consensus_capture('malh12', name, name, temp, outlines['image_left'], outlines['image_right'], MALH12_PIXEL_MM)


def dice(a, b):
    return 2 * (a & b).sum() / (a.sum() + b.sum())


def segmenter_foot(given, other_given, segmented):
    """The segmenter's component overlapping the given outline most, once each segmenter pixel has gone to the nearer
    given foot."""
    nearer = ndimage.distance_transform_edt(~given) < ndimage.distance_transform_edt(~other_given)
    components, _ = ndimage.label(segmented & nearer)
    return components == np.bincount(components[given], minlength=2)[1:].argmax() + 1


def toe_end(foot, pixel_mm):
    """The pixels ahead of the line that cuts off the front TOE_END of the foot's length along its long axis, and the
    band within the foot's width across that axis (EDGE_SEARCH_MM either side), past which toes never reach sideways; in
    left-foot geometry the toes point to row 0."""
    points = np.argwhere(foot).astype(float)
    centre = points.mean(0)
    axis = np.linalg.svd(points - centre, full_matrices=False)[2][0]
    axis = axis if axis[0] < 0 else -axis
    across_axis = np.array([-axis[1], axis[0]])

    grid = np.indices(foot.shape).reshape(2, -1).T - centre
    along, across = (grid @ axis).reshape(foot.shape), (grid @ across_axis).reshape(foot.shape)
    tip, heel = along[foot].max(), along[foot].min()
    front = along >= tip - TOE_END * (tip - heel)
    margin = EDGE_SEARCH_MM / pixel_mm
    within_width = (across >= across[foot].min() - margin) & (across <= across[foot].max() + margin)
    return front, within_width


def local_mean(temp, sample, sigma):
    weight = ndimage.gaussian_filter(sample.astype(float), sigma)
    return ndimage.gaussian_filter(np.where(sample, temp, 0.0), sigma) / np.maximum(weight, 1e-9), weight


def edge_outline(temp, foot, trusted, others, pixel_mm):
    """foot moved onto the half level between its local skin and ground, and kept below the skin level. trusted: the
    pixels both outlines call foot, whose interior is not re-decided and which stand where the image has no edge;
    others: the other foot, neither ground nor this foot, so touching soles cannot take each other's rim."""
    depth = ndimage.distance_transform_edt(foot) * pixel_mm
    away = ndimage.distance_transform_edt(~foot) * pixel_mm
    trusted_depth = ndimage.distance_transform_edt(trusted) * pixel_mm
    near_other = ndimage.binary_dilation(others, iterations=int(round(LEVEL_MM[1] / pixel_mm)))
    skin_sample = foot & (depth >= LEVEL_MM[0]) & (depth <= LEVEL_MM[1])
    ground_sample = ~foot & ~near_other & (away >= LEVEL_MM[0]) & (away <= LEVEL_MM[1])
    sigma = LEVEL_SIGMA_MM / pixel_mm
    skin, skin_weight = local_mean(temp, skin_sample, sigma)
    ground, ground_weight = local_mean(temp, ground_sample, sigma)
    contrast = np.where((skin_weight > MIN_SAMPLE_SHARE) & (ground_weight > MIN_SAMPLE_SHARE), skin - ground, 0.0)
    half = (skin + ground) / 2

    reach = foot | (away <= EDGE_SEARCH_MM)
    has_edge = np.abs(contrast) >= MIN_CONTRAST_C
    toward_skin = np.sign(contrast)                        # a foot colder than its floor has an edge too
    on_ramp = (temp - half) * toward_skin >= 0
    past_skin = (temp - skin) * toward_skin > SKIN_TOLERANCE_C
    candidate = reach & ~others & np.where(has_edge, on_ramp & (foot | ~past_skin), trusted)
    return candidate | (trusted_depth > EDGE_SEARCH_MM)    # the interior is not re-decided: a cold ulcer bed stays foot


def ridge_outline(temp, start, trusted, others, region, pixel_mm):
    """Within region, the foot as the watershed basin of the temperature gradient flooded from sure foot (the trusted
    interior) against sure ground (beyond EDGE_SEARCH_MM of the start outline, and the other foot). A piece outside the
    trusted outline that the flood carried right up to sure ground met no ridge on its way: it is a warm object touching
    the toes, not a toe, and is dropped. The basin may cut no deeper than PARALLAX_MM into the trusted outline: cold
    toes make the sole's own edge with them steeper than their edge with the floor, and the ridge would follow the
    sole's edge and cut the toes."""
    trusted_depth = ndimage.distance_transform_edt(trusted) * pixel_mm
    sure_foot = trusted_depth > EDGE_SEARCH_MM
    sure_ground = (ndimage.distance_transform_edt(~start) * pixel_mm > EDGE_SEARCH_MM) | others
    gradient = ndimage.gaussian_gradient_magnitude(temp, GRADIENT_SIGMA_MM / pixel_mm)
    basin = watershed(gradient, np.where(sure_foot, 2, np.where(sure_ground, 1, 0))) == 2
    pieces, _ = ndimage.label(basin & ~trusted & region)
    unbounded = np.unique(pieces[basin & ndimage.binary_dilation(sure_ground)])
    bounded = basin & ~np.isin(pieces, unbounded[unbounded > 0])
    return (bounded | (trusted_depth > PARALLAX_MM)) & region


def foot_outline(temp, given, segmenter, others, pixel_mm):
    """The consensus outline: the pixels both outlines call foot, its edge moved to the half level over the body and to
    the gradient ridge in the toe end, which starts from either outline within the foot's width."""
    both = given & segmenter
    toes, within_width = toe_end(both, pixel_mm)
    start = both | (toes & within_width & (given | segmenter))
    joined = np.where(toes, ridge_outline(temp, start, both, others, toes, pixel_mm), edge_outline(temp, start, both, others, pixel_mm))
    components, _ = ndimage.label(joined)
    sole = np.bincount(components[ndimage.distance_transform_edt(both) * pixel_mm > CORE_MM]).argmax()
    return ndimage.binary_fill_holes(components == sole)


def toe_dice(given, segmenter, pixel_mm):
    """Dice of the two outlines within the toe end of their union."""
    toes, _ = toe_end(given | segmenter, pixel_mm)
    return dice(given & toes, segmenter & toes)


def consensus_capture(dataset, name, person, temp, image_left, image_right, pixel_mm):
    """feet: side -> (temperature, consensus outline), left-foot geometry; given: the dataset outlines, the same way;
    agreement and toe_agreement: the smaller of the two feet's Dice between dataset outline and segmenter, over the foot
    and within its toe end; kept: whether both reach their floor."""
    segmented = np.load(SEGMENTER / dataset.lower() / f'{name}.npy')
    temps = dict(L=temp, R=temp[:, ::-1])
    given = dict(L=image_right, R=image_left[:, ::-1])
    segmenter = dict(L=segmenter_foot(given['L'], given['R'][:, ::-1], segmented),
                     R=segmenter_foot(given['R'], given['L'][:, ::-1], segmented[:, ::-1]))
    agreement = min(dice(given[side], segmenter[side]) for side in 'LR')
    toe_agreement = min(toe_dice(given[side], segmenter[side], pixel_mm) for side in 'LR')

    other_foot = dict(L=(given['R'] & segmenter['R'])[:, ::-1], R=(given['L'] & segmenter['L'])[:, ::-1])
    outlines = {side: foot_outline(temps[side], given[side], segmenter[side], other_foot[side], pixel_mm) for side in 'LR'}
    return dict(dataset=dataset, name=name, person=person, pixel_mm=pixel_mm, agreement=agreement, toe_agreement=toe_agreement,
                kept=agreement >= MIN_DICE and toe_agreement >= MIN_TOE_DICE,
                feet={side: (temps[side], outlines[side]) for side in 'LR'}, given=given)


def captures():
    """Every IAC and QC-passed malh12 capture, in the order the lesion builds number them."""
    for person in sorted(p.name for p in IAC.iterdir() if p.is_dir()):
        for time in IAC_TIMES:
            yield iac_capture(f'{person}_{time}')
    for path in sorted(MALH12_OUTLINES.glob('*.npz')):
        yield malh12_capture(path.stem)
