"""Thermal captures of two other cameras, both feet in one image, each foot on its consensus outline.

Two outlines of a foot are at hand. The visible-image outline ('given' in the tables) is IAC-TecMed's own (19 people, each
at T0, T5, T10 and T15), drawn on the visible image aligned with the thermal one. CINVESTAV (foot soles) gives none, so SAM2
drew its outlines on the visible image for this study, prompted with a box around each foot, and the 88 of 108 captures whose
outlines passed its quality check are used. The other is the foot that a thermal segmenter, a U-Net trained on outlines
hand-drawn on thermal images, finds. Either can leak onto background or leg skin, so which pixels are foot is decided by both.
The segmenter's pixels first go to the nearer foot of the visible-image outlines, because where two soles touch it returns one
blob for both (CINVESTAV IR100001, IR100066).

Where the edge sits is then read from the thermal image (foot_outline), since the visible-image outline lies 1-2 pixels
off by parallax and the segmenter, working at 256 px, smooths the toes. A camera blurs the step from skin to ground into
a ramp, and the step lies where the ramp crosses half way between the skin a few millimeters inside and the ground a few
millimeters outside, both taken locally. Within EDGE_SEARCH_MM of the edge, a pixel is foot when it lies on the skin's
side of that half level and not past the skin level itself, since a heel support warmer than the sole is another object.
Where the two levels are close (a leg or the other foot touching, a toe as cold as the floor) the image has no edge and
the pixels both outlines call foot stand. Toes and their gaps are narrower than the millimeters the levels are averaged
over, so in the toe end, which starts from either outline, the edge is the ridge of the temperature gradient between
sure foot and sure ground (a marker watershed); for a blurred step that ridge is the ramp's midpoint, the half level
again. The consensus outline is the result: the connected region holding the deep sole, its interior holes filled.

A capture is left out when its two outlines disagree about the foot itself rather than its rim: Dice below MIN_DICE over
either foot, or below MIN_TOE_DICE within either toe end, where a whole row of toes is at stake yet weighs too little in
the foot's Dice to move it. IAC 4 of 76 and CINVESTAV 9 of 88 are left out.

A capture's 'target' is the foot on the image's right, read as it is, and its 'other' the foot on the image's left,
mirrored, so that both have left-foot geometry (medial edge at low columns), as data.inaoe.load_foot gives INAOE's.

Pixel size. IAC: the foot length from the EUR shoe size in the metadata, over the left foot's outline length in rows,
one value per capture. CINVESTAV: the README's 28 cm over 240 rows, the camera standing at a fixed distance.
"""
import numpy as np
import tifffile
from PIL import Image
from scipy import ndimage
from skimage.segmentation import watershed

from data.inaoe import REPORTED, RUNS

IAC = RUNS / 'datasets/iac_tecmed/extracted/Processed'
IAC_TIMES = ['T0', 'T5', 'T10', 'T15']
CINVESTAV = RUNS / 'datasets/cinvestav_footsoles/extracted'
CINVESTAV_PIXEL_MM = 280 / 240
OUTLINES = REPORTED / 'outlines'     # visible_CINVESTAV, and the segmenter's thermal_IAC and thermal_CINVESTAV
MIN_DICE = 0.90        # below it the two outlines disagree about the foot itself, not its rim
MIN_TOE_DICE = 0.80    # the same within the toe end; both set by looking at the outlines, before any detector read them

EDGE_SEARCH_MM = 4.0   # how far the edge may move from the pixels both outlines call foot
LEVEL_MM = (3.0, 7.0)  # skin and ground are sampled this far inside and outside the outline
LEVEL_SIGMA_MM = 6.0   # the local average over which each level is taken
MIN_SAMPLE_SHARE = 0.05  # the share of a level's local average that sampled pixels must fill
MIN_CONTRAST_C = 1.5   # below this skin-ground difference, either sign, the image has no edge to follow
SKIN_TOLERANCE_C = 0.5 # how far past the skin level a pixel may read before it is another warm object
CORE_MM = 10.0         # the deep sole, which every outline keeps
TOE_END = 0.25         # the front share of the foot's length where a toe one outline dropped is taken from the other
GRADIENT_SIGMA_MM = 1.5
PARALLAX_MM = 2.0      # the visible-image outline's parallax error: how deep the toe-end ridge may cut into the
                       # pixels both outlines call foot


def iac_people():
    return sorted(folder.name for folder in IAC.iterdir() if folder.is_dir())


def iac_metadata(person):
    lines = (IAC / person / f'Metadata_{person}.csv').read_text(encoding='latin-1').splitlines()
    return dict(line.split(';', 1) for line in lines if ';' in line)


def iac_foot_length_cm(person):
    return float(iac_metadata(person)['Foot size (EUR)']) / 1.5 - 1.5


def iac_capture(name):
    """One IAC capture by name, such as 'ADM001_T0'."""
    person, time = name.split('_')
    temp = tifffile.imread(IAC / person / f'{person}_Tmap_{time}.tiff').astype(float)
    masks = [np.array(Image.open(IAC / person / f'{person}_RGB_Mask_{side}_{time}.png')) > 0 for side in 'LR']
    right, left = masks    # of the image: the left foot is on its right
    pixel_mm = iac_foot_length_cm(person) * 10 / (np.ptp(np.where(right.any(1))[0]) + 1)
    return consensus_capture('IAC', name, person, temp, left, right, pixel_mm)


def cinvestav_capture(name):
    """One CINVESTAV capture by name, such as 'IR000062'."""
    temp = np.loadtxt(CINVESTAV / 'CSV' / f'{name}.csv', delimiter=',')
    outlines = np.load(OUTLINES / 'visible_CINVESTAV' / f'{name}.npz')
    return consensus_capture('CINVESTAV', name, name, temp, outlines['image_left'], outlines['image_right'], CINVESTAV_PIXEL_MM)


def dice(a, b):
    return 2 * (a & b).sum() / (a.sum() + b.sum())


def segmenter_foot(visible, other_visible, segmented):
    """The segmenter's component overlapping the visible-image outline most, once each segmenter pixel has gone to the nearer
    foot of the visible-image outlines."""
    nearer = ndimage.distance_transform_edt(~visible) < ndimage.distance_transform_edt(~other_visible)
    components, _ = ndimage.label(segmented & nearer)
    return components == np.bincount(components[visible], minlength=2)[1:].argmax() + 1


def toe_end(foot, pixel_mm):
    """The pixels ahead of the line that cuts off the front TOE_END of the foot's length along its long axis, and the
    band within the foot's width across that axis (EDGE_SEARCH_MM either side), past which toes never reach sideways; in
    left-foot geometry the toes point to row 0."""
    points = np.argwhere(foot).astype(float)
    center = points.mean(0)
    axis = np.linalg.svd(points - center, full_matrices=False)[2][0]
    axis = axis if axis[0] < 0 else -axis
    across_axis = np.array([-axis[1], axis[0]])

    grid = np.indices(foot.shape).reshape(2, -1).T - center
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


def foot_outline(temp, visible, segmenter, others, pixel_mm):
    """The consensus outline: the pixels both outlines call foot, its edge moved to the half level over the body and to
    the gradient ridge in the toe end, which starts from either outline within the foot's width."""
    both = visible & segmenter
    toes, within_width = toe_end(both, pixel_mm)
    start = both | (toes & within_width & (visible | segmenter))
    joined = np.where(toes, ridge_outline(temp, start, both, others, toes, pixel_mm), edge_outline(temp, start, both, others, pixel_mm))
    components, _ = ndimage.label(joined)
    sole = np.bincount(components[ndimage.distance_transform_edt(both) * pixel_mm > CORE_MM]).argmax()
    return ndimage.binary_fill_holes(components == sole)


def toe_dice(visible, segmenter, pixel_mm):
    """Dice of the two outlines within the toe end of their union."""
    toes, _ = toe_end(visible | segmenter, pixel_mm)
    return dice(visible & toes, segmenter & toes)


def consensus_capture(dataset, name, person, temp, image_left, image_right, pixel_mm):
    """images: foot -> temperature, in left-foot geometry; outlines: 'consensus' and 'given' -> foot -> outline, the same way;
    agreement and toe_agreement: the smaller of the two feet's Dice between the visible-image outline and the segmenter, over the foot
    and within its toe end; kept: whether both reach their floor."""
    segmented = np.load(OUTLINES / f'thermal_{dataset}' / f'{name}.npy')
    images = dict(target=temp, other=temp[:, ::-1])
    visible = dict(target=image_right, other=image_left[:, ::-1])
    segmenter = dict(target=segmenter_foot(visible['target'], visible['other'][:, ::-1], segmented),
                     other=segmenter_foot(visible['other'], visible['target'][:, ::-1], segmented[:, ::-1]))
    agreement = min(dice(visible[foot], segmenter[foot]) for foot in images)
    toe_agreement = min(toe_dice(visible[foot], segmenter[foot], pixel_mm) for foot in images)

    others = dict(target=(visible['other'] & segmenter['other'])[:, ::-1], other=(visible['target'] & segmenter['target'])[:, ::-1])
    consensus = {foot: foot_outline(images[foot], visible[foot], segmenter[foot], others[foot], pixel_mm) for foot in images}
    return dict(dataset=dataset, name=name, person=person, pixel_mm=pixel_mm, agreement=agreement, toe_agreement=toe_agreement,
                kept=agreement >= MIN_DICE and toe_agreement >= MIN_TOE_DICE, images=images, outlines=dict(consensus=consensus, given=visible))


def captures():
    """Every IAC and quality-checked CINVESTAV capture, each with its number within its dataset (foot) that a lesions build keys it by."""
    for foot, name in enumerate(f'{person}_{time}' for person in iac_people() for time in IAC_TIMES):
        yield iac_capture(name) | dict(foot=foot)
    for foot, path in enumerate(sorted((OUTLINES / 'visible_CINVESTAV').glob('*.npz'))):
        yield cinvestav_capture(path.stem) | dict(foot=foot)
