"""Thermal captures of two other cameras, both feet in one image, each foot on the outline that data/outlines.py drew.

IAC-TecMed has 19 people, each captured at T0, T5, T10 and T15. CINVESTAV (foot soles) has 108 captures without names, of
which the 88 whose outline on the visible image passed a check by eye are read.

data/outlines.py draws the outlines from each capture's thermal and visible image and from two rougher outlines made for this
study, which lie in OUTLINES: 'visible', each foot on the visible image, by SAM2 prompted with a box around it, and 'thermal',
the foot pixels that a U-Net finds, trained on PT-3's outlines and on outlines drawn for this study on STANDUP.

A capture is left out when the outline at hand on the visible image, IAC-TecMed's own or CINVESTAV's SAM2 one, and the thermal
one disagree about the foot itself rather than its rim: Dice below MIN_DICE over either foot, or below MIN_TOE_DICE within
either toe end, where a whole row of toes is at stake yet weighs too little in the foot's Dice to move it. IAC 4 of 76 and
CINVESTAV 9 of 88 are left out.

A capture's 'target' is the foot on the image's right, read as it is, and its 'other' the foot on the image's left,
mirrored, so that both have left-foot geometry (medial edge at low columns), as data.inaoe.load_foot gives INAOE's.

Pixel size. IAC: the foot length from the EUR shoe size in the metadata, over the left foot's length in rows on the set's own
outline, one value per capture. CINVESTAV: the README's 28 cm over 240 rows, the camera standing at a fixed distance.
"""
import numpy as np
import tifffile
from PIL import Image
from scipy import ndimage

from data.inaoe import REPORTED, RUNS

IAC = RUNS / 'datasets/iac_tecmed/extracted/Processed'
IAC_TIMES = ['T0', 'T5', 'T10', 'T15']
CINVESTAV = RUNS / 'datasets/cinvestav_footsoles/extracted'
CINVESTAV_PIXEL_MM = 280 / 240
OUTLINES = REPORTED / 'outlines'     # per set (IAC, CINVESTAV): visible_, thermal_, and read_, the ones data/outlines.py writes
MIN_DICE = 0.90        # below it the two outlines disagree about the foot itself, not its rim
MIN_TOE_DICE = 0.80    # the same within the toe end; both set by looking at the outlines, before any detector read them
TOE_END = 0.25         # the front share of the foot's length that toe_agreement reads


def iac_people():
    return sorted(folder.name for folder in IAC.iterdir() if folder.is_dir())


def iac_metadata(person):
    lines = (IAC / person / f'Metadata_{person}.csv').read_text(encoding='latin-1').splitlines()
    return dict(line.split(';', 1) for line in lines if ';' in line)


def iac_foot_length_cm(person):
    return float(iac_metadata(person)['Foot size (EUR)']) / 1.5 - 1.5


def rough_outlines(dataset, name):
    """The feet on the image's left and on its right as drawn on the visible image, and the thermal segmenter's foot pixels."""
    visible = np.load(OUTLINES / f'visible_{dataset}' / f'{name}.npz')
    return (visible['image_left'], visible['image_right']), np.load(OUTLINES / f'thermal_{dataset}' / f'{name}.npy') > 0


def iac_capture(name):
    """One IAC capture by name, such as 'ADM001_T0'."""
    person, time = name.split('_')
    temp = tifffile.imread(IAC / person / f'{person}_Tmap_{time}.tiff').astype(float)
    own = [np.array(Image.open(IAC / person / f'{person}_RGB_Mask_{side}_{time}.png')) > 0 for side in 'RL']    # the right foot is on the image's left
    pixel_mm = iac_foot_length_cm(person) * 10 / (np.ptp(np.where(own[1].any(1))[0]) + 1)
    return capture('IAC', name, person, temp, own, pixel_mm)


def cinvestav_capture(name):
    """One CINVESTAV capture by name, such as 'IR000062'."""
    temp = np.loadtxt(CINVESTAV / 'CSV' / f'{name}.csv', delimiter=',')
    return capture('CINVESTAV', name, name, temp, rough_outlines('CINVESTAV', name)[0], CINVESTAV_PIXEL_MM)


def dice(a, b):
    return 2 * (a & b).sum() / (a.sum() + b.sum())


def nearest_piece(visible, other_visible, segmented):
    """The thermal segmenter's component overlapping a foot's visible-image outline most, once each of its pixels has gone to
    the nearer foot, because where two soles touch it returns one blob for both."""
    nearer = ndimage.distance_transform_edt(~visible) < ndimage.distance_transform_edt(~other_visible)
    components, _ = ndimage.label(segmented & nearer)
    return components == np.bincount(components[visible], minlength=2)[1:].argmax() + 1


def front(foot, share):
    """The pixels ahead of the line that cuts off the front share of the foot's length along its long axis; toes point to row 0."""
    points = np.argwhere(foot).astype(float)
    center = points.mean(0)
    axis = np.linalg.svd(points - center, full_matrices=False)[2][0]
    along = ((np.indices(foot.shape).reshape(2, -1).T - center) @ (axis if axis[0] < 0 else -axis)).reshape(foot.shape)
    return along >= along[foot].max() - share * np.ptp(along[foot])


def agreement(visible, other_visible, segmented):
    """Dice of a foot's two rough outlines over the foot and within the toe end of their union."""
    thermal = nearest_piece(visible, other_visible, segmented)
    toes = front(visible | thermal, TOE_END)
    return dice(visible, thermal), dice(visible & toes, thermal & toes)


def capture(dataset, name, person, temp, own, pixel_mm):
    """own: the feet on the image's left and right on the visible image, by which the capture is checked. agreement and toe_agreement: the smaller of the two
    feet's Dice between it and the thermal segmenter, over the foot and within its toe end; kept: whether both reach their floor."""
    segmented = rough_outlines(dataset, name)[1]
    whole, toes = np.min([agreement(*own, segmented), agreement(*own[::-1], segmented)], 0)
    return dict(dataset=dataset, name=name, person=person, pixel_mm=pixel_mm, temp=temp, own=own, agreement=whole, toe_agreement=toes,
                kept=whole >= MIN_DICE and toes >= MIN_TOE_DICE)


def outlined_feet(capture):
    """{foot: (its temperature image, its outline)} of a capture, both in left-foot geometry."""
    read = np.load(OUTLINES / f"read_{capture['dataset']}" / f"{capture['name']}.npz")
    return dict(target=(capture['temp'], read['image_right']), other=(capture['temp'][:, ::-1], read['image_left'][:, ::-1]))


def captures():
    """Every IAC and checked CINVESTAV capture, each with its number within its dataset (foot) that a lesions build keys it by."""
    for foot, name in enumerate(f'{person}_{time}' for person in iac_people() for time in IAC_TIMES):
        yield iac_capture(name) | dict(foot=foot)
    for foot, path in enumerate(sorted((OUTLINES / 'visible_CINVESTAV').glob('*.npz'))):
        yield cinvestav_capture(path.stem) | dict(foot=foot)
