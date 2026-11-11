"""Thermal captures of two other cameras, both feet in one image, each foot on its consensus outline.

IAC-TecMed (19 people, each at T0, T5, T10 and T15) gives an outline per foot drawn on the registered visual
image; malh12 (CINVESTAV foot soles) has outlines from its visual image, of which the 88 that passed QC are used. Either
outline can leak onto background or leg skin, so each foot is read on the consensus outline: the dataset outline AND the
foot that the N161 thermal-label segmenter finds there. The segmenter's pixels first go to the nearer given foot,
because where two soles touch it returns one blob for both (malh12 IR100001, IR100066; N169). A capture whose two
outlines disagree on either foot (Dice below MIN_DICE) is left out: IAC 1 of 76, malh12 6 of 88.

The foot on the image's right is named 'L' and read as it is; the foot on the image's left is named 'R' and mirrored,
so both feet have left-foot geometry (medial edge at low columns), as data.inaoe.load_foot gives INAOE's. For IAC the
names follow its mask files (RGB_Mask_L is on the image's right); for malh12, whose outlines carry only image sides,
they are the same convention.

Pixel size. IAC: the foot length from the EUR shoe size in the metadata, over the left foot's outline length in rows,
one value per capture. malh12: the README's 28 cm over 240 rows, the camera standing at a fixed distance.
(lab/external_pairs.build had a second IAC scale, depth over a focal length fitted across people; it is not used.)
"""
import os
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image
from scipy import ndimage

DATA = Path(os.environ['RESEARCH_DATA_ROOT'])
IAC = DATA / 'datasets/iac_tecmed/extracted/Processed'
IAC_TIMES = ['T0', 'T5', 'T10', 'T15']
MALH12 = DATA / 'datasets/cinvestav_footsoles/extracted'
MALH12_OUTLINES = DATA / 'experiments/plantar-thermal-reference/explore_2026-11-09/segmentation/malh12_masks_qc'
SEGMENTER = DATA / 'experiments/plantar-thermal-reference/explore_2026-11-11/seg_pt3_standup/combined'   # N161 outputs
MALH12_PIXEL_MM = 280 / 240
MIN_DICE = 0.90   # below it the dataset outline and the segmenter disagree about the foot itself, not its rim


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


def consensus(given, other_given, segmented):
    """The given outline AND the segmenter's foot, with the Dice of the two outlines. The segmenter's foot is its
    component overlapping the given outline most, once each segmenter pixel has gone to the nearer given foot."""
    nearer = ndimage.distance_transform_edt(~given) < ndimage.distance_transform_edt(~other_given)
    components, _ = ndimage.label(segmented & nearer)
    foot = components == np.bincount(components[given], minlength=2)[1:].argmax() + 1
    return given & foot, dice(given, foot)


def consensus_capture(dataset, name, person, temp, image_left, image_right, pixel_mm):
    """feet: side -> (temperature, consensus outline), left-foot geometry; given: the dataset outlines, the same way;
    agreement: the smaller of the two feet's Dice between dataset outline and segmenter."""
    segmented = np.load(SEGMENTER / dataset.lower() / f'{name}.npy')
    left, left_dice = consensus(image_right, image_left, segmented)
    right, right_dice = consensus(image_left[:, ::-1], image_right[:, ::-1], segmented[:, ::-1])
    return dict(dataset=dataset, name=name, person=person, pixel_mm=pixel_mm, agreement=min(left_dice, right_dice),
                feet=dict(L=(temp, left), R=(temp[:, ::-1], right)),
                given=dict(L=image_right, R=image_left[:, ::-1]))


def captures():
    """Every IAC and QC-passed malh12 capture, in the order lab/lesion_v3.py numbers them."""
    for person in sorted(p.name for p in IAC.iterdir() if p.is_dir()):
        for time in IAC_TIMES:
            yield iac_capture(f'{person}_{time}')
    for path in sorted(MALH12_OUTLINES.glob('*.npz')):
        yield malh12_capture(path.stem)
