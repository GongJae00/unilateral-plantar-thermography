"""Thermal captures of three other cameras, both feet in one image.

IAC-TecMed has 19 people, each captured at T0, T5, T10 and T15. CINVESTAV (foot soles) has 108 captures without names. ONE_FOOT of
them show a single foot and are left out, since a capture is read on both. Their feet are read on the outlines that data/sets/outlines.py
drew. STANDUP has people with diabetes in three groups of risk (R0 to R2), none with an ulcer or an amputation, and is read before
its cold stress, one capture a person. Its images are 8-bit gray over a temperature range printed on each, which the listing in
OUTLINES holds beside the outlines, drawn automatically and corrected by hand. The image as stored is the sensor's enlarged
STANDUP_ENLARGED times, and it is read on the sensor's pixels, so that a planted lesion is no sharper than the camera sees.

A capture's 'target' is the foot on the image's right, read as it is, and its 'other' the foot on the image's left,
mirrored, so that both have left-foot geometry (medial edge at low columns), as data.sets.inaoe.load_foot gives INAOE's.

Pixel size. IAC: the foot length from the EUR shoe size in the metadata, over the left foot's length in rows on the set's own
outline, one value per capture. CINVESTAV: the README's 28 cm over 240 rows, the camera standing at a fixed distance. STANDUP, which
gives neither: the size at which the mean length of a capture's two feet is STANDUP_FOOT_CM, the foot length of men and women in Peru
(24.53 and 22.42 cm, the means of both feet in Apaza-Vilca and Huaman-Mamani's 78 adults of Puno), weighted by its 54 men and 91 women.
"""
import numpy as np
import pandas as pd
import tifffile
from PIL import Image

from data.sets.inaoe import REPORTED, RUNS

IAC = RUNS / 'datasets/iac_tecmed/extracted/Processed'
IAC_TIMES = ['T0', 'T5', 'T10', 'T15']
CINVESTAV = RUNS / 'datasets/cinvestav_footsoles/extracted'
CINVESTAV_PIXEL_MM = 280 / 240
CINVESTAV_PEOPLE = 17     # in its 108 captures, by Teixeira et al. 2026, doi:10.1177/19322968261432639
ONE_FOOT = {'IR000097', 'IR000098', 'IR000099', 'IR100105', 'IR100106'}
STANDUP = RUNS / 'datasets/standup/extracted/STANDUP_Database'
STANDUP_ENLARGED, STANDUP_FOOT_CM = 4, 23.2
OUTLINES = REPORTED / 'outlines'     # per set (IAC, CINVESTAV, STANDUP): read_, the outlines read here, and the rough ones data/sets/outlines.py learns from


def iac_people():
    return sorted(folder.name for folder in IAC.iterdir() if folder.is_dir())


def iac_metadata(person):
    lines = (IAC / person / f'Metadata_{person}.csv').read_text(encoding='latin-1').splitlines()
    return dict(line.split(';', 1) for line in lines if ';' in line)


def iac_foot_length_cm(person):
    return float(iac_metadata(person)['Foot size (EUR)']) / 1.5 - 1.5


def iac_own_outlines(name):
    """The set's own outlines of the feet on the image's left and on its right; the right foot is on the image's left."""
    person, time = name.split('_')
    return tuple(np.array(Image.open(IAC / person / f'{person}_RGB_Mask_{side}_{time}.png')) > 0 for side in 'RL')


def iac_capture(name):
    """One IAC capture by name, such as 'ADM001_T0'."""
    person, time = name.split('_')
    _, left_foot = iac_own_outlines(name)
    pixel_mm = iac_foot_length_cm(person) * 10 / (np.ptp(np.where(left_foot.any(1))[0]) + 1)
    return dict(dataset='IAC', name=name, person=person, pixel_mm=pixel_mm, temp=tifffile.imread(IAC / person / f'{person}_Tmap_{time}.tiff').astype(float))


def cinvestav_capture(name):
    """One CINVESTAV capture by name, such as 'IR000062'."""
    return dict(dataset='CINVESTAV', name=name, person=name, pixel_mm=CINVESTAV_PIXEL_MM, temp=np.loadtxt(CINVESTAV / 'CSV' / f'{name}.csv', delimiter=','))


def standup_listing():
    """STANDUP's captures that are read, by name: file, risk and the printed range (t_min_c, t_max_c)."""
    return pd.read_csv(OUTLINES / 'standup_captures.csv', index_col='name')


def read_outlines(dataset, name):
    """{'image_left', 'image_right': the outline read of the foot on that side of a capture's image}."""
    return np.load(OUTLINES / f'read_{dataset}' / f'{name}.npz')


def on_sensor(image):
    rows, cols = image.shape
    return image.reshape(rows // STANDUP_ENLARGED, STANDUP_ENLARGED, cols // STANDUP_ENLARGED, STANDUP_ENLARGED).mean((1, 3))


def standup_capture(name):
    """One STANDUP capture by name; its outlines are stored on the sensor's pixels."""
    listed = standup_listing().loc[name]
    gray = np.asarray(Image.open(STANDUP / listed.file).convert('L'), dtype=float)
    length = np.mean([np.ptp(np.where(outline.any(1))[0]) + 1 for outline in read_outlines('STANDUP', name).values()])
    return dict(dataset='STANDUP', name=name, person=name, pixel_mm=10 * STANDUP_FOOT_CM / length,
                temp=on_sensor(listed.t_min_c + gray / 255 * (listed.t_max_c - listed.t_min_c)))


def outlined_feet(capture):
    """{foot: (its temperature image, its outline)} of a capture, both in left-foot geometry."""
    outlines = read_outlines(capture['dataset'], capture['name'])
    return dict(target=(capture['temp'], outlines['image_right']), other=(capture['temp'][:, ::-1], outlines['image_left'][:, ::-1]))


CAPTURES = dict(IAC=(iac_capture, lambda: [f'{person}_{time}' for person in iac_people() for time in IAC_TIMES]),
                CINVESTAV=(cinvestav_capture, lambda: sorted({path.stem for path in (CINVESTAV / 'CSV').glob('*.csv')} - ONE_FOOT)),
                STANDUP=(standup_capture, lambda: sorted(standup_listing().index)))


def captures(datasets):
    """Every capture of the datasets, each with its number within its dataset (foot) that a lesions build keys it by."""
    for dataset in datasets:
        capture, names = CAPTURES[dataset]
        for foot, name in enumerate(names()):
            yield capture(name) | dict(foot=foot)
