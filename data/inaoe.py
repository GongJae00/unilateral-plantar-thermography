"""INAOE's plantar thermogram database (122 people with diabetes and 45 without): each foot as a temperature map cropped to
the foot, zero outside it, with its four angiosome masks. Right feet are mirrored, so that every foot has left-foot
geometry. INAOE was imaged from a tripod at 1 m; the FLIR E60's instantaneous field of view (1.36 mrad) makes one pixel
1.36 mm on the sole.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ANGIOSOMES = ['LCA', 'LPA', 'MCA', 'MPA']
MM_PER_CSV_PIXEL = 1.36
RUNS = Path(__file__).resolve().parents[1] / 'runs'
REPORTED = RUNS / 'reported'     # the run the paper reports: cells, outlines, lesion builds, scores and weights
INAOE = RUNS / 'datasets/inaoe'
INAOE_FEET = INAOE / 'extracted/ThermoDataBase'
WORKBOOK = INAOE_FEET / 'Plantar Thermogram Database.xlsx'
N_FOLDS = 5
FOLD_SEED = 20261003


def subjects():
    return sorted(folder.name for folder in INAOE_FEET.glob('*/*') if folder.is_dir())


def load_foot(subject, side):
    """(temperature, the angiosomes' masks in the order of ANGIOSOMES) of one foot."""
    folder = next(INAOE_FEET.glob(f'*/{subject}'))
    temp = np.loadtxt(folder / f'{subject}_{side}.csv', delimiter=',')
    angio = np.stack([np.loadtxt(folder / 'Angiosoms' / f'{subject}_{side}_{a}.csv', delimiter=',') > 0 for a in ANGIOSOMES])
    if side == 'R':
        temp, angio = temp[:, ::-1], angio[:, :, ::-1]
    return temp, angio


def demographics():
    sheets = pd.read_excel(WORKBOOK, sheet_name=None)
    frames = []
    for group, frame in sheets.items():
        frame = frame.iloc[1:, :5].dropna(subset=['Subject'])
        frame.columns = ['subject', 'sex', 'age', 'weight_kg', 'height_m']
        frame['group'] = 'DM' if group.startswith('DM') else 'CG'
        frames.append(frame)
    return pd.concat(frames).set_index('subject')


def angiosome_means():
    """Per person with diabetes and side ('R', 'L'), the mean temperature of the whole foot and of each angiosome, as the
    database's sheet gives them (degC)."""
    sheet = pd.read_excel(WORKBOOK, sheet_name='DM Group', header=None).iloc[2:].dropna(subset=[0]).set_index(0)
    columns = {'R': range(6, 11), 'L': range(12, 17)}     # General, LCA, LPA, MCA, MPA
    return pd.concat({side: sheet[list(c)].astype(float).set_axis(['foot', *ANGIOSOMES], axis=1) for side, c in columns.items()}, axis=1)


def subject_folds(subjects, groups):
    """Each pair's fold: the subjects of each group, in a seeded random order, dealt in turn to N_FOLDS folds, so that both
    feet of a subject share a fold and every fold holds each group in proportion."""
    rng = np.random.default_rng(FOLD_SEED)
    fold = {}
    for group in np.unique(groups):
        members = rng.permutation(np.unique(subjects[groups == group]))
        fold.update({subject: i % N_FOLDS for i, subject in enumerate(members)})
    return np.array([fold[subject] for subject in subjects])
