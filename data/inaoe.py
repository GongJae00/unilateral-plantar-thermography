"""INAOE feet on a common grid, each paired with its registered contralateral foot.

Every foot is cropped to its bounding box and resampled to GRID. Right feet are mirrored so that every foot has
left-foot geometry. Temperature and the foot mask are resampled separately and divided (normalized convolution), so
the zero background never leaks into edge temperatures. For each target foot the mirrored contralateral foot is
warped onto it by TV-L1 optical flow on the blurred foot masks, which aligns shape without using temperature.

A grid pixel spans box_rows / 128 CSV rows along the foot and box_cols / 48 CSV columns across it. INAOE was imaged
from a tripod at 1 m; the FLIR E60's instantaneous field of view (1.36 mrad) makes one CSV pixel 1.36 mm on the
sole, which sets each foot's physical pixel size per axis.

The temperature step of each file (the 10th percentile of the gaps between its distinct values) marks how it was
exported: 0.012-0.013 degC for subjects DM037-DM104 exactly, 0.005 degC or finer for every other file.

    python -m data.inaoe    # writes grid_pairs.npz and foot_scale.csv under runs/datasets/inaoe/derived
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.registration import optical_flow_tvl1
from skimage.transform import resize

GRID = (128, 48)
ANGIOSOMES = ['LCA', 'LPA', 'MCA', 'MPA']
MM_PER_CSV_PIXEL = 1.36
INAOE = Path(__file__).resolve().parents[1] / 'runs' / 'datasets/inaoe'
INAOE_FEET = INAOE / 'extracted/ThermoDataBase'
N_FOLDS = 5
FOLD_SEED = 20261003


def load_foot(subject_dir, subject, side):
    temp = np.loadtxt(subject_dir / f'{subject}_{side}.csv', delimiter=',')
    angio = np.stack([np.loadtxt(subject_dir / 'Angiosoms' / f'{subject}_{side}_{a}.csv', delimiter=',') > 0
                      for a in ANGIOSOMES])
    if side == 'R':
        temp, angio = temp[:, ::-1], angio[:, :, ::-1]
    return temp, angio


def to_grid(temp, angio):
    foot = temp > 0
    rows, cols = np.where(foot)
    box = np.s_[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    weighted = resize(temp[box] * foot[box], GRID, order=1, anti_aliasing=False)
    weight = resize(foot[box].astype(float), GRID, order=1, anti_aliasing=False)
    mask = weight > 0.5
    grid_temp = np.where(mask, weighted / np.maximum(weight, 1e-6), 0.0)
    grid_angio = np.stack([resize(a[box].astype(float), GRID, order=0, anti_aliasing=False) > 0.5 for a in angio]) & mask
    return grid_temp, mask, grid_angio


def temperature_step(temp):
    values = np.unique(temp[temp > 0])
    return float(np.percentile(np.diff(values), 10))


def grid_pixel_cm(temp):
    """Physical size (cm) of one grid pixel along and across the foot."""
    rows, cols = np.where(temp > 0)
    box_rows, box_cols = rows.max() - rows.min() + 1, cols.max() - cols.min() + 1
    return box_rows, box_cols, box_rows / GRID[0] * MM_PER_CSV_PIXEL / 10, box_cols / GRID[1] * MM_PER_CSV_PIXEL / 10


def register(target_mask, moving_temp, moving_mask):
    """Warp the moving foot onto the target foot's shape."""
    fixed = ndimage.gaussian_filter(target_mask.astype(float), 2)
    moving = ndimage.gaussian_filter(moving_mask.astype(float), 2)
    flow_rows, flow_cols = optical_flow_tvl1(fixed, moving)
    rr, cc = np.meshgrid(np.arange(GRID[0]), np.arange(GRID[1]), indexing='ij')
    coords = [rr + flow_rows, cc + flow_cols]
    weighted = ndimage.map_coordinates(moving_temp * moving_mask, coords, order=1)
    weight = ndimage.map_coordinates(moving_mask.astype(float), coords, order=1)
    mask = weight > 0.5
    return np.where(mask, weighted / np.maximum(weight, 1e-6), 0.0), mask


def demographics(xlsx):
    sheets = pd.read_excel(xlsx, sheet_name=None)
    frames = []
    for group, frame in sheets.items():
        frame = frame.iloc[1:, :5].dropna(subset=['Subject'])
        frame.columns = ['subject', 'sex', 'age', 'weight_kg', 'height_m']
        frame['group'] = 'DM' if group.startswith('DM') else 'CG'
        frames.append(frame)
    return pd.concat(frames).set_index('subject')


def angiosome_means(xlsx):
    """Per person with diabetes and side ('R', 'L'), the mean temperature of the whole foot and of each angiosome, as the
    database's sheet gives them (degC)."""
    sheet = pd.read_excel(xlsx, sheet_name='DM Group', header=None).iloc[2:].dropna(subset=[0]).set_index(0)
    columns = {'R': range(6, 11), 'L': range(12, 17)}     # General, LCA, LPA, MCA, MPA
    return pd.concat({side: sheet[list(c)].astype(float).set_axis(['foot', *ANGIOSOMES], axis=1) for side, c in columns.items()}, axis=1)


def build(root):
    root = Path(root)
    info = demographics(root / 'Plantar Thermogram Database.xlsx')
    records, scales = [], []
    for subject_dir in sorted(p for p in root.glob('*/*') if p.is_dir()):
        subject = subject_dir.name
        raw = {side: load_foot(subject_dir, subject, side) for side in 'LR'}
        feet = {side: to_grid(*raw[side]) for side in 'LR'}
        for side in 'LR':
            box_rows, box_cols, row_cm, col_cm = grid_pixel_cm(raw[side][0])
            scales.append(dict(subject=subject, side=side, box_rows=box_rows, box_cols=box_cols, grid_row_cm=row_cm, grid_col_cm=col_cm,
                               temperature_step_c=round(temperature_step(raw[side][0]), 4)))
        for target, reference in [('L', 'R'), ('R', 'L')]:
            temp, mask, angio = feet[target]
            ref_temp, ref_mask = register(mask, feet[reference][0], feet[reference][1])
            records.append(dict(subject=subject, side=target, temp=temp, mask=mask, angio=angio,
                                ref_temp=ref_temp, ref_mask=ref_mask))
    short_ids = {s: s.split('_')[0] for s in {r['subject'] for r in records}}
    pairs = dict(
        subject=np.array([r['subject'] for r in records]),
        side=np.array([r['side'] for r in records]),
        group=np.array([info.loc[short_ids[r['subject']], 'group'] for r in records]),
        age=np.array([info.loc[short_ids[r['subject']], 'age'] for r in records], dtype=float),
        temp=np.stack([r['temp'] for r in records]).astype(np.float32),
        mask=np.stack([r['mask'] for r in records]),
        angio=np.stack([r['angio'] for r in records]),
        ref_temp=np.stack([r['ref_temp'] for r in records]).astype(np.float32),
        ref_mask=np.stack([r['ref_mask'] for r in records]),
    )
    return pairs, pd.DataFrame(scales)


def load(derived=INAOE / 'derived'):
    """The grid pairs and each foot's grid pixel size (row_cm, col_cm), aligned with the pairs."""
    pairs = dict(np.load(Path(derived) / 'grid_pairs.npz'))
    table = pd.read_csv(Path(derived) / 'foot_scale.csv').set_index(['subject', 'side'])
    scale = np.array([table.loc[(s, d), ['grid_row_cm', 'grid_col_cm']].to_numpy() for s, d in zip(pairs['subject'], pairs['side'])])
    return pairs, scale


def subject_folds(subjects, groups):
    """Each pair's fold: the subjects of each group, in a seeded random order, dealt in turn to N_FOLDS folds, so that both
    feet of a subject share a fold and every fold holds each group in proportion."""
    rng = np.random.default_rng(FOLD_SEED)
    fold = {}
    for group in np.unique(groups):
        members = rng.permutation(np.unique(subjects[groups == group]))
        fold.update({subject: i % N_FOLDS for i, subject in enumerate(members)})
    return np.array([fold[subject] for subject in subjects])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default=INAOE_FEET)
    parser.add_argument('--out', default=INAOE / 'derived')
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pairs, scales = build(args.root)
    np.savez_compressed(out / 'grid_pairs.npz', **pairs)
    scales.to_csv(out / 'foot_scale.csv', index=False)
    print(len(pairs['subject']), 'target feet;', 'groups', dict(zip(*np.unique(pairs['group'], return_counts=True))))
