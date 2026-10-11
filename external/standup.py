"""STANDUP feet on the INAOE common grid, each paired with its registered contralateral foot (records/standup_spec.json).

The 8-bit thermal image maps gray level g to t_min + g / 255 (t_max - t_min) with the range printed on it
(data/standup.py). Soles face the camera with toes up, so the foot on the image's left is the patient's right foot; it
is mirrored, so every foot has left-foot geometry as in INAOE. Each foot is put on the 128 x 48 grid and the
contralateral foot registered to it by outline exactly as for INAOE (data/inaoe.py). The physical scale is not
recorded: one isotropic pixel size per image makes the mean bounding-box length of its two feet 20.0 cm, the INAOE mean
foot length on the scale the models were trained on.

    python -m external.standup    # writes grid_pairs.npz and foot_scale.csv under datasets/standup/derived
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from data.inaoe import GRID, register, to_grid
from data.standup import REPO, STANDUP

MEAN_FOOT_LENGTH_CM = 20.0
MASKS = STANDUP / 'derived/reference_masks'


def thermal(path, t_min, t_max):
    gray = np.asarray(Image.open(path).convert('L'), dtype=float)
    return t_min + gray / 255 * (t_max - t_min)


def build(annotator):
    # Images before the cold stress (T0), as listed with their time point in the annotation records.
    listed = pd.concat([pd.read_csv(REPO / f'records/standup_{name}_set.csv') for name in ('reference', 'review')])
    scale = pd.read_csv(STANDUP / 'derived/standup_scale.csv')
    scale = scale[~scale.exclude & scale.file.isin(listed.file[listed.time == 'T0'])]
    records, sizes = [], []
    for row in scale.itertuples():
        stem = Path(row.file).stem
        group = row.file.split('/')[1]
        mask_file = MASKS / annotator / f'{stem}.npz'
        if not mask_file.exists():
            continue
        masks = np.load(mask_file)
        temp = thermal(STANDUP / 'extracted/STANDUP_Database' / row.file, row.t_min_c, row.t_max_c)
        # The image's left foot is the patient's right foot: mirror it to left-foot geometry.
        feet = {'R': (temp[:, ::-1], masks['image_left'].astype(bool)[:, ::-1]), 'L': (temp, masks['image_right'].astype(bool))}
        if any(m.sum() == 0 for _, m in feet.values()):
            continue
        lengths = [np.ptp(np.where(m)[0]) + 1 for _, m in feet.values()]
        pixel_cm = MEAN_FOOT_LENGTH_CM / np.mean(lengths)
        grid = {}
        for side, (t, m) in feet.items():
            grid[side] = to_grid(np.where(m, t, 0.0), np.zeros((1, *m.shape), bool))[:2]
            rows, cols = np.where(m)
            box_rows, box_cols = np.ptp(rows) + 1, np.ptp(cols) + 1
            sizes.append(dict(subject=stem, side=side, grid_row_cm=box_rows / GRID[0] * pixel_cm, grid_col_cm=box_cols / GRID[1] * pixel_cm))
        for target, reference in [('L', 'R'), ('R', 'L')]:
            ref_temp, ref_mask = register(grid[target][1], *grid[reference])
            records.append(dict(subject=stem, side=target, group=group, temp=grid[target][0], mask=grid[target][1],
                                ref_temp=ref_temp, ref_mask=ref_mask))
    pairs = dict(subject=np.array([r['subject'] for r in records]), side=np.array([r['side'] for r in records]),
                 group=np.array([r['group'] for r in records]),
                 temp=np.stack([r['temp'] for r in records]).astype(np.float32), mask=np.stack([r['mask'] for r in records]),
                 ref_temp=np.stack([r['ref_temp'] for r in records]).astype(np.float32), ref_mask=np.stack([r['ref_mask'] for r in records]))
    return pairs, pd.DataFrame(sizes)


def load(derived=STANDUP / 'derived'):
    """The STANDUP grid pairs and each foot's grid pixel size (row_cm, col_cm), aligned with the pairs."""
    pairs = dict(np.load(Path(derived) / 'grid_pairs.npz'))
    table = pd.read_csv(Path(derived) / 'foot_scale.csv').set_index(['subject', 'side'])
    scale = np.array([table.loc[(s, d), ['grid_row_cm', 'grid_col_cm']].to_numpy() for s, d in zip(pairs['subject'], pairs['side'])])
    return pairs, scale


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--annotator', default='YoungJae Cho')
    parser.add_argument('--out', default=STANDUP / 'derived')
    args = parser.parse_args()
    pairs, sizes = build(args.annotator)
    np.savez_compressed(Path(args.out) / 'grid_pairs.npz', **pairs)
    sizes.to_csv(Path(args.out) / 'foot_scale.csv', index=False)
    print(len(pairs['subject']), 'target feet;', dict(zip(*np.unique(pairs['group'], return_counts=True))))
