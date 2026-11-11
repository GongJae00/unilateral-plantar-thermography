"""The sessions of malh12's captures. The set gives no subject, and consecutive captures repeat a foot: 82 captures
hold 31 sessions (N208). Two consecutive captures (by file name) belong to one session when the layer map of either
foot, as deviation from the foot's own mean over the cells both captures cover, correlates at SAME or more. The
comparison resamples sessions as malh12's persons (comparison/criteria.py).
    PYTHONPATH=. uv run python comparison/sessions.py --tables <lesion tables>     writes <tables>/malh12_sessions.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SAME = 0.9          # correlation of two captures' layer maps from which they are one session
MIN_CELLS = 500     # cells both captures must cover for the correlation to be read


def likeness(a, b):
    """Largest correlation between two captures' maps of the same foot (lists of maps, NaN outside the foot)."""
    best = -1.0
    for x, y in zip(a, b):
        both = np.isfinite(x) & np.isfinite(y)
        if both.sum() > MIN_CELLS:
            best = max(best, np.corrcoef(x[both], y[both])[0, 1])
    return best


def sessions(maps):
    """{capture: session number} for captures in name order; a session ends where consecutive captures differ."""
    names = sorted(maps)
    breaks = [likeness(maps[a], maps[b]) < SAME for a, b in zip(names, names[1:])]
    return dict(zip(names, np.concatenate([[0], np.cumsum(breaks)])))


def capture_maps(tables):
    """{capture: its feet's lesion-free consensus-outline layer maps} of malh12 from the lesion tables' cache."""
    rows = pd.read_csv(tables / 'rows.csv', keep_default_na=False, low_memory=False)
    rows = rows[(rows.dataset == 'malh12') & (rows.read == 'free') & (rows.outline == 'consensus') & (rows.cache_row != '')]
    maps = {}
    for name, capture in rows.sort_values('cache_row').groupby('name'):
        cache = np.load(tables / 'cache' / f"malh12_{int(capture.foot.iloc[0]):03d}.npz")
        temp, mask = cache['temp'].astype(float), cache['mask'].astype(bool)
        assert len(capture) == 2, f'{name}: both feet are needed to compare captures foot by foot'
        maps[name] = [np.where(mask[k], temp[k] - temp[k][mask[k]].mean(), np.nan) for k in capture.cache_row.astype(int)]
    return maps


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tables', type=Path, required=True)
    a = parser.parse_args()
    found = pd.Series(sessions(capture_maps(a.tables)), name='session').rename_axis('name')
    found.to_csv(a.tables / 'malh12_sessions.csv')
    print(len(found), 'captures in', found.nunique(), 'sessions; largest', found.value_counts().max())
