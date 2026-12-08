"""The sessions of CINVESTAV's captures. The set names no person, and consecutive captures repeat a foot: 103 captures hold 36
sessions. Two consecutive captures (by file name) belong to one session when the temperatures of either foot on the cells
correlate at SAME or more over the cells both captures cover. comparison/criteria.py reads one capture of each session and
resamples sessions as CINVESTAV's persons.
    uv run python -m comparison.generalization.sessions --tables <lesions build>     writes <lesions build>/cinvestav_sessions.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from lesions.planting.build import stored_cells, stored_reads

SAME = 0.87         # correlation of two captures' maps from which they are one session, in the gap between the pairs whose skin creases agree
                    # (0.89 and more) and those whose feet differ (0.84 and less)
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


def capture_maps(directory):
    """{capture: its feet's lesion-free temperatures on the cells} of CINVESTAV in a lesions build."""
    reads = stored_reads(directory).query("dataset == 'CINVESTAV' and read == 'free'")
    maps = {}
    for (name, foot), capture in reads.groupby(['name', 'foot']):
        cells = stored_cells(directory, foot, 'CINVESTAV')
        maps[name] = [np.where(cells['mask'][row], cells['temp'][row].astype(float), np.nan) for row in capture.cache_row]
    return maps


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tables', type=Path, required=True)
    tables = parser.parse_args().tables
    found = pd.Series(sessions(capture_maps(tables)), name='session').rename_axis('name')
    found.to_csv(tables / 'cinvestav_sessions.csv')
    print(len(found), 'captures in', found.nunique(), 'sessions; largest', found.value_counts().max())
