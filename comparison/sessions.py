"""The sessions of CINVESTAV's captures. The set names no person, and consecutive captures repeat a foot: 79 captures hold 29
sessions. Two consecutive captures (by file name) belong to one session when the layer map of either foot, as deviation from
the foot's own mean, correlates at SAME or more over the cells both captures cover. comparison/criteria.py reads one
capture of each session and resamples sessions as CINVESTAV's persons.
    uv run python -m comparison.sessions --tables <lesions build>     writes <lesions build>/cinvestav_sessions.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from comparison.references import deviation
from lesions.build import stored_cells, stored_reads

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


def capture_maps(directory):
    """{capture: its feet's lesion-free layer maps on the consensus outline} of CINVESTAV in a lesions build."""
    reads = stored_reads(directory).query("dataset == 'CINVESTAV' and read == 'free' and outline == 'consensus'")
    maps = {}
    for (name, foot), capture in reads.groupby(['name', 'foot']):
        cells = stored_cells(directory, foot, 'CINVESTAV')
        maps[name] = [deviation(cells['temp'][row].astype(float), cells['mask'][row]) for row in capture.cache_row]
    return maps


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tables', type=Path, required=True)
    tables = parser.parse_args().tables
    found = pd.Series(sessions(capture_maps(tables)), name='session').rename_axis('name')
    found.to_csv(tables / 'cinvestav_sessions.csv')
    print(len(found), 'captures in', found.nunique(), 'sessions; largest', found.value_counts().max())
