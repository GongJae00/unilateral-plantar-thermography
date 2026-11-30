"""What each reference predicts of a lesion-free foot. On INAOE's lesion-free subjects with diabetes, a foot's
deviation from its own mean temperature on the layer's cells is predicted by the mirrored other foot's deviation (the
two-foot reference), by the per-cell mean deviation of the other subjects' feet (the one-foot reference, leave one
subject out, on the cells at least POPULATION_MIN_FEET other feet cover), or by nothing (a flat foot). Per foot, on the
cells the foot, its other foot and the population cover: the residual's root mean square and its largest warm residual,
overall and by band of rows (BANDS), the share of cells where the two feet's deviations differ by the literal rule's
2.2 degC (each foot centred on its own mean, so the whole-foot offset the literal rule also reads is removed), and the
median and quartiles of each across feet.

Reads the cells comparison.criteria's tables cache and writes results/references.json:
    uv run python -m comparison.references --tables <folder>
"""
import argparse
import json
from pathlib import Path

import numpy as np

from alarm.net import POPULATION_MIN_FEET
from comparison import criteria as C
from comparison.filters import load_cache
from comparison.rules import RULE_DEGC
from layer.cells import TOE_ROWS

RESULTS = Path('results/references.json')
BANDS = {band: slice(i * TOE_ROWS, (i + 1) * TOE_ROWS) for i, band in enumerate(['toes', 'forefoot', 'midfoot', 'heel'])}   # quarters of the 128 rows


def deviation(temperature, mask):
    """Temperature minus the mean over the foot's mask; NaN outside it."""
    return np.where(mask, temperature - temperature[mask].mean(), np.nan)


def lesion_free_deviations(table, directory):
    """Each INAOE lesion-free foot's deviation and its other foot's, with the cells both cover, and the foot's subject."""
    free = table[(table.dataset == 'INAOE') & (table.read == 'free')]
    feet = []
    for row in free.itertuples():
        cache = load_cache(int(row.foot), directory)
        mask, other = cache['mask'][row.cache_row], cache['ref'][row.cache_row]
        other_mask = cache['ref_mask'][other]
        feet.append(dict(person=row.person, own=deviation(cache['temp'][row.cache_row], mask),
                         other=deviation(cache['ref_temp'][other], other_mask), both=mask & other_mask))
    return feet


def residuals(feet):
    """One row per foot: the residual of each reference, and the cells the three can be compared on."""
    own = np.stack([foot['own'] for foot in feet])
    persons = np.array([foot['person'] for foot in feet])
    rows = []
    for foot in feet:
        rest = own[persons != foot['person']]
        covered = (~np.isnan(rest)).sum(0) >= POPULATION_MIN_FEET
        population = np.nanmean(np.where(covered, rest, np.nan), 0)
        cells = foot['both'] & covered
        row = dict(person=foot['person'])
        for reference, residual in {'no reference': foot['own'], 'other foot': foot['own'] - foot['other'],
                                    'population': foot['own'] - population}.items():
            row[f'{reference} rms'] = float(np.sqrt(np.mean(residual[cells] ** 2)))
            row[f'{reference} largest warm residual'] = float(residual[cells].max())
            for band, band_rows in BANDS.items():
                band_cells = np.zeros_like(cells)
                band_cells[band_rows] = cells[band_rows]
                row[f'{reference} rms {band}'] = float(np.sqrt(np.mean(residual[band_cells] ** 2))) if band_cells.any() else np.nan
        row[f'deviations differ from the other foot by {RULE_DEGC} degC, share of cells'] = float(np.mean(np.abs(foot['own'] - foot['other'])[cells] >= RULE_DEGC))
        rows.append(row)
    return rows


def reference_residuals(table, directory):
    rows = residuals(lesion_free_deviations(table, directory))
    summary = {}
    for key in rows[0]:
        if key != 'person':
            values = np.array([row[key] for row in rows])
            summary[key] = dict(median=float(np.nanmedian(values)), q1=float(np.nanpercentile(values, 25)), q3=float(np.nanpercentile(values, 75)))
    summary['feet where the other foot predicts better than the population'] = float(np.mean([row['other foot rms'] < row['population rms'] for row in rows]))
    summary['feet'] = len(rows)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tables', type=Path, default=C.TABLES)
    args = parser.parse_args()
    RESULTS.write_text(json.dumps(reference_residuals(C.tables(args.tables), args.tables), indent=1) + '\n')
    print('wrote', RESULTS)
