"""What each reference predicts of a lesion-free foot. On INAOE's lesion-free people with diabetes, a foot's deviation from
its own mean temperature on the layer's cells is predicted by the mirrored other foot's deviation, by the per-cell mean
deviation of the other people's feet (on the cells at least POPULATION_MIN_FEET of them cover), or by nothing. Per foot,
on the cells the foot, its other foot and the population cover, each leaves a residual, whose root mean square is given as
its median over the feet, in degC.

Writes results/references.json:
    uv run python -m comparison.references
"""
import json
from pathlib import Path

import numpy as np

from alarm.net import POPULATION_MIN_FEET
from data.inaoe import REPORTED
from lesions.build import stored_cells, stored_reads

RESULTS = Path('results/references.json')


def deviation(temperature, mask):
    """Temperature minus the mean over the foot's mask; NaN outside it."""
    return np.where(mask, temperature - temperature[mask].mean(), np.nan)


def residuals(directory):
    """{reference: the root mean square of its residual on each lesion-free foot}."""
    reads = stored_reads(directory)
    free = reads[(reads.dataset == 'INAOE') & (reads.read == 'free')]
    cells = [stored_cells(directory, foot) for foot in free.foot]
    own = np.stack([deviation(c['temp'][row], c['mask'][row]) for c, row in zip(cells, free.cache_row)])
    other = np.stack([deviation(c['ref_temp'][0], c['ref_mask'][0]) for c in cells])

    out = {'population': [], 'no reference': [], 'other foot': []}
    for foot, person in enumerate(free.unit):
        others = own[(free.unit != person).to_numpy()]
        covered = (~np.isnan(others)).sum(0) >= POPULATION_MIN_FEET
        population = np.nanmean(np.where(covered, others, np.nan), 0)
        compared = covered & ~np.isnan(own[foot]) & ~np.isnan(other[foot])
        for reference, residual in {'population': own[foot] - population, 'no reference': own[foot], 'other foot': own[foot] - other[foot]}.items():
            out[reference].append(np.sqrt(np.mean(residual[compared] ** 2)))
    return out


def reference_residuals(directory):
    residual = residuals(directory)
    return dict(feet=len(residual['population']), median_rms={reference: float(np.median(rms)) for reference, rms in residual.items()})


if __name__ == '__main__':
    RESULTS.write_text(json.dumps(reference_residuals(REPORTED / 'lesions'), indent=1) + '\n')
    print('wrote', RESULTS)
