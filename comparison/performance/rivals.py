"""Each other detector against the reading of the model it shares the images with, on INAOE's pre-ulcerative lesions at RISE: the
model's located share (method), the detector's (best), their difference (gap) and its interval, and the model against
its best rule and, with both feet, against the six-site rule at 2.2 degC (literal) the same way. on_the_foot counts an alarm
anywhere on the lesion's foot, the model's and the detector's, and lesion_free_foot the alarms on the feet without a lesion.

A detector's per-read scores do not depend on the model it is compared with. Its module (detectors/images/angiosomes.py, filters.py,
lesion_free.py, ablations.py) writes them, and this one reads every score file of a folder. The same readout on the second
simulation's lesions (lesions/simulation/second_simulation.py) asks whether a lead holds on lesions that neither the model nor any detector
was trained or tuned on.

Writes results/rivals.json:
    uv run python -m comparison.performance.rivals [--workers 6]
"""
import argparse
import json
from functools import partial, reduce
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from comparison import criteria as C
from data.sets.inaoe import REPORTED
from detectors.images.angiosomes import ANGIOSOME_DETECTORS

RESULTS = Path('results/rivals.json')
BEST_RULE = 'best rule'
COMPARED = dict(literal='two_foot') | ANGIOSOME_DETECTORS | C.OTHER_DETECTORS       # each with the model's reading it is compared with


def scored_reads(directory, scores_folder):
    """The reads of INAOE with the columns of every detector scored in `scores_folder`."""
    scores = [pd.read_csv(path) for path in sorted(scores_folder.glob('*_scores.csv'))]
    table = C.tables(directory)
    return reduce(lambda reads, scored: reads.merge(scored, on=C.KEY, how='left'), scores, table[table.dataset == 'INAOE'])


def against(free, free_feet, lesions, task):
    reading, rival = task
    lead = C.lead(free, lesions, reading, C.RULES[reading] if rival == BEST_RULE else [rival])
    thresholds = dict(method=C.detector_thresholds(free, reading), best=C.detector_thresholds(free, lead['rule']))
    return lead | dict(on_the_foot={side: C.located_share(C.fires(lesions, of), lesions) for side, of in thresholds.items()},
                       lesion_free_foot={side: C.fires(free_feet, of).mean() for side, of in thresholds.items()})


def rivals(directory, workers):
    """{reading: {rival: the model against it}} for its best rule and the detectors that share its images, scored in
    <directory>/scores."""
    table = scored_reads(directory, directory / 'scores')
    tasks = [(reading, BEST_RULE) for reading in C.RULES] + [(reading, name) for name, reading in COMPARED.items()]
    with Pool(workers) as pool:
        results = pool.map(partial(against, C.free_units(table), table[table.read == 'free'], C.lesion_reads(table)), tasks, chunksize=1)
    out = {reading: {} for reading in C.RULES}
    for (reading, rival), result in zip(tasks, results):
        out[reading][rival] = result
    return out


def rival_readouts(directory, second_simulation, workers=6):
    return C.plain(dict(test=rivals(directory, workers), second_simulation=rivals(second_simulation, workers)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=6)
    readouts = rival_readouts(REPORTED / 'test', REPORTED / 'second_simulation', parser.parse_args().workers)
    RESULTS.write_text(json.dumps(readouts, indent=1) + '\n')
    print('wrote', RESULTS)
