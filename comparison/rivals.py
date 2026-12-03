"""Each other detector against the reading of the model it shares the images with, on INAOE's planted lesions at RISE: the
model's located share (method), the detector's (best), their difference (gap) and its interval, and the model against
its best rule and, with both feet, against the six-site rule at 2.2 degC (literal) the same way.

A detector's per-read scores do not depend on the model it is compared with. Its module (detectors/angiosomes.py, filters.py,
lesion_free.py, ablations.py) writes them, and this one reads every score file of a folder. The same readout on the second
generator's lesions (lesions/second_generator.py) asks whether a lead holds on lesions the model was not trained to:
there only the closest detector learned from lesion-free feet alone, the denoising autoencoder, is scored.

Writes results/rivals.json:
    uv run python -m comparison.rivals [--workers 6]
"""
import argparse
import json
from functools import partial, reduce
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from comparison import criteria as C
from data.inaoe import REPORTED
from detectors.angiosomes import ANGIOSOME_DETECTORS

RESULTS = Path('results/rivals.json')
BEST_RULE = 'best rule'
COMPARED = dict(literal='two_foot') | ANGIOSOME_DETECTORS | C.OTHER_DETECTORS       # each with the model's reading it is compared with


def scored_reads(directory, scores_folder):
    """The reads of INAOE with the columns of every detector scored in `scores_folder`."""
    scores = [pd.read_csv(path) for path in sorted(scores_folder.glob('*_scores.csv'))]
    table = C.tables(directory)
    return reduce(lambda reads, scored: reads.merge(scored, on=C.KEY, how='left'), scores, table[table.dataset == 'INAOE'])


def against(free, lesions, task):
    reading, rival = task
    return C.lead(free, lesions, reading, C.RULES[reading] if rival == BEST_RULE else [rival])


def rivals(directory, scores_folder, names, workers):
    """{reading: {rival: the model against it}} for its best rule and the named detectors that share its images."""
    table = scored_reads(directory, scores_folder)
    tasks = [(reading, BEST_RULE) for reading in C.RULES] + [(COMPARED[name], name) for name in names]
    with Pool(workers) as pool:
        results = pool.map(partial(against, C.free_units(table, 'INAOE'), C.lesion_reads(table)), tasks, chunksize=1)
    out = {reading: {} for reading in C.RULES}
    for (reading, rival), result in zip(tasks, results):
        out[reading][rival] = result
    return out


def rival_readouts(directory, scores_folder, second_generator, workers=6):
    return C.plain(dict(lesions=rivals(directory, scores_folder, list(COMPARED), workers),
                        second_generator=rivals(second_generator, second_generator / 'scores', ['denoising_one_foot'], workers)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=6)
    readouts = rival_readouts(REPORTED / 'lesions', REPORTED / 'scores', REPORTED / 'second_generator', parser.parse_args().workers)
    RESULTS.write_text(json.dumps(readouts, indent=1) + '\n')
    print('wrote', RESULTS)
