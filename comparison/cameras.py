"""How many lesion-free images a new camera needs before the detectors alarm at the alarm rate there. DETECTORS are set on
INAOE's lesion-free people (comparison.criteria.detector_thresholds) and read on the lesion-free captures of the other two
cameras, IAC-TecMed and CINVESTAV, on both outlines: first as they are (no_shift), then after FIRST_CAPTURES of the camera's
lesion-free captures shift each threshold (shifted_alarms). The share of such draws whose alarm rate lands within
RATE_BAND of ALARM_RATE is `within_band`. No lesion enters.

Which of the camera's people a set holds moves that share, so `within_band_leads` gives each reading of the model minus each
rule, with its 95 % percentile interval over RESAMPLES draws of the camera's people (CINVESTAV's sessions) with
replacement, INAOE's thresholds fixed.

Writes results/cameras.json:
    uv run python -m comparison.cameras
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from alarm.net import READINGS
from comparison import criteria as C
from data.inaoe import REPORTED

RESULTS = Path('results/cameras.json')
COMPARED_RULES = ['one_hottest', 'one_atlas', 'one_range', 'tolerant']
DETECTORS = [*READINGS, *COMPARED_RULES]
CAMERAS = ['IAC', 'CINVESTAV']
OUTLINES = ['consensus', 'given']
FIRST_CAPTURES, SHIFT_DRAWS = 5, 500
RATE_BAND = 0.10
RESAMPLES, RESAMPLE_SEED = 200, 20261202


def shifted_alarms(free, inaoe, thresholds):
    """{detector: the alarm rate of each of SHIFT_DRAWS draws} on one camera's lesion-free captures: a draw takes
    FIRST_CAPTURES of them as the camera's first images, shifts each output's INAOE threshold by the median of their readouts
    minus the median of INAOE's, and reads the alarm rate on the other captures."""
    rng = np.random.default_rng(C.SEED)
    first = np.stack([rng.choice(len(free), FIRST_CAPTURES, replace=False) for _ in range(SHIFT_DRAWS)])
    rest = np.ones((SHIFT_DRAWS, len(free)), bool)
    np.put_along_axis(rest, first, False, 1)
    realized = {}
    for detector, of_outputs in thresholds.items():
        readouts = {column: free[column].to_numpy() for column in of_outputs}
        shifted = {column: t + np.median(readouts[column][first], 1) - np.median(inaoe[column]) for column, t in of_outputs.items()}
        alarmed = np.logical_or.reduce([readouts[column] >= t[:, None] for column, t in shifted.items()])
        realized[detector] = (alarmed & rest).sum(1) / rest.sum(1)
    return realized


def camera_readouts(table):
    """{camera and outline: its lesion-free captures and persons, each detector's no_shift and within_band, and
    within_band_leads}."""
    inaoe = C.free_units(table, 'INAOE')
    thresholds = {detector: C.detector_thresholds(inaoe, detector) for detector in DETECTORS}
    within_band = lambda free: {d: np.mean(np.abs(rates - C.ALARM_RATE) <= RATE_BAND) for d, rates in shifted_alarms(free, inaoe, thresholds).items()}
    rng = np.random.default_rng(RESAMPLE_SEED)
    out = {}
    for camera in CAMERAS:
        units = {outline: C.free_units(table, camera, outline) for outline in OUTLINES}
        people = units[OUTLINES[0]].person.unique()
        draws = [rng.integers(0, len(people), len(people)) for _ in range(RESAMPLES)]     # the same people on both outlines
        for outline, free in units.items():
            captures = [np.flatnonzero(free.person == person) for person in people]
            share = within_band(free)
            drawn = pd.DataFrame([within_band(free.iloc[np.concatenate([captures[i] for i in draw])]) for draw in draws])
            leads = {reading: {rule: dict(lead=share[reading] - share[rule], low=np.percentile(drawn[reading] - drawn[rule], 2.5),
                                          high=np.percentile(drawn[reading] - drawn[rule], 97.5)) for rule in COMPARED_RULES} for reading in READINGS}
            detectors = {d: dict(no_shift=C.fires(free, t).mean(), within_band=share[d]) for d, t in thresholds.items()}
            out[f'{camera} {outline}'] = dict(captures=len(free), persons=len(people), detectors=detectors, within_band_leads=leads)
    return C.plain(out)


if __name__ == '__main__':
    RESULTS.write_text(json.dumps(camera_readouts(C.tables(REPORTED / 'lesions')), indent=1) + '\n')
    print('wrote', RESULTS)
