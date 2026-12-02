"""How many lesion-free images a new camera needs before the detectors alarm at the alarm rate there. DETECTORS are set on
INAOE's lesion-free people at the alarm rate (comparison.criteria.detector_thresholds) and read on the lesion-free
captures of the other two cameras, IAC-TecMed and CINVESTAV, on both outlines: first as they are, then after K = 5, 10
and 20 of the camera's lesion-free captures shift each threshold (shifted_alarms). For each camera and outline it gives
the alarm rate without a shift, and with each K the mean realized alarm rate, its 5th and 95th percentiles over the
draws, and the share of draws that land within SHARE_BAND of the alarm rate (`within_band`). No lesion enters.

Which of the camera's people a set holds moves that share, so `within_band_leads` gives each reading of the model minus
each rule after the shift by LEAD_SIZE captures, with its 95 % percentile interval over RESAMPLES draws of the camera's
people (CINVESTAV's sessions) with replacement, INAOE's thresholds fixed.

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
SIZES, SHIFT_DRAWS = [5, 10, 20], 500
SHARE_BAND = 0.10                  # a draw lands on target within this distance of the alarm rate
LEAD_SIZE, RESAMPLES, RESAMPLE_SEED = 5, 200, 20261202


def inaoe_thresholds(inaoe):
    return {detector: C.detector_thresholds(inaoe, C.SHARE, detector) for detector in DETECTORS}


def shifted_alarms(free, inaoe, thresholds, size):
    """{detector: the alarm rate of each of SHIFT_DRAWS draws} on one camera's lesion-free captures: a draw takes `size` of
    them as the camera's first images, shifts each output's INAOE threshold by the median of their readouts minus the
    median of INAOE's, and reads the alarm rate on the other captures."""
    rng = np.random.default_rng(C.SEED)
    inaoe_median = {c: np.median(inaoe[c]) for of_outputs in thresholds.values() for c in of_outputs}
    readout = {c: free[c].to_numpy() for c in inaoe_median}
    realized = {d: [] for d in thresholds}
    for _ in range(SHIFT_DRAWS):
        first = rng.choice(len(free), size, replace=False)
        rest = np.setdiff1d(np.arange(len(free)), first)
        for d, of_outputs in thresholds.items():
            shifted = {c: t + np.median(readout[c][first]) - inaoe_median[c] for c, t in of_outputs.items()}
            realized[d].append(np.logical_or.reduce([readout[c][rest] >= t for c, t in shifted.items()]).mean())
    return {d: np.array(rates) for d, rates in realized.items()}


def within_band(realized):
    return np.mean(np.abs(realized - C.SHARE) <= SHARE_BAND)


def camera_alarms(table):
    """{camera outline: lesion-free captures, persons and each detector's alarm rate, plain and after the shift}."""
    inaoe = C.free_units(table, 'INAOE')
    thresholds = inaoe_thresholds(inaoe)
    result = {}
    for camera in CAMERAS:
        for outline in OUTLINES:
            free = C.free_units(table, camera, outline)
            alarms = {detector: dict(no_shift=C.fires(free, threshold).mean()) for detector, threshold in thresholds.items()}
            for size in SIZES:
                for detector, realized in shifted_alarms(free, inaoe, thresholds, size).items():
                    alarms[detector][str(size)] = dict(mean=realized.mean(), p5=np.percentile(realized, 5), p95=np.percentile(realized, 95),
                                                       within_band=within_band(realized))
            result[f'{camera} {outline}'] = dict(captures=len(free), persons=free.person.nunique(), detectors=alarms)
    return C.plain(result)


def within_band_leads(table):
    """{camera outline: {reading: {rule: the reading's within_band minus the rule's, with its interval over people}}}."""
    inaoe = C.free_units(table, 'INAOE')
    thresholds = inaoe_thresholds(inaoe)
    shares = lambda free: {d: within_band(realized) for d, realized in shifted_alarms(free, inaoe, thresholds, LEAD_SIZE).items()}
    rng = np.random.default_rng(RESAMPLE_SEED)
    result = {}
    for camera in CAMERAS:
        people = C.free_units(table, camera, OUTLINES[0]).person.nunique()
        draws = [rng.integers(0, people, people) for _ in range(RESAMPLES)]     # the same people on both outlines
        for outline in OUTLINES:
            free = C.free_units(table, camera, outline)
            captures = [np.flatnonzero(free.person == person) for person in free.person.unique()]
            sample = shares(free)
            drawn = pd.DataFrame([shares(free.iloc[np.concatenate([captures[i] for i in draw])]) for draw in draws])
            result[f'{camera} {outline}'] = {reading: {rule: dict(lead=sample[reading] - sample[rule], low=np.percentile(drawn[reading] - drawn[rule], 2.5),
                                                                  high=np.percentile(drawn[reading] - drawn[rule], 97.5))
                                                       for rule in COMPARED_RULES} for reading in READINGS}
    return C.plain(result)


def camera_readouts(table):
    leads = within_band_leads(table)
    return {camera: alarms | dict(within_band_leads=leads[camera]) for camera, alarms in camera_alarms(table).items()}


if __name__ == '__main__':
    RESULTS.write_text(json.dumps(camera_readouts(C.tables(REPORTED / 'lesions')), indent=1) + '\n')
    print('wrote', RESULTS)
