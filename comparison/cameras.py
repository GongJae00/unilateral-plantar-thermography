"""How many lesion-free images a new camera needs before the detectors alarm at the alarm rate there. The detectors of
the one-foot comparison and the two-foot model (DETECTORS) are set on INAOE's lesion-free subjects at the alarm rate
(comparison.criteria.detector_thresholds) and read on the lesion-free captures of the other two cameras, IAC-TecMed
and the CINVESTAV set, on both outlines: first as they are, then after K = 5, 10 and 20 of the camera's lesion-free
captures shift each threshold (comparison.criteria.transfer, protocol addendum 6, TRANSFER_DRAWS draws). For each
camera and outline the alarm rate without a shift, and with each K the mean realised alarm rate, its 5th and 95th
percentiles over the draws, and the share of draws that land within 0.10 of the alarm rate (`within_band`). No lesion
enters.

Which of the camera's people a set holds moves that share, so `within_band_leads` gives each reading of the model minus
each rule after the shift by LEAD_SIZE captures, with its 95 % percentile interval over RESAMPLES draws of the camera's
people (CINVESTAV's sessions) with replacement, INAOE's thresholds fixed.

Reads the tables comparison.criteria reads and writes results/cameras.json:
    uv run python -m comparison.cameras --tables <folder>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from comparison import criteria as C

RESULTS = Path('results/cameras.json')
DETECTORS = ['one_net', 'one_hottest', 'one_atlas', 'one_range', 'final', 'tolerant']
CAMERAS = {'IAC': 'IAC', 'malh12': 'cinvestav'}   # the tables' dataset column holds 'malh12' for the CINVESTAV set
SHARE_BAND = 0.10                  # a draw lands on target within this distance of the alarm rate
READINGS = ['final', 'one_net']    # the model with both feet and with one, against the other DETECTORS
LEAD_SIZE, RESAMPLES, RESAMPLE_SEED = 5, 200, 20261202


def inaoe_thresholds(inaoe):
    return {detector: C.detector_thresholds(inaoe, C.SHARE, detector) for detector in DETECTORS}


def within_band(realised):
    return np.mean(np.abs(realised - C.SHARE) <= SHARE_BAND)


def camera_alarms(table):
    """{camera outline: lesion-free captures, persons and each detector's alarm rate, plain and after the shift}."""
    inaoe = C.free_units(table, 'INAOE')
    thresholds = inaoe_thresholds(inaoe)
    result = {}
    for dataset, camera in CAMERAS.items():
        for outline in C.OUTLINES:
            free = C.free_units(table, dataset, outline)
            alarms = {detector: dict(no_shift=C.fires(free, threshold).mean()) for detector, threshold in thresholds.items()}
            for size in C.TRANSFER_SIZES:
                for detector, realised in C.transfer(free, inaoe, thresholds, size).items():
                    alarms[detector][str(size)] = dict(mean=realised.mean(), p5=np.percentile(realised, 5), p95=np.percentile(realised, 95),
                                                       within_band=within_band(realised))
            result[f'{camera} {outline}'] = dict(captures=len(free), persons=free.person.nunique(), detectors=alarms)
    return C.plain(result)


def within_band_leads(table):
    """{camera outline: {reading: {rule: the reading's within_band minus the rule's, with its interval over people}}}."""
    inaoe = C.free_units(table, 'INAOE')
    thresholds = inaoe_thresholds(inaoe)
    shares = lambda free: {d: within_band(realised) for d, realised in C.transfer(free, inaoe, thresholds, LEAD_SIZE).items()}
    rng = np.random.default_rng(RESAMPLE_SEED)
    result = {}
    for dataset, camera in CAMERAS.items():
        people = C.free_units(table, dataset, C.OUTLINES[0]).person.nunique()
        draws = [rng.integers(0, people, people) for _ in range(RESAMPLES)]     # the same people on both outlines
        for outline in C.OUTLINES:
            free = C.free_units(table, dataset, outline)
            captures = [np.flatnonzero(free.person == person) for person in free.person.unique()]
            sample = shares(free)
            drawn = pd.DataFrame([shares(free.iloc[np.concatenate([captures[i] for i in draw])]) for draw in draws])
            result[f'{camera} {outline}'] = {reading: {rule: dict(lead=sample[reading] - sample[rule], low=np.percentile(drawn[reading] - drawn[rule], 2.5),
                                                                  high=np.percentile(drawn[reading] - drawn[rule], 97.5))
                                                       for rule in DETECTORS if rule not in READINGS} for reading in READINGS}
    return C.plain(result)


def camera_readouts(table):
    leads = within_band_leads(table)
    return {camera: alarms | dict(within_band_leads=leads[camera]) for camera, alarms in camera_alarms(table).items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tables', type=Path, default=C.TABLES)
    args = parser.parse_args()
    RESULTS.write_text(json.dumps(camera_readouts(C.tables(args.tables)), indent=1) + '\n')
    print('wrote', RESULTS)
