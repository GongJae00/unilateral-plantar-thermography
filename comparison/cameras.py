"""How many lesion-free images a new camera needs before the detectors alarm at the alarm rate there. The detectors of
the one-foot comparison and the two-foot model (DETECTORS) are set on INAOE's lesion-free subjects at the alarm rate
(comparison.criteria.detector_thresholds) and read on the lesion-free captures of the other two cameras, IAC-TecMed
and the CINVESTAV set, on both outlines: first as they are, then after K = 5, 10 and 20 of the camera's lesion-free
captures shift each threshold (comparison.criteria.transfer, protocol addendum 6, TRANSFER_DRAWS draws). For each
camera and outline the alarm rate without a shift, and with each K the mean realised alarm rate, its 5th and 95th
percentiles over the draws, and the share of draws that land within 0.10 of the alarm rate (`within_band`). No lesion
enters.

Reads the tables comparison.criteria reads and writes results/cameras.json:
    uv run python -m comparison.cameras --tables <folder>
"""
import argparse
import json
from pathlib import Path

import numpy as np

from comparison import criteria as C

RESULTS = Path('results/cameras.json')
DETECTORS = ['one_net', 'one_hottest', 'one_atlas', 'one_range', 'final', 'tolerant']
CAMERAS = {'IAC': 'IAC', 'malh12': 'cinvestav'}   # the tables' dataset column holds 'malh12' for the CINVESTAV set
SHARE_BAND = 0.10                  # a draw lands on target within this distance of the alarm rate


def camera_alarms(table):
    """{camera outline: lesion-free captures, persons and each detector's alarm rate, plain and after the shift}."""
    inaoe = C.free_units(table, 'INAOE')
    thresholds = {detector: C.detector_thresholds(inaoe, C.SHARE, detector) for detector in DETECTORS}
    result = {}
    for dataset, camera in CAMERAS.items():
        for outline in C.OUTLINES:
            free = C.free_units(table, dataset, outline)
            alarms = {detector: dict(no_shift=C.fires(free, threshold).mean()) for detector, threshold in thresholds.items()}
            for size in C.TRANSFER_SIZES:
                for detector, realised in C.transfer(free, inaoe, thresholds, size).items():
                    alarms[detector][str(size)] = dict(mean=realised.mean(), p5=np.percentile(realised, 5), p95=np.percentile(realised, 95),
                                                       within_band=np.mean(np.abs(realised - C.SHARE) <= SHARE_BAND))
            result[f'{camera} {outline}'] = dict(captures=len(free), persons=free.person.nunique(), detectors=alarms)
    return C.plain(result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tables', type=Path, default=C.TABLES)
    args = parser.parse_args()
    RESULTS.write_text(json.dumps(camera_alarms(C.tables(args.tables)), indent=1) + '\n')
    print('wrote', RESULTS)
