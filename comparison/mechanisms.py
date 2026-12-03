"""The comparison on the lesions of lesions/mechanisms.py, per mechanism on INAOE, each mechanism's lesions weighted to its
sites. lesions/build.py plants as many lesions in every zone, and the law draws each one's mechanism, so without weights a
mechanism would lie evenly over the zones it can be in.
  located       both leads at RISE
  on_the_foot   both leads at WHOLE_FOOT_RISE when an alarm anywhere on the foot counts: infection, osteomyelitis and Charcot
                changes warm the whole foot, which the six-site rule compares with the other foot and the model does not see

Writes results/mechanisms.json:
    uv run python -m comparison.mechanisms
"""
import json
from pathlib import Path

import numpy as np

from comparison import criteria as C
from data.inaoe import REPORTED
from lesions.mechanisms import LAW, MECHANISMS

RESULTS = Path('results/mechanisms.json')
WHOLE_FOOT_RISE = 4.0       # degC; feet with osteomyelitis or Charcot changes were over 3 degC warmer as a whole (van Netten 2013)


def site_weights(lesions, mechanism):
    """A weight per lesion, zero for the other mechanisms, under which the mechanism's lesions lie in the zones in the shares of
    its law."""
    zones = lesions.zone.where(lesions.mechanism == mechanism)
    return (zones.map(LAW['mechanisms'][mechanism]['zones']) / zones.map(zones.value_counts())).fillna(0).to_numpy()


def mechanism_readouts(directory):
    table = C.tables(directory)
    free = C.free_units(table, 'INAOE')

    def leads(rise, **operating_point):
        lesions = C.lesion_reads(table, rise)
        return C.leads(free, lesions, {m: site_weights(lesions, m) for m in MECHANISMS}, **operating_point)

    return C.plain(dict(lesions=C.lesion_reads(table).mechanism.value_counts()[MECHANISMS].to_dict(), located=leads(C.RISE),
                        on_the_foot=leads(WHOLE_FOOT_RISE, radius_cm=np.inf)))


if __name__ == '__main__':
    RESULTS.write_text(json.dumps(mechanism_readouts(REPORTED / 'mechanisms'), indent=1) + '\n')
    print('wrote', RESULTS)
