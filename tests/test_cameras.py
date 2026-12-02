import numpy as np
import pandas as pd

from alarm.thresholds import threshold
from comparison import cameras as K
from comparison import criteria as C


def test_shift_by_a_few_captures_restores_the_alarm_rate():
    """A camera that reads every foot 3 degC colder never alarms at the first camera's threshold; shifted by the median of
    five captures it alarms at about the rate on average over the draws."""
    rng = np.random.default_rng(0)
    inaoe, camera = pd.DataFrame(dict(one_hottest=rng.normal(34, 1, 2000))), pd.DataFrame(dict(one_hottest=rng.normal(31, 1, 400)))
    thresholds = {'one_hottest': {'one_hottest': threshold(inaoe.one_hottest.to_numpy(), C.ALARM_RATE)}}
    assert C.fires(camera, thresholds['one_hottest']).mean() < 0.01
    realized = K.shifted_alarms(camera, inaoe, thresholds)['one_hottest']
    assert len(realized) == K.SHIFT_DRAWS and abs(realized.mean() - C.ALARM_RATE) < 0.05
