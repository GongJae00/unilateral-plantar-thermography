import numpy as np

from mechanism.kriging import population_mean


def test_population_mean_extends_to_pixels_no_training_foot_covers():
    # Two training feet cover columns 0-2; a held-out foot may reach column 3, where the template must continue the
    # nearest covered value rather than fall to zero (a zero would make that pixel's residual the full temperature).
    mask = np.zeros((2, 4, 4), bool)
    mask[:, :, :3] = True
    temp = np.where(mask, 30.0, 0.0) + np.arange(4)[None, None, :]
    pairs = dict(temp=temp, mask=mask, ref_temp=temp, ref_mask=mask)
    template = population_mean(pairs, np.arange(2))
    assert np.allclose(template[:, :3], 30.0 + np.arange(3)) and np.allclose(template[:, 3], 32.0)
