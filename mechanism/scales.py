"""The left-right variance budget and the scale-sharing curve.

Scale sharing: each foot's temperature is split into difference-of-Gaussian bands with isotropic
widths in cm (per-foot, per-axis pixel size), using normalised convolution inside the alarm region.
For each band the Pearson correlation between the target foot and its registered contralateral is
averaged over feet. Two references bound it: a floor from non-mate pairs on the common grid (shared
population structure only) and a ceiling from the target against itself displaced by the
rigid shift of 0.1, 0.2 or 0.3 cm (identical feet, imperfect registration). Registration matches mask
outlines only, so the internal misregistration is not measured; the shifts bracket it.

Variance budget: the mean square of the raw left-right difference inside the alarm region is split
additively (Parseval) into the foot-mean offset, a plane (foot-scale gradient), and wavelength bands.
"""

import argparse

import numpy as np
import pandas as pd
from scipy import ndimage

from data.inaoe import load
from detection.alarms import EROSION_PX, PAD, alarm_region, radial_frequency
from reference.crossfit import EXPERIMENTS


SIGMAS_CM = [0.1, 0.2, 0.4, 0.8, 1.6, 3.2]
JITTER_CM = [0.1, 0.2, 0.3]
BUDGET_EDGES_CM = [np.inf, 10, 5, 2.5, 1.2, 0.6, 0]


def band_wavelength_cm(s1, s2):
    """Wavelength at which a difference of Gaussians with widths s1 < s2 passes the most power."""
    return 1 / np.sqrt(np.log(s2 ** 2 / s1 ** 2) / (2 * np.pi ** 2 * (s2 ** 2 - s1 ** 2)))


def smoothed(image, region, row_cm, col_cm):
    """Normalised-convolution Gaussian smoothings inside the region, one per width in SIGMAS_CM."""
    out = []
    for s in SIGMAS_CM:
        sigma = (s / row_cm, s / col_cm)
        out.append(ndimage.gaussian_filter(np.where(region, image, 0.0), sigma) / ndimage.gaussian_filter(region.astype(float), sigma))
    return np.stack(out)


def bands(image, region, row_cm, col_cm):
    """(band, H, W) difference-of-Gaussian bands."""
    smooth = smoothed(image, region, row_cm, col_cm)
    return smooth[:-1] - smooth[1:]


def correlation(x, y, region):
    xs, ys = x[:, region], y[:, region]
    xs = xs - xs.mean(1, keepdims=True)
    ys = ys - ys.mean(1, keepdims=True)
    return (xs * ys).sum(1) / np.sqrt((xs ** 2).sum(1) * (ys ** 2).sum(1))


def displaced(image, row_cm, col_cm, shift_cm, rng):
    """The image shifted rigidly by shift_cm in a random direction (bilinear)."""
    theta = rng.uniform(0, 2 * np.pi)
    return ndimage.shift(image, (shift_cm * np.cos(theta) / row_cm, shift_cm * np.sin(theta) / col_cm), order=1, mode='nearest')


def variance_budget(temp, ref_temp, region, row_cm, col_cm):
    """Mean square of the raw difference over the region (degC^2), split additively into the foot-mean
    offset, a plane (foot-scale gradient), and wavelength bands of the remainder. The bands integrate
    the zero-padded periodogram (Parseval), so offset + plane + bands = total up to rounding."""
    e = np.where(region, temp - ref_temp, 0.0)
    rows, cols = np.where(region)
    offset = e[region].mean()
    design = np.stack([np.ones(len(rows)), rows * row_cm, cols * col_cm], 1)
    coef = np.linalg.lstsq(design, e[region], rcond=None)[0]
    plane = np.zeros_like(e)
    plane[region] = design @ coef - offset
    rest = np.where(region, e - offset - plane, 0.0)
    power = np.abs(np.fft.fft2(rest, PAD)) ** 2 / np.prod(PAD) / region.sum()
    wavelength = 1 / np.maximum(radial_frequency(row_cm, col_cm), 1e-9)
    parts = dict(total=(e[region] ** 2).mean(), offset=offset ** 2, plane=(plane[region] ** 2).mean())
    for lo, hi in zip(BUDGET_EDGES_CM[1:], BUDGET_EDGES_CM[:-1]):
        parts[f'{lo}-{hi} cm'] = power[(wavelength > lo) & (wavelength <= hi)].sum()
    return parts


def main(out, seed):
    pairs, scale = load()
    rng = np.random.default_rng(seed)
    feet = np.arange(len(pairs['subject']))
    region = {i: alarm_region(pairs['mask'][i], pairs['ref_mask'][i], EROSION_PX) for i in feet}
    target = {i: bands(pairs['temp'][i], region[i], *scale[i]) for i in feet}
    rows = []
    for i in feet:
        reference = bands(pairs['ref_temp'][i], region[i], *scale[i])
        others = rng.choice(np.where(pairs['subject'] != pairs['subject'][i])[0], 5, replace=False)
        floor = np.mean([correlation(target[i], target[j], region[i] & region[j]) for j in others], 0)
        ceiling = {f'shift_{d}': correlation(target[i], bands(displaced(pairs['temp'][i], *scale[i], d, rng), region[i], *scale[i]), region[i])
                   for d in JITTER_CM}
        budget = variance_budget(pairs['temp'][i], pairs['ref_temp'][i], region[i], *scale[i])
        for k, (r, f) in enumerate(zip(correlation(target[i], reference, region[i]), floor)):
            rows.append(dict(foot=i, subject=pairs['subject'][i], group=pairs['group'][i], band=k,
                             wavelength_cm=band_wavelength_cm(SIGMAS_CM[k], SIGMAS_CM[k + 1]),
                             mate=r, non_mate=f, **{name: c[k] for name, c in ceiling.items()}))
        rows.append(dict(foot=i, subject=pairs['subject'][i], group=pairs['group'][i], band=-1, **budget))
    pd.DataFrame(rows).to_csv(out, index=False)
    print('saved', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default=EXPERIMENTS / 's4/scales.csv')
    parser.add_argument('--seed', type=int, default=20261004)
    args = parser.parse_args()
    main(args.out, args.seed)
