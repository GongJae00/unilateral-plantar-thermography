"""Alarms: peaks of a detector's statistic inside the alarm region, false-alarm thresholds on hotspot-free control
feet, the 2.2 degC rule on pixels, quadrants and the six clinical sites, and the prewhitened matched filter
(records/s5_spec.json). The six-site rule, the registration-tolerant rule (records/tolerant_rule_spec.json) and the
single-foot rules are comparators added after it.

A lattice point's statistic is its maximum z over radii; a peak is a point that is the largest within NMS_CM; only
points inside the alarm region (both feet's masks, eroded) can alarm. Alarms are one-sided (warm).
"""

import json

import numpy as np
from scipy import ndimage

from reference.holes import REPO

S5 = json.loads((REPO / 'records/s5_spec.json').read_text())
EROSION_PX = S5['erosion_grid_px']['primary']
NMS_CM = 1.5
RULE_DEGC = 2.2
# The registration-tolerant rule compares each pixel with the warmest contralateral pixel within a tolerance set by the
# misregistration of hotspot-free control feet (records/tolerant_rule_spec.json, detection.misregistration); the other
# tolerances are its secondary sweep.
TOLERANT = json.loads((REPO / 'records/tolerant_rule_spec.json').read_text())
TOLERANCE_CM = TOLERANT['tolerance_cm']
TOLERANCES_CM = [0.15, 0.35, 0.55, 0.75]


# Home monitoring compares six plantar sites with the same sites of the other foot (Lavery et al. 2019): hallux, first,
# third and fifth metatarsal heads, midfoot and heel, as (row fraction from the toe tip, column fraction from the
# medial edge). Hallux, MTH1, MTH5 and heel are the insertion sites of records/s5_spec.json; MTH3 lies between MTH2 and
# MTH5, and the midfoot on its lateral, weight-bearing band.
CLINICAL_SITES = {'hallux': (0.07, 0.25), 'MTH1': (0.27, 0.22), 'MTH3': (0.29, 0.62), 'MTH5': (0.33, 0.85),
                  'midfoot': (0.55, 0.72), 'heel': (0.88, 0.5)}
# The area a handheld infrared thermometer averages is not reported, so the site rule reads either the site pixel or
# the mean over a 1 cm disc.
SITE_SPOTS_CM = {'site_point': 0.0, 'site_spot': 1.0}


def alarm_region(mask, ref_mask, erosion_px):
    return ndimage.binary_erosion(mask & ref_mask, iterations=erosion_px)


def neighbours(row, col, row_cm, col_cm):
    """(n, n) pairs of lattice points (row, col) of one foot that lie within NMS_CM of each other."""
    dr = (row[:, None] - row[None, :]) * row_cm
    dc = (col[:, None] - col[None, :]) * col_cm
    return np.hypot(dr, dc) <= NMS_CM


def local_maxima(z, near):
    """Points whose statistic z is the largest among their neighbours."""
    return np.all((z[:, None] >= z[None, :]) | ~near, 1)


def lattice_peaks(row, col, z, row_cm, col_cm):
    """Heights of the peaks of one foot's scale-maximum statistic at lattice points (row, col)."""
    return z[local_maxima(z, neighbours(row, col, row_cm, col_cm))]


def pixel_peak_mask(image, region, row_cm, col_cm):
    """Pixels that are local maxima of a pixel map inside the alarm region, with the same NMS radius."""
    filled = np.where(region, image, -np.inf)
    top = ndimage.maximum_filter(filled, footprint=disc_footprint(NMS_CM, row_cm, col_cm), mode='constant', cval=-np.inf)
    return region & (filled == top)


def pixel_peaks(image, region, row_cm, col_cm):
    """Heights of the local maxima of a pixel map inside the alarm region, with the same NMS radius."""
    return image[pixel_peak_mask(image, region, row_cm, col_cm)]


def site_spots(region, row_cm, col_cm, spot_cm):
    """{site: (site pixel, measured pixels)} for the clinical sites inside the alarm region: the pixels within half the
    spot diameter of the site pixel, which is the only one for a point reading."""
    rr, cc = np.indices(region.shape)
    spots = {}
    for site, (row_frac, col_frac) in CLINICAL_SITES.items():
        centre = (round(row_frac * region.shape[0]), round(col_frac * region.shape[1]))
        if region[centre]:
            spots[site] = centre, region & (np.hypot((rr - centre[0]) * row_cm, (cc - centre[1]) * col_cm) <= spot_cm / 2)
    return spots


def disc_footprint(radius_cm, row_cm, col_cm):
    hr, hc = int(radius_cm / row_cm), int(radius_cm / col_cm)
    rr, cc = np.ogrid[-hr:hr + 1, -hc:hc + 1]
    return np.hypot(rr * row_cm, cc * col_cm) <= radius_cm


def tolerant_difference(temp, ref_temp, ref_mask, tolerance_cm, row_cm, col_cm):
    """Target temperature minus the warmest registered contralateral temperature within tolerance_cm of each pixel."""
    warmest = ndimage.maximum_filter(np.where(ref_mask, ref_temp, -np.inf), footprint=disc_footprint(tolerance_cm, row_cm, col_cm),
                                     mode='constant', cval=-np.inf)
    return temp - warmest


def single_foot_statistics(temp, region, row_cm, col_cm):
    """The clinical rules that need no contralateral foot, on one foot's temperature map: the range (largest minus smallest)
    of the six clinical site temperatures (Lavery et al. 2019, without its room-temperature term, which INAOE does not
    record), and the interpercentile range over the alarm region (the Podimetrics single-foot claim) between the 1st and
    99th percentiles and, as the patent's default, between the smallest and largest temperature."""
    site_temps = [temp[centre] for centre, _ in site_spots(region, row_cm, col_cm, 0.0).values()]
    inside = temp[region]
    return dict(site_range=max(site_temps) - min(site_temps), interpercentile_range=np.percentile(inside, 99) - np.percentile(inside, 1),
                full_range=inside.max() - inside.min())


def quadrants(region):
    """Four quadrants of the alarm region: forefoot/rearfoot by the middle row, medial/lateral by the middle column."""
    rows, cols = np.where(region)
    mid_r, mid_c = (rows.min() + rows.max()) / 2, (cols.min() + cols.max()) / 2
    rr, cc = np.indices(region.shape)
    return np.where(region, 2 * (rr >= mid_r) + (cc >= mid_c), -1)


def threshold(heights, n_feet, level):
    """The statistic value that leaves `level` false peaks per foot on average."""
    k = int(round(level * n_feet))
    return np.sort(heights)[::-1][k - 1]


def conformal_threshold(subject_maxima, alpha):
    """Split-conformal threshold for P(any false peak) <= alpha, subjects as the exchangeable unit: the
    ceil((n + 1)(1 - alpha))-th smallest of the calibration subjects' largest hotspot-free peaks (inf if n is too small)."""
    k = int(np.ceil((len(subject_maxima) + 1) * (1 - alpha)))
    return np.sort(subject_maxima)[k - 1] if k <= len(subject_maxima) else np.inf


# Prewhitened matched filter: the classical detector for a Gaussian blob in stationary Gaussian noise.
# The offset-removed left-right difference e is filtered by G_s / P, where P is the isotropic power
# spectrum of control differences (out-of-fold) and G_s the Fourier transform of a Gaussian of
# FWHM s; the output at each pixel is the generalised likelihood statistic for a blob there.
PREWHITEN_FWHM_CM = [1.5, 2.5, 3.5]
PAD = (256, 128)
FREQ_BINS = np.linspace(0, 3.2, 65)  # cycles per cm; the grid Nyquist is about 2.8-3.2


def offset_removed_difference(temp, ref_temp, region):
    e = temp - ref_temp
    return np.where(region, e - e[region].mean(), 0.0)


def radial_frequency(row_cm, col_cm):
    fr = np.fft.fftfreq(PAD[0], row_cm)
    fc = np.fft.fftfreq(PAD[1], col_cm)
    return np.hypot(fr[:, None], fc[None, :])


def radial_spectrum(e, region, row_cm, col_cm):
    """Periodogram of one zero-padded difference map, averaged in radial frequency bins (per unit foot area).
    Bins above the foot's own radial Nyquist limit are empty (nan); coarser feet reach fewer bins."""
    power = np.abs(np.fft.fft2(e, PAD)) ** 2 / region.sum()
    k = np.digitize(radial_frequency(row_cm, col_cm), FREQ_BINS) - 1
    with np.errstate(invalid='ignore'):   # empty bins are 0 / 0
        return np.bincount(k.ravel(), power.ravel(), len(FREQ_BINS))[:-1] / np.bincount(k.ravel(), minlength=len(FREQ_BINS))[:-1]


def matched_filter_maps(e, spectrum, row_cm, col_cm):
    """(scale, H, W) matched-filter outputs, each divided by its null SD under the spectrum."""
    f = radial_frequency(row_cm, col_cm)
    centres = (FREQ_BINS[:-1] + FREQ_BINS[1:]) / 2
    known = np.isfinite(spectrum)
    p = np.interp(f, centres[known], spectrum[known])
    spectrum_e = np.fft.fft2(e, PAD)
    out = []
    for fwhm in PREWHITEN_FWHM_CM:
        sigma = fwhm / 2.3548
        g = np.exp(-2 * np.pi ** 2 * sigma ** 2 * f ** 2)
        t = np.fft.ifft2(spectrum_e * g / p).real[:e.shape[0], :e.shape[1]]
        out.append(t / np.sqrt((g ** 2 / p).sum() / f.size))
    return np.stack(out)


def fit_prewhitened(pairs, scale, fold, points, erosion_px):
    """Out-of-fold control spectra and per-scale null SDs of the matched-filter maps at lattice points.
    `points` maps each foot to its (n, 2) lattice rows and columns. Returns ({fold: spectrum},
    {fold: per-scale SD}, {foot: (scale, n) hotspot-free maps at its points})."""
    feet = sorted(points)
    controls = [i for i in feet if pairs['group'][i] == 'CG']
    region = {i: alarm_region(pairs['mask'][i], pairs['ref_mask'][i], erosion_px) for i in feet}
    e = {i: offset_removed_difference(pairs['temp'][i], pairs['ref_temp'][i], region[i]) for i in feet}
    per_foot = {i: radial_spectrum(e[i], region[i], *scale[i]) for i in controls}
    spectra = {fo: np.nanmean([per_foot[i] for i in controls if fold[i] != fo], 0) for fo in np.unique(fold)}
    maps = {i: matched_filter_maps(e[i], spectra[fold[i]], *scale[i])[:, points[i][:, 0], points[i][:, 1]] for i in feet}
    sd = {fo: np.concatenate([maps[i] for i in controls if fold[i] != fo], 1).std(1) for fo in np.unique(fold)}
    return spectra, sd, maps
