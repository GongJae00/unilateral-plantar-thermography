import numpy as np
import pandas as pd
from scipy import stats

from detection.alarms import (FREQ_BINS, conformal_threshold, matched_filter_maps, pixel_peaks, single_foot_statistics, site_spots, threshold,
                              tolerant_difference)
from detection.insert import site_rule
from detection import mda
from detection.mda import detection_curve, minimum_detectable_amplitude
from detection.zmap import with_radius_matched
from reference.holes import holes
from reference.unet import predictive_z

SHAPE = (64, 32)
ROW_CM, COL_CM = 0.16, 0.18


def foot():
    rr, cc = np.indices(SHAPE)
    mask = ((rr - 32) / 30) ** 2 + ((cc - 16) / 14) ** 2 <= 1
    hole = holes(mask, [(30, 15)], 1.5, ROW_CM, COL_CM)[0]
    return rr, cc, mask, hole


def test_pit_z_of_calibrated_student_t_mixture_is_standard_normal():
    rng = np.random.default_rng(0)
    n, seeds = 50000, 3
    loc = rng.normal(size=(n, 1)) + np.zeros((1, seeds))
    scale = np.exp(rng.normal(scale=0.3, size=(n, 1))) + np.zeros((1, seeds))
    df = np.full((n, seeds), 5.0)
    target = loc[:, 0] + scale[:, 0] * rng.standard_t(5.0, size=n)
    z = predictive_z(target, loc, scale ** 2, df)
    assert stats.kstest(z, 'norm').statistic < 0.01


def test_threshold_leaves_the_requested_false_peaks_per_foot():
    heights = np.arange(100.0)
    assert (heights >= threshold(heights, n_feet=40, level=0.5)).sum() == 20


def test_detection_curve_recovers_the_amplitude_at_target_sensitivity():
    rng = np.random.default_rng(2)
    amplitude = np.repeat([0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0], 400)
    guess, ceiling, a, b = 0.05, 0.97, -1.0, 2.5
    p = guess + (ceiling - guess) * stats.norm.cdf(a + b * np.log(amplitude))
    detected = rng.uniform(size=len(p)) < p
    expected = np.exp((stats.norm.ppf((0.9 - guess) / (ceiling - guess)) - a) / b)
    fitted = minimum_detectable_amplitude(amplitude, detected, guess)
    assert abs(fitted / expected - 1) < 0.1


def test_pixel_peaks_respect_the_suppression_radius():
    rr, cc, mask, _ = foot()
    image = np.exp(-((rr - 20) ** 2 + (cc - 16) ** 2) / 8.0) + 0.5 * np.exp(-((rr - 23) ** 2 + (cc - 16) ** 2) / 8.0) \
        + np.exp(-((rr - 50) ** 2 + (cc - 16) ** 2) / 8.0)
    peaks = pixel_peaks(image, mask, ROW_CM, COL_CM)
    assert len(peaks) == 2


def test_matched_filter_of_white_noise_has_unit_variance():
    rng = np.random.default_rng(3)
    flat = np.ones(len(FREQ_BINS) - 1)
    out = np.stack([matched_filter_maps(rng.normal(size=SHAPE), flat, ROW_CM, COL_CM) for _ in range(200)])
    centre = out[:, :, 20:44, 8:24]
    np.testing.assert_allclose(centre.std((0, 2, 3)), 1.0, rtol=0.1)


def test_radius_matched_reference_takes_d_at_the_small_hole_and_r_above():
    radius = np.array([1.5, 2.5, 3.5])
    pred = {f'{m}_{q}': np.full((3, 2), value) for m, value in [('d', 1.0), ('r', 2.0)] for q in ['mean', 'var', 'df']}
    matched = with_radius_matched(pred, radius)
    np.testing.assert_array_equal(matched['dr_mean'][:, 0], [1.0, 2.0, 2.0])


def test_conformal_threshold_is_the_finite_sample_quantile_of_subject_maxima():
    maxima = np.arange(1.0, 20.0)                       # 19 calibration subjects
    assert conformal_threshold(maxima, 0.1) == 18.0     # ceil(20 * 0.9) = 18th smallest
    assert conformal_threshold(maxima[:5], 0.1) == np.inf


def test_detection_curve_reaches_the_maximum_likelihood():
    # Weighted counts of two subject-bootstrap resamples (1 cm sources at 3 mm) on which a single simplex start stalled.
    amplitude = np.array([0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0])
    cases = [(0.013333333333333334, [6, 6, 6, 6, 8, 22, 79, 297, 447]),
             (0.035555555555555556, [25, 32, 68, 151, 289, 371, 419, 437, 444])]
    for guess, hits in cases:
        hits, trials = np.array(hits, float), np.full(9, 450.0)

        def nll(a, b, ceiling):
            prob = np.clip(guess + (ceiling - guess) * stats.norm.cdf(a + b * np.log(amplitude)), 1e-9, 1 - 1e-9)
            return -(hits * np.log(prob) + (trials - hits) * np.log(1 - prob)).sum(-1)

        a, b, ceiling = (g[..., None] for g in np.meshgrid(np.linspace(-12, 4, 161), np.exp(np.linspace(-1, 3, 81)),
                                                         np.linspace(0.9, 1.0, 101), indexing='ij'))
        best_on_grid = nll(a, b, ceiling).min()
        fitted = detection_curve(np.repeat(amplitude, 450), np.concatenate([np.r_[np.ones(int(h)), np.zeros(450 - int(h))] for h in hits]), guess)
        assert nll(*fitted) <= best_on_grid + 0.5


def test_six_site_rule_reads_only_sites_inside_the_hotspot_zone():
    """A hotspot centred on a clinical site raises that site's reading by its amplitude; one whose zone holds no site
    cannot be detected."""
    region = np.ones((128, 48), bool)
    spots = site_spots(region, 0.16, 0.18, 0.0)
    centre, _ = spots['heel']
    rr, cc = np.indices(region.shape)
    zone = np.hypot((rr - centre[0]) * 0.16, (cc - centre[1]) * 0.18) <= 0.8
    shifted = np.where(zone, 2.0, 0.0)
    assert site_rule(shifted, zone, spots) == 2.0
    elsewhere = np.roll(zone, -40, axis=0)
    assert not any(elsewhere[c] for c, _ in spots.values())
    assert site_rule(shifted, elsewhere, spots) == -np.inf


def test_tolerant_rule_ignores_a_contralateral_cleft_within_the_tolerance():
    # A cold, narrow cleft in the contralateral foot, misplaced by 0.32 cm, makes the plain difference exceed 2.2 degC
    # beside the cleft; a tolerance of 0.35 cm reads the warm skin next to the cleft instead.
    rr, cc, mask, _ = foot()
    temp = np.full(SHAPE, 30.0)
    ref = np.where(np.abs(cc - 18) <= 0, 27.0, 30.0)
    plain = tolerant_difference(temp, ref, mask, 0.0, ROW_CM, COL_CM)
    tolerant = tolerant_difference(temp, ref, mask, 0.35, ROW_CM, COL_CM)
    assert plain[mask].max() == 3.0 and tolerant[mask].max() == 0.0


def test_tolerant_rule_keeps_a_hotspot_wider_than_the_tolerance():
    rr, cc, mask, _ = foot()
    hotspot = 3.0 * np.exp(-0.5 * (((rr - 30) * ROW_CM) ** 2 + ((cc - 15) * COL_CM) ** 2) / 0.7 ** 2)
    tolerant = tolerant_difference(30.0 + hotspot, np.full(SHAPE, 30.0), mask, 0.55, ROW_CM, COL_CM)
    assert tolerant[30, 15] == hotspot[30, 15]


def test_six_site_range_falls_when_the_coldest_site_warms():
    # The single-foot range rule reads max minus min of the six sites: warming the coldest site lowers it.
    rr, cc, mask, _ = foot()
    coldest = next(iter(site_spots(mask, ROW_CM, COL_CM, 0.0).values()))[0]
    temp = np.full(SHAPE, 30.0)
    temp[coldest] = 26.0
    warmed = temp.copy()
    warmed[coldest] += 2.0
    assert single_foot_statistics(temp, mask, ROW_CM, COL_CM)['site_range'] == 4.0
    assert single_foot_statistics(warmed, mask, ROW_CM, COL_CM)['site_range'] == 2.0


def test_held_out_thresholds_come_only_from_the_other_half():
    # Feet 0-3 belong to subjects A and B, feet 4-7 to C and D; the second half's hotspot-free peaks are much higher.
    subject = {i: 'ABCD'[i // 2] for i in range(8)}
    heights = {'prewhitened': {i: np.array([1.0 + i / 10]) if i < 4 else np.array([10.0 + i / 10]) for i in range(8)}}
    amplitudes = [0.0, 0.25, 0.5, 1, 2, 4]
    insertions = pd.DataFrame([dict(foot=i, site='heel', size=1, depth=3, amplitude=a, prewhitened=1.0 + 3 * a)
                               for i in range(8) for a in amplitudes])
    mda.init_worker(heights, insertions, subject, subject, 0.5, (), dict(suffix='', site_weights=None, conformal=None))
    with np.errstate(divide='ignore'):   # the step-like synthetic detections give an infinite slope; only thresholds are checked
        rows = mda.one_split(({'A', 'B'}, {'C', 'D'}))
    first, second = [1.0, 1.1, 1.2, 1.3], [10.4, 10.5, 10.6, 10.7]
    assert rows[rows.thresholds == 'held_out'].threshold.unique() == threshold(np.array(second), 4, 0.5)
    assert rows[rows.thresholds == 'same_feet'].threshold.unique() == threshold(np.array(first), 4, 0.5)


def footprint_setup():
    from detection.insert import hotspot_profiles
    rr, cc, mask, _ = foot()
    region = mask & (((rr - 32) / 27) ** 2 + ((cc - 16) / 11) ** 2 <= 1)
    candidates = np.argwhere(region)[::37]
    return mask, region, candidates, hotspot_profiles([1.0, 3.0], [3.0])


def test_contrast_templates_read_no_offset_and_are_unit_norm():
    from detection.footprint import contrast_difference, contrast_templates
    mask, region, candidates, profiles = footprint_setup()
    bank = contrast_templates(candidates, region, mask, ROW_CM, COL_CM, profiles)
    temp = 30 + np.random.default_rng(0).normal(scale=0.3, size=mask.shape)
    shifted = contrast_difference(temp, temp - 1.7, mask, region, 0.15, ROW_CM, COL_CM)
    for t in bank:
        np.testing.assert_allclose(np.linalg.norm(t, axis=0), 1.0)
        np.testing.assert_allclose(t.sum(0), 0.0, atol=1e-10)
        np.testing.assert_allclose(t.T @ shifted, 0.0, atol=1e-10)


def test_contrast_evidence_of_an_inserted_hotspot_is_null_plus_amplitude_times_gain():
    from detection.footprint import contrast_difference, contrast_templates, unit_shape
    mask, region, candidates, profiles = footprint_setup()
    bank = contrast_templates(candidates, region, mask, ROW_CM, COL_CM, profiles)
    rng = np.random.default_rng(1)
    temp, ref = 30 + rng.normal(scale=0.3, size=mask.shape), 30 + rng.normal(scale=0.3, size=mask.shape)
    h = unit_shape((30, 15), 3.0, 3.0, 'forefoot', ROW_CM, COL_CM, mask, profiles)
    null = contrast_difference(temp, ref, mask, region, 0.35, ROW_CM, COL_CM)
    warmed = contrast_difference(temp + 2.0 * h, ref, mask, region, 0.35, ROW_CM, COL_CM)
    for t in bank:
        np.testing.assert_allclose(t.T @ warmed, t.T @ null + 2.0 * (t.T @ h[region]), atol=1e-9)


def test_forward_template_without_influence_is_the_direct_template():
    from detection.footprint import forward_templates
    mask, region, candidates, profiles = footprint_setup()
    centres = np.repeat(np.argwhere(region)[::11], 3, axis=0)
    sigma = np.random.default_rng(2).uniform(0.2, 0.5, len(centres))
    J = np.zeros((len(centres), mask.size))
    forward = forward_templates(candidates, centres, J, sigma, mask, ROW_CM, COL_CM, profiles)
    direct = forward_templates(candidates, centres, J, sigma, mask, ROW_CM, COL_CM, profiles, absorption=False)
    for f, d in zip(forward, direct):
        np.testing.assert_allclose(f, d)
