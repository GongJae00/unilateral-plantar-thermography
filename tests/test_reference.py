import numpy as np

from reference.holes import holes
from skimage.restoration import inpaint_biharmonic

from reference.nonlearned import biharmonic_at, nonlearned_at

SHAPE = (64, 32)
ROW_CM, COL_CM = 0.16, 0.18


def foot():
    rr, cc = np.indices(SHAPE)
    mask = ((rr - 32) / 30) ** 2 + ((cc - 16) / 14) ** 2 <= 1
    hole = holes(mask, [(30, 15)], 1.5, ROW_CM, COL_CM)[0]
    return rr, cc, mask, hole


def test_stacked_images_match_one_at_a_time():
    """The insertion harness solves every amplitude of a hotspot as channels of one system per hole.
    The biharmonic output is clipped to the known range, so it is not linear and must be solved this way."""
    rr, cc, mask, hole = foot()
    rng = np.random.default_rng(0)
    temp, ref = 30 + rng.normal(size=SHAPE), 30 + rng.normal(size=SHAPE)
    h = np.exp(-((rr - 30) ** 2 + (cc - 15) ** 2) / 20.0) * mask
    stack = np.stack([temp + a * h for a in [0.0, 0.5, 2.0, 4.0]])
    together = np.array(nonlearned_at(stack, mask, ref, mask, hole, (30, 15)))
    alone = np.array([nonlearned_at(x, mask, ref, mask, hole, (30, 15)) for x in stack]).T
    np.testing.assert_allclose(together, alone, atol=1e-10)


def test_offset_reference_is_exact_for_a_shifted_contralateral():
    rr, cc, mask, hole = foot()
    ref = 30 + 0.05 * rr + np.sin(cc / 3.0)
    a, _, b2 = nonlearned_at(ref + 0.8, mask, ref, mask, hole, (30, 15))
    np.testing.assert_allclose([a, b2], ref[30, 15] + 0.8, atol=1e-9)


def test_biharmonic_fills_a_linear_field_exactly():
    rr, cc, mask, hole = foot()
    field = 28 + 0.03 * rr - 0.02 * cc
    np.testing.assert_allclose(biharmonic_at(field, mask, hole, (30, 15)), field[30, 15], atol=1e-8)


def test_biharmonic_is_the_inpainting_of_the_whole_foot():
    """A smooth rise centred in the hole is extrapolated above the hole's own ring of context; only the range of the
    known values of the whole foot (here a warmer heel) may bound it."""
    rr, cc, mask, hole = foot()
    field = 30 + 2.0 * np.exp(-((rr - 30) ** 2 + (cc - 15) ** 2) / 120.0) + 4.0 * (rr > 55)
    known = mask & ~hole
    filled = np.where(known, field, field[known].mean())
    whole = inpaint_biharmonic(filled, ~known & mask)[30, 15]
    np.testing.assert_allclose(biharmonic_at(field, mask, hole, (30, 15)), whole, atol=1e-6)
