"""The two steps of data/sets/outlines.py that set a foot's outline by geometry: the visible image is laid where it belongs on the
thermal image, and an edge moves from the net's outline to the temperature edge beside it."""
import numpy as np
import pytest

from data.sets.outlines import foot_outlines, laid, registration

SHAPE = (240, 320)


def sole(row, col, half_length, half_width):
    rows, cols = np.indices(SHAPE)
    heel = ((rows - row) / half_length) ** 2 + ((cols - col) / half_width) ** 2 <= 1
    forefoot = ((rows - row + 0.6 * half_length) / (0.5 * half_length)) ** 2 + ((cols - col) / (1.2 * half_width)) ** 2 <= 1
    return heel | forefoot


def test_registration_recovers_a_similarity():
    visible, pose = (sole(120, 100, 80, 24), sole(124, 215, 80, 24)), np.array([6.3, -4.6, 0.02, 0.02])
    segmented = laid(visible[0], pose) | laid(visible[1], pose)
    found = registration(visible, segmented, shift_only=False)
    assert np.abs(found[:2] - pose[:2]).max() < 0.5 and np.abs(found[2:] - pose[2:]).max() < 0.005


def test_registration_by_shift_alone_keeps_scale_and_angle():
    visible, pose = (sole(120, 100, 80, 24), sole(124, 215, 80, 24)), np.array([-4.0, 3.0, 0.0, 0.0])
    segmented = laid(visible[0], pose) | laid(visible[1], pose)
    segmented[:60] = False                                  # the segmenter dropped the toes
    found = registration(visible, segmented, shift_only=True)
    assert np.abs(found[:2] - pose[:2]).max() < 0.5 and not found[2:].any()


@pytest.mark.parametrize('off', [-2, 0, 2])
def test_edge_moves_toward_the_temperature_edge(off):
    """Two warm soles on a cold background. The net's outline on the edge stays there, and one 2 pixels off it on either side
    moves more than halfway back, held from all of it by the cost of leaving the net."""
    feet = sole(120, 100, 80, 24), sole(124, 215, 80, 24)
    nets = sole(120, 100, 80 + off, 24 + off), sole(124, 215, 80 + off, 24 + off)
    temp = np.where(feet[0] | feet[1], 30.0, 24.0)
    prob = np.stack([~(nets[0] | nets[1]), *nets]).astype(float)
    for foot, net, read in zip(feet, nets, foot_outlines(temp, prob, pixel_mm=1.0)):
        assert (read ^ foot).sum() <= max(0.5 * (net ^ foot).sum(), 10)
