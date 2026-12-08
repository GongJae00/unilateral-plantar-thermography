"""The alarm rate every detector is held to: the share of INAOE's people with diabetes whom the 2.2 degC six-site rule alarms
on with their feet aligned pixel by pixel, the way the rule is read without an atlas. Each foot is cropped to its bounding
box and resampled to the grid, its temperature and its mask separately, the one divided by the other, so that the zero
background never enters an edge temperature. The mirrored other foot is warped onto it by TV-L1 optical flow between the
two blurred masks, which aligns their shape without using temperature. A site counts where it lies EROSION_PIXELS inside
both feet. A person alarms when either foot is 2.2 degC or more warmer than the other at any site.

comparison/criteria.py takes the rate to four digits. The same rule on the layer's reading region, without the pixel
alignment, alarms on fewer people (results/alarm.json, literal).

Writes results/alarm_rate.json:
    uv run python -m comparison.alarm_rate
"""
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from skimage.registration import optical_flow_tvl1
from skimage.transform import resize

from data.layer.atlas import GRID
from data.sets.inaoe import load_foot, subjects
from detectors.rules import RULE_DEGC, clinical_sites

RESULTS = Path('results/alarm_rate.json')
EROSION_PIXELS = 2


def resampled(values, weight):
    """values on the grid, weighted by the mask's share of each grid pixel, and the pixels at least half mask."""
    mask = weight > 0.5
    return np.where(mask, values / np.maximum(weight, 1e-6), 0.0), mask


def on_grid(temp):
    rows, cols = np.where(temp > 0)
    box = temp[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    return resampled(resize(box, GRID, order=1, anti_aliasing=False), resize((box > 0).astype(float), GRID, order=1, anti_aliasing=False))


def aligned(mask, other_temp, other_mask):
    """The other foot warped onto a foot's shape."""
    flow = optical_flow_tvl1(*(ndimage.gaussian_filter(m.astype(float), 2) for m in (mask, other_mask)))
    pixels = np.indices(GRID) + flow
    return resampled(ndimage.map_coordinates(other_temp * other_mask, pixels, order=1), ndimage.map_coordinates(other_mask.astype(float), pixels, order=1))


def largest_difference(temp, mask, other_temp, other_mask):
    """The largest temperature above the aligned other foot's at a clinical site, -inf without one."""
    other_temp, other_mask = aligned(mask, other_temp, other_mask)
    sites = clinical_sites(ndimage.binary_erosion(mask & other_mask, iterations=EROSION_PIXELS))
    return max((temp[site] - other_temp[site] for site in sites.values()), default=-np.inf)


def rule_alarm_rate():
    people = [subject for subject in subjects() if subject.startswith('DM')]
    feet = [[on_grid(load_foot(person, side)[0]) for side in 'LR'] for person in people]
    largest = np.array([max(largest_difference(*left, *right), largest_difference(*right, *left)) for left, right in feet])
    alarmed = int((largest >= RULE_DEGC).sum())
    return dict(people=len(people), alarmed=alarmed, alarm_rate=alarmed / len(people))


if __name__ == '__main__':
    RESULTS.write_text(json.dumps(rule_alarm_rate(), indent=1) + '\n')
    print('wrote', RESULTS)
