"""Where the model alarms on the lesion-free feet of people with diabetes once an arterial territory of both feet has cooled, as it does
behind an obstructed artery. INAOE's masks give each foot the four territories of data.sets.inaoe.ANGIOSOMES: the medial and the lateral
plantar artery and the medial calcaneal, branches of the posterior tibial artery (PT), and the lateral calcaneal, of the
peroneal. Anatomy gives the whole plantar heel to both calcaneal arteries (Attinger et al. 2006), so a foot whose posterior
tibial artery is obstructed can keep its whole heel warm or, on INAOE's cut, its lateral half.

Some territories of both feet become COOLING_DEGC colder on average, with an edge that fades into the skin beside them: the PT's, which
leaves the lateral half of the heel warm, or the two plantar arteries' alone, which leaves the whole heel warm. Per reading and case, at
the model's thresholds for the alarm rate: the share of people it alarms on, the feet that alarm, those of them that did not alarm
uncooled (added), how many of those peak in each half of the heel, and the cells where the added and the other alarms peak, numbered
along the grid's rows.

Writes results/territories.json:
    OMP_NUM_THREADS=1 uv run python -m comparison.performance.territories
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import ndimage

from alarm.net import READINGS, alarm_map, foot_planes, scored_region
from alarm.score import WEIGHTS, fold_nets, whole_foot
from comparison import criteria as C
from data.layer.cells import inaoe_pairs, person_folds
from data.sets.inaoe import ANGIOSOMES, REPORTED
from lesions.planting.build import stored_cells, stored_reads

RESULTS = Path('results/territories.json')
COOLING_DEGC = 2.0          # the low end of how much colder an obstructed limb is than the other limb (Nam et al. 2024, Int Wound J 21:e14431)
COOLING_SIGMA_CM = 1.5      # the cooled part's edge
CASES = dict(uncooled=[], posterior_tibial=['MCA', 'MPA', 'LPA'], plantar=['MPA', 'LPA'])      # the territories cooled
HEEL = dict(lateral='LCA', medial='MCA')     # the halves of the heel on INAOE's cut


def lesion_free_feet(directory):
    """{foot: its lesion-free read and its other foot's on the same grid, with its territories, its person and the other foot's number}."""
    reads = stored_reads(directory)
    free, territories, feet = reads[(reads.dataset == 'INAOE') & (reads.read == 'free')], inaoe_pairs()[0]['angio'], {}
    partner = {foot: other for a, b in free.groupby('unit').foot.agg(list) for foot, other in ((a, b), (b, a))}
    for foot, row, person in zip(free.foot, free.cache_row, free.unit):
        cells = stored_cells(directory, foot, reads=row)
        feet[foot] = {name: cells[name] for name in ('temp', 'mask', 'cm')} | dict(
            ref_temp=cells['ref_temp'][0], ref_mask=cells['ref_mask'][0], territories=dict(zip(ANGIOSOMES, territories[foot])), person=person, other=partner[foot])
    return feet


def cooling(foot, names):
    """The temperature change of a foot whose named territories are colder by COOLING_DEGC on average: the territories smoothed by COOLING_SIGMA_CM and
    divided by the smoothed foot, so that it does not fade at the outline, zero off the foot."""
    cold, sigma = np.any([foot['territories'][name] for name in names], 0), COOLING_SIGMA_CM / foot['cm']
    inside, on_foot = (ndimage.gaussian_filter(cells.astype(float), sigma) for cells in (cold, foot['mask']))
    smooth = np.divide(inside, on_foot, out=np.zeros_like(inside), where=foot['mask'])
    return (-COOLING_DEGC * smooth / smooth[cold].mean()).astype(np.float32)


def largest_outputs(feet, changes, reading, model):
    """One row per foot, its temperatures and the other foot's changed: the person, how much warmer the foot is as a whole, the
    largest output over the reading region, and its cell."""
    (nets, populations), rows = model, []
    for number, foot in feet.items():
        fold = person_folds()[number]
        temp, other = foot['temp'] + foot['mask'] * changes[number], foot['ref_temp'] + foot['ref_mask'] * changes[foot['other']]
        planes = foot_planes(temp[None].astype(np.float32), foot['mask'][None], other.astype(np.float32), foot['ref_mask'], foot['cm'], populations[fold], READINGS[reading])
        output, region = alarm_map(nets[fold], planes)[0], scored_region(foot['mask'], foot['ref_mask'], READINGS[reading]['reads_other_foot'])
        values = np.where(region, output, -np.inf)
        changed = dict(temp=temp[None], mask=foot['mask'][None], ref_temp=other[None], ref_mask=foot['ref_mask'][None], ref=[0])
        warmth = {column: rise for column, (rise,) in whole_foot(changed, [fold]).items()}
        rows.append({'person': foot['person'], reading: values.max(), 'cell': values.argmax()} | warmth)
    return pd.DataFrame(rows)


def territory_readouts(directory):
    torch.set_num_threads(1)
    feet = lesion_free_feet(directory)
    heel = {half: np.stack([foot['territories'][name].ravel() for foot in feet.values()]) for half, name in HEEL.items()}
    cases = {case: {number: cooling(foot, names) if names else 0 for number, foot in feet.items()} for case, names in CASES.items()}
    out = {}
    for reading in READINGS:
        model = fold_nets(WEIGHTS / reading, 'cpu')
        outputs = {case: largest_outputs(feet, changes, reading, model) for case, changes in cases.items()}
        thresholds = C.detector_thresholds(outputs['uncooled'].groupby('person')[[reading, 'one_foot_whole_c', 'two_foot_whole_c']].max(), reading)
        before, out[reading] = C.fires(outputs['uncooled'], thresholds), {}
        for case, of_feet in outputs.items():
            peaks, alarmed = of_feet.cell.to_numpy(), C.fires(of_feet, thresholds)
            added = alarmed & ~before
            out[reading][case] = dict(people=pd.Series(alarmed).groupby(of_feet.person).any().mean(), feet=alarmed.sum(), added=added.sum(),
                                      added_in_heel={half: cells[added, peaks[added]].sum() for half, cells in heel.items()},
                                      added_peaks=list(peaks[added]), other_peaks=list(peaks[alarmed & ~added]))
    return C.plain(dict(feet=len(feet)) | out)


if __name__ == '__main__':
    RESULTS.write_text(json.dumps(territory_readouts(REPORTED / 'test'), indent=1) + '\n')
    print('wrote', RESULTS)
