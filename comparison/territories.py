"""The arterial territories of the sole (angiosomes) on the lesion-free feet of people with diabetes: how far their temperatures
differ between people, whether one thermogram shows that a territory has cooled, and where the model alarms on a foot of
which a part has cooled. INAOE's masks give each foot the four territories of data.inaoe.ANGIOSOMES: the medial and the lateral
plantar artery and the medial calcaneal, branches of the posterior tibial artery (PT), and the lateral calcaneal, of the
peroneal. Anatomy gives the whole plantar heel to both calcaneal arteries (Attinger et al. 2006), so a foot whose posterior
tibial artery is obstructed can keep its whole heel warm or, on INAOE's cut, its lateral half.

  spread       a territory's contrast is its median temperature minus the median of the rest of the reading region, medians
               so that a lesion hardly moves it: its SD over the feet (one_foot) and the SD of the left-right difference of
               the contrast (two_foot)
  contrast_change   how far a territory's contrast moves when it is 2 degC colder on average, the median over the feet. It is
               less than 2 degC, since the cooling fades into the skin beside the territory
  told_apart   the share of feet with one cooled territory whose coldest contrast passes the value that FALSE_CALLS of
               lesion-free people reach on either foot, by territory and by how far it cooled, 0 degC being the feet as they
               are. A contrast is read in the SDs of the other folds' feet, from their mean with one foot and from the other,
               uncooled foot's contrast with both
  alarms       the model at its thresholds for the alarm rate with one part of the sole 2 degC colder on average, on the right
               foot or on both: the share of people it alarms on, the feet that alarm, those of them that did not alarm
               uncooled (added), how many of those peak in each half of the heel, and the cells where the added and the other
               alarms peak, numbered along the grid's rows. The parts (cold_part) are the two plantar arteries' territories,
               which spare the whole heel, the PT's on INAOE's cut, which spare its lateral half, that half alone, the front of
               the foot and a fall toward the toes

Writes results/territories.json:
    OMP_NUM_THREADS=1 uv run python -m comparison.territories
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from alarm.net import READINGS, alarm_map, foot_planes, scored_region
from alarm.score import WEIGHTS, fold_nets
from alarm.thresholds import value_at_rank
from comparison import criteria as C
from data.inaoe import ANGIOSOMES, REPORTED
from layer.atlas import GRID
from layer.cells import TOE_ROWS, inaoe_pairs, person_folds, reading_region
from lesions.conditions import COOLING_DEGC, COOLINGS, POSTERIOR_TIBIAL, cooling_field
from lesions.build import stored_cells, stored_reads

RESULTS = Path('results/territories.json')
COOLED_BY = [0, 1, 2, 3]    # degC, on average over the territory
FALSE_CALLS = 0.10
FRONT = 0.4                 # the front of the foot, as a part of its length
PARTS = ['plantar arteries', 'PT', 'lateral heel', 'front', 'toward the toes']
HEEL = dict(lateral='LCA', medial='MCA')     # the halves of the heel on INAOE's cut


def lesion_free_feet(directory):
    """{foot: its lesion-free read and its other foot's on the same grid, with its territories, side and person}."""
    reads = stored_reads(directory)
    free, feet = reads[(reads.dataset == 'INAOE') & (reads.read == 'free')], {}
    pairs, _ = inaoe_pairs()
    partner = {foot: other for a, b in free.groupby('unit').foot.agg(list) for foot, other in ((a, b), (b, a))}
    for foot, row, side, person in zip(free.foot, free.cache_row, free.side, free.unit):
        cells = stored_cells(directory, foot)
        territories = dict(zip(ANGIOSOMES, pairs['angio'][foot] & pairs['mask'][foot]))
        territories['PT'] = np.any([territories[name] for name in POSTERIOR_TIBIAL], 0)
        feet[foot] = dict(temp=cells['temp'][row], mask=cells['mask'][row], cm=cells['cm'][row], ref_temp=cells['ref_temp'][cells['ref'][row]],
                          ref_mask=cells['ref_mask'][cells['ref'][row]], territories=territories, side=side, person=person, other=partner[foot])
    return feet


def contrast(temp, territory, region):
    return np.median(temp[territory & region]) - np.median(temp[region & ~territory])


def contrasts(foot, temp):
    """{reading: the contrast of each territory}, the foot's own or minus the other foot's on the cells both cover."""
    alone, both = reading_region(foot['mask']), reading_region(foot['mask'] & foot['ref_mask'])
    masks = foot['territories'].values()
    return dict(one_foot=np.array([contrast(temp, m, alone) for m in masks]),
                two_foot=np.array([contrast(temp, m, both) - contrast(foot['ref_temp'], m, both) for m in masks]))


def spread_and_cooling(feet):
    folds = person_folds()[list(feet)]
    lesion_free = [contrasts(foot, foot['temp']) for foot in feet.values()]
    people = np.array([foot['person'] for foot in feet.values()])
    spread, contrast_change, told_apart = {}, {}, {}
    for reading in READINGS:
        free = np.stack([c[reading] for c in lesion_free])
        spread[reading] = dict(zip([*ANGIOSOMES, 'PT'], free.std(0)))
        center = np.stack([free[folds != fold].mean(0) if reading == 'one_foot' else np.zeros(free.shape[1]) for fold in folds])
        scale = np.stack([free[folds != fold].std(0) for fold in folds])
        coldest = lambda values: ((center - values) / scale).max(1)
        of_people = np.array([coldest(free)[people == person].max() for person in np.unique(people)])
        called = value_at_rank(of_people, int(round(FALSE_CALLS * len(of_people))))
        contrast_change[reading], told_apart[reading] = {}, {}
        for k, name in enumerate([*ANGIOSOMES, 'PT']):
            fields = [cooling_field(foot['mask'], foot['territories'][name], foot['cm']) / COOLING_DEGC for foot in feet.values()]
            cooled = {by: np.stack([contrasts(foot, foot['temp'] + by * field)[reading] for foot, field in zip(feet.values(), fields)]) for by in COOLED_BY}
            contrast_change[reading][name] = np.median((cooled[COOLING_DEGC] - free)[:, k])
            told_apart[reading][name] = {by: (coldest(values) >= called).mean() for by, values in cooled.items()}
    return dict(spread=spread, contrast_change=contrast_change, told_apart=told_apart)


def cold_part(part, foot):
    """The temperature change of a foot of which a part is COOLING_DEGC colder on average."""
    along = np.indices(GRID)[0] / GRID[0]      # 0 at the toes, 1 at the heel
    if part == 'toward the toes':
        fall = np.where(foot['mask'], 1 - along, 0)
        return -COOLING_DEGC * fall / fall[foot['mask']].mean()
    territories = foot['territories']
    zone = {'plantar arteries': territories['MPA'] | territories['LPA'], 'PT': territories['PT'], 'lateral heel': territories[HEEL['lateral']],
            'front': foot['mask'] & (along < FRONT)}[part]
    return cooling_field(foot['mask'], zone, foot['cm'])


def largest_outputs(feet, changes, reading, model):
    """One row per foot, its temperatures and the other foot's changed: the person, the largest output over the toe rows and
    over the rest of the reading region, and their cells."""
    nets, populations = model
    toes, rows = np.indices(GRID)[0] < TOE_ROWS, []
    for number, foot in feet.items():
        fold = person_folds()[number]
        temp, other = foot['temp'] + foot['mask'] * changes[number], foot['ref_temp'] + foot['ref_mask'] * changes[foot['other']]
        planes = foot_planes(temp[None].astype(np.float32), foot['mask'][None], other.astype(np.float32), foot['ref_mask'], foot['cm'], populations[fold], READINGS[reading])
        output, region = alarm_map(nets[fold], planes)[0], scored_region(foot['mask'], foot['ref_mask'], READINGS[reading]['reads_other_foot'])
        row = dict(person=foot['person'])
        for part, cells in dict(toe=region & toes, body=region & ~toes).items():
            values = np.where(cells, output, -np.inf)
            row |= {f'{reading}_{part}': values.max(), f'{part}_cell': values.argmax()}
        rows.append(row)
    return pd.DataFrame(rows)


def alarms(feet):
    heel = {half: np.stack([foot['territories'][name].ravel() for foot in feet.values()]) for half, name in HEEL.items()}
    cold = {part: {number: cold_part(part, foot) for number, foot in feet.items()} for part in PARTS}
    cases = {f'{part}, {name}': {number: cold[part][number] if foot['side'] in sides else 0 for number, foot in feet.items()}
             for part in PARTS for name, sides in COOLINGS.items()}
    out = {}
    for reading in READINGS:
        model = fold_nets(WEIGHTS / reading, 'cpu')
        outputs = {case: largest_outputs(feet, changes, reading, model) for case, changes in (dict(uncooled=dict.fromkeys(feet, 0)) | cases).items()}
        thresholds = C.detector_thresholds(outputs['uncooled'].groupby('person')[[f'{reading}_toe', f'{reading}_body']].max(), reading)
        before, out[reading] = C.fires(outputs['uncooled'], thresholds), {}
        for case, of_feet in outputs.items():
            margins = np.stack([of_feet[column] - limit for column, limit in thresholds.items()], 1)
            peaks = np.where(margins.argmax(1) == 0, of_feet.toe_cell, of_feet.body_cell)
            alarmed = C.fires(of_feet, thresholds)
            added = alarmed & ~before
            out[reading][case] = dict(people=pd.Series(alarmed).groupby(of_feet.person).any().mean(), feet=alarmed.sum(), added=added.sum(),
                                      added_in_heel={half: cells[added, peaks[added]].sum() for half, cells in heel.items()},
                                      added_peaks=list(peaks[added]), other_peaks=list(peaks[alarmed & ~added]))
    return out


def territory_readouts(directory):
    torch.set_num_threads(1)
    feet = lesion_free_feet(directory)
    return C.plain(dict(feet=len(feet), **spread_and_cooling(feet), alarms=alarms(feet)))


if __name__ == '__main__':
    RESULTS.write_text(json.dumps(territory_readouts(REPORTED / 'lesions'), indent=1) + '\n')
    print('wrote', RESULTS)
