"""What a lesion stands out from, before any detector reads it. On INAOE's people with diabetes, the mean temperature of a lesion's
spot (where its warmth is at least half of its peak) is compared with a reference:

  foot's mean           the mean of the whole foot
  skin around           the skin AROUND_CM beyond the edge of the spot
  other foot            the same spot of the mirrored other foot, as the 2.2 degC rule compares it

A lesion of RISE changes that difference (change), and between the lesion-free feet of other people the same difference varies at the
same place (sd). The change over the SD is how far the lesion stands out at a place that is known, in SDs of lesion-free feet. Each is
the mean over a condition's lesions by their weights. Beside the conditions, sole_sd_c holds how much the temperature of a lesion-free sole
varies in every dataset: the SD over the reading region, the median over its feet.

Writes results/references.json:
    uv run python -m comparison.interpretability.references
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from comparison import criteria as C
from data.layer.cells import reading_region
from data.sets.inaoe import REPORTED
from lesions.planting.build import CONDITIONS, RISE, stored_cells, stored_reads

RESULTS = Path('results/references.json')
AROUND_CM = (1.0, 3.0)
REFERENCES = ["foot's mean", 'skin around', 'other foot']


def place_means(temperature, mask, places):
    """The mean over the cells of every place that a foot covers, feet x places; NaN where it covers none."""
    total, covered = np.where(mask, temperature, 0) @ places.T, mask @ places.T
    return np.divide(total, covered, where=covered > 0, out=np.full(covered.shape, np.nan))


def differences(feet, spots, around):
    """Each reference's difference at every spot of every foot, references x feet x spots. feet holds flat temp, mask, ref_temp and
    ref_mask, and spots and the skin around them are places x cells."""
    temp, mask, other, other_mask = feet
    both, whole = mask & other_mask, np.ones((1, temp.shape[1]))
    spot = place_means(temp, mask, spots)
    return np.stack([spot - place_means(temp, mask, whole), spot - place_means(temp, mask, around), place_means(temp, both, spots) - place_means(other, both, spots)])


def standing_out(directory):
    """One row per lesion of RISE: its condition and weight, and each reference's change and SD."""
    rows = stored_reads(directory)
    rows = rows[rows.dataset == 'INAOE']
    free, lesions = rows[rows.read == 'free'], rows[rows.rise_c == RISE].reset_index(drop=True)
    cells = {foot: stored_cells(directory, foot) for foot in free.foot}

    def flat(foot, read):
        of_foot = cells[foot]
        return [values.reshape(1, -1) for values in (of_foot['temp'][read], of_foot['mask'][read], of_foot['ref_temp'][0], of_foot['ref_mask'][0])]

    lesion_free = [np.concatenate(values) for values in zip(*(flat(foot, read) for foot, read in zip(free.foot, free.cache_row)))]

    change, sd = np.empty((2, len(lesions), len(REFERENCES)))
    for foot, of_foot in lesions.groupby('foot'):
        spots = cells[foot]['zone'][of_foot.cache_row]
        beyond = np.stack([ndimage.distance_transform_edt(~spot, sampling=cells[foot]['cm'][0]) for spot in spots])
        around = (beyond > AROUND_CM[0]) & (beyond <= AROUND_CM[1])
        spots, around = (places.reshape(len(places), -1).astype(float) for places in (spots, around))
        unchanged = differences(flat(foot, 0), spots, around)[:, 0]
        others = (free.unit != of_foot.unit.iloc[0]).to_numpy()
        sd[of_foot.index] = np.nanstd(differences([v[others] for v in lesion_free], spots, around), 1).T
        for k, (lesion, read) in enumerate(zip(of_foot.index, of_foot.cache_row)):
            change[lesion] = differences(flat(foot, read), spots[[k]], around[[k]])[:, 0, 0] - unchanged[:, k]
    return lesions[['condition', 'weight']], change, sd


def sole_sds(table):
    """{dataset: the median over its lesion-free feet of the SD over the reading region}."""
    out = {}
    for dataset, free in table[table.read == 'free'].groupby('dataset'):
        feet = [stored_cells(directory, foot, dataset, reads=[row]) for directory, foot, row in zip(free.directory, free.foot, free.cache_row)]
        out[dataset] = np.median([of['temp'][0][reading_region(of['mask'][0])].std() for of in feet])
    return out


def reference_readouts(directory, standup):
    lesions, change, sd = standing_out(directory)
    out = {}
    for condition in CONDITIONS:
        of_condition = (lesions.condition == condition).to_numpy() & np.isfinite(change / sd).all(1)
        mean = lambda values: dict(zip(REFERENCES, np.average(values[of_condition], axis=0, weights=lesions.weight[of_condition])))
        out[condition] = dict(lesions=of_condition.sum(), change_c=mean(change), sd_c=mean(sd), sds=mean(change / sd))
    return C.plain(out | dict(sole_sd_c=sole_sds(pd.concat([C.tables(build).assign(directory=build) for build in (directory, standup)]))))


if __name__ == '__main__':
    RESULTS.write_text(json.dumps(reference_readouts(REPORTED / 'test', REPORTED / 'standup'), indent=1) + '\n')
    print('wrote', RESULTS)
