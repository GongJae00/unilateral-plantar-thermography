"""The clinical rule and its stronger forms, read on the measurement layer's cells.
Every statistic takes one read: the target foot's cells (temp, mask), the other foot on the same cells (ref_temp, ref_mask),
the cell size (row_cm, col_cm), and the lesion's zone, the cells where its own warmth reaches half its cell peak. Every rule
is read over the layer's reading region (data.layer.cells.reading_region), the cells the model reads, and returns its largest value
there and, as <statistic>_cm, the distance from the cell or site of that value to the lesion (lesions.planting.placement.peak_distance).

  six_site    the clinical rule (Lavery 2019): the largest target-minus-other difference at the six clinical sites,
              fixed cells of the atlas (CLINICAL_SITES); alarms at 2.2 degC, or at a matched threshold;
              a site outside the foot's reading region is not read (the fifth metatarsal head's cell on 0.30 of
              INAOE's feet); read on every valid site the rule finds no more lesions
  six_offset  the same on the difference minus the pair's mean offset over the reading region
  tolerant    every cell's target temperature minus the other foot's maximum within TOLERANCE_CM, minus the pair's mean
              offset over the cells both feet cover, largest over the reading region: the clinical rule read everywhere,
              and tolerant of the misregistration measured on the feet of people without diabetes
  anatomic    six_site with the sites on the foot's own landmarks (lesions.planting.placement's frame), not fixed atlas cells:
              the lesions sit on the foot's landmarks, so without it the rule could lose from site misplacement alone
  one_range   one foot: the largest cell temperature above the foot's own median
  one_atlas   one foot: the largest z of (cell - foot median) against the lesion-free feet of INAOE's people with diabetes
              in the other folds (all folds for an external foot), on cells with at least ATLAS_MIN_FEET such feet
  one_hottest one foot: the maximum of its cells
  one_itr     one foot: Lavery 2019's ipsilateral temperature range, the warmest minus the coolest of anatomic's six sites
              inside the foot's own reading region, none with fewer than two, marked at the warmest; the paper gives no threshold
  one_level   one foot: the median of those sites, marked at the warmest, which Lavery 2019 reads against the room for a foot that is
              warm as a whole; INAOE's room is held at 20 degC and the rooms of the other captures are not all known, so it is
              read without it

Run as a stage, it reads every lesion-free and lesion read of a lesions build (lesions/planting/build.py: rows.csv and cache/)
and writes rules.csv beside them, the statistics keyed by dataset, foot and cache_row; rows.csv is left as built.
    OMP_NUM_THREADS=1 uv run python -m detectors.rules --tables <lesions build> [--workers 6]
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from data.layer.atlas import GRID, cell_points, cells_origin
from data.layer.cells import EXTERNAL_FIT_PIXEL_MM, INAOE_FIT_PIXEL_MM, inaoe_pairs, mean_offset, person_folds, reading_region, trimmed_outline
from data.sets.external import captures, outlined_feet
from data.sets.inaoe import MM_PER_CSV_PIXEL, load_foot
from lesions.planting.build import stored_cells, stored_reads
from lesions.planting.placement import LINE_ZONES, foot_frame, map_peak, peak_distance, zone_point

RULE_DEGC = 2.2
# Home monitoring compares six plantar sites with the same sites of the other foot (Lavery et al. 2019): hallux, first,
# third and fifth metatarsal heads, midfoot and heel, as (row fraction from the toe tip, column fraction from the
# medial edge) of the grid.
CLINICAL_SITES = {'hallux': (0.07, 0.25), 'MTH1': (0.27, 0.22), 'MTH3': (0.29, 0.62), 'MTH5': (0.33, 0.85),
                  'midfoot': (0.55, 0.72), 'heel': (0.88, 0.5)}
# The tolerant rule's tolerance: the misregistration of the other foot on INAOE's 90 control feet, the median length
# (0.542 cm) of the shift that best aligns a 0.6 cm patch of the two feet over the patches with temperature structure,
# rounded to 0.05 cm.
TOLERANCE_CM = 0.55
ATLAS_MIN_FEET = 10
STATISTICS = ['six_site', 'six_offset', 'tolerant', 'one_range', 'anatomic', 'one_atlas', 'one_hottest', 'one_itr', 'one_level']


def clinical_sites(region):
    """{site: its cell} of the clinical sites inside the region."""
    cells = {site: (round(row * region.shape[0]), round(col * region.shape[1])) for site, (row, col) in CLINICAL_SITES.items()}
    return {site: cell for site, cell in cells.items() if region[cell]}


def disc_footprint(radius_cm, row_cm, col_cm):
    hr, hc = int(radius_cm / row_cm), int(radius_cm / col_cm)
    rr, cc = np.ogrid[-hr:hr + 1, -hc:hc + 1]
    return np.hypot(rr * row_cm, cc * col_cm) <= radius_cm


def tolerant_map(temp, mask, ref_temp, ref_mask, cm):
    """Each cell's target temperature minus the other foot's maximum within TOLERANCE_CM, minus the pair's mean offset."""
    maximum = ndimage.maximum_filter(np.where(ref_mask, ref_temp, -np.inf), footprint=disc_footprint(TOLERANCE_CM, *cm),
                                     mode='constant', cval=-np.inf)
    return temp - maximum - mean_offset(temp, mask, ref_temp, ref_mask)


def offset_removed_difference(temp, ref_temp, region):
    e = temp - ref_temp
    return np.where(region, e - e[region].mean(), 0.0)


def at_sites(name, values, cells, zone, cm):
    """{name, name_cm} of a map read at site cells: the largest value and that site's distance to the lesion; -inf and NaN without a
    site."""
    if not cells:
        return {name: -np.inf, f'{name}_cm': np.nan}
    peak = max(cells, key=lambda cell: values[cell])
    return {name: values[peak], f'{name}_cm': peak_distance(peak, zone, cm)}


def on_map(name, values, zone, cm):
    """{name, name_cm} of a map that is -inf where it is not read."""
    largest, distance = map_peak(values, zone, cm)
    return {name: largest, f'{name}_cm': distance}


def two_foot(temp, mask, ref_temp, ref_mask, cm, zone, sites):
    """{six_site, six_offset, tolerant, anatomic} of one read; sites: the foot's anatomic site cells."""
    region, difference = reading_region(mask & ref_mask), temp - ref_temp
    clinical = list(clinical_sites(region).values())
    return (at_sites('six_site', difference, clinical, zone, cm)
            | at_sites('six_offset', offset_removed_difference(temp, ref_temp, region), clinical, zone, cm)
            | at_sites('anatomic', difference, [cell for cell in sites.values() if region[cell]], zone, cm)
            | on_map('tolerant', np.where(region, tolerant_map(temp, mask, ref_temp, ref_mask, cm), -np.inf), zone, cm))


def anatomic_sites(frame):
    """The six clinical sites on this foot's own landmarks, in placement's frame (u along the foot, v across): the hallux,
    the lateral midfoot and the heel at the middle of their lesion zones; the first, third and fifth metatarsal heads on
    the line between the forefoot's widest points, the first and fifth at the middle of their zones' spans across the
    foot and the third halfway."""
    middle = lambda low, high: (low + high) / 2
    on_line = lambda t: frame['medial'] + t * (frame['lateral'] - frame['medial'])
    return {'hallux': zone_point(frame, 'hallux', middle),
            'MTH1': on_line(middle(*LINE_ZONES['MTH1'][0])), 'MTH3': on_line(0.5), 'MTH5': on_line(middle(*LINE_ZONES['MTH5'][0])),
            'midfoot': zone_point(frame, 'midfoot_lateral', middle), 'heel': zone_point(frame, 'heel', middle)}


def anatomic_cells(frame, cells):
    """{site: (row, col)} of the read's cells that hold each anatomic site. Placement's frame and the cells are two
    fits of the same atlas, so a site goes through image coordinates; a site off the grid is left out."""
    out = {}
    for site, uv in anatomic_sites(frame).items():
        u, v = (frame['origin'] + uv @ frame['basis'] - cells_origin(cells)) @ np.linalg.inv(cells[1])
        cell = int(np.floor(u * GRID[0])), int(np.floor(v * GRID[1]))
        if 0 <= cell[0] < GRID[0] and 0 <= cell[1] < GRID[1]:
            out[site] = cell
    return out


def foot_sites(temp, mask, pixel_mm, fit_pixel_mm):
    """The anatomic site cells of one foot image read on its own trimmed outline's cells (the layer's fit pixel)."""
    return anatomic_cells(foot_frame(temp, mask, pixel_mm), cell_points(trimmed_outline(temp, mask, pixel_mm), fit_pixel_mm))


def deviation(temp, mask):
    """Each cell's temperature minus the foot's median over its own reading region; NaN outside it."""
    alone = reading_region(mask)
    return np.where(alone, temp - np.median(temp[alone]), np.nan)


def population_atlases(deviations, folds):
    """{fold: (mean, SD) per cell} over the lesion-free INAOE feet outside that fold, and 'all' over every foot (the
    reference of an external foot); the SD only where ATLAS_MIN_FEET feet have the cell. deviations: feet x cells."""
    atlases = {}
    for fold in [*np.unique(folds), 'all']:
        use = deviations if fold == 'all' else deviations[folds != fold]
        sd = np.where(np.isfinite(use).sum(0) >= ATLAS_MIN_FEET, np.nanstd(use, 0), np.nan)
        atlases[fold] = (np.nanmean(use, 0), sd)
    return atlases


def one_foot(temp, mask, cm, zone, sites, atlas):
    """{one_range, one_atlas, one_hottest, one_itr, one_level} of one read: the largest deviation from the foot's own median, as it is and
    as a z against the population atlas (mean, SD per cell), the foot's maximum, and the range and the median of its anatomic sites."""
    above, (mean, sd) = deviation(temp, mask), atlas
    z = (above - mean) / sd
    read = [cell for cell in sites.values() if np.isfinite(above[cell])]
    temps = [temp[cell] for cell in read]
    level = at_sites('one_level', temp, read, zone, cm) | (dict(one_level=np.median(temps)) if read else {})
    return (on_map('one_range', np.where(np.isnan(above), -np.inf, above), zone, cm) | on_map('one_atlas', np.where(np.isfinite(z), z, -np.inf), zone, cm)
            | on_map('one_hottest', np.where(np.isnan(above), -np.inf, temp), zone, cm)
            | at_sites('one_itr', temp - min(temps, default=np.nan), read if len(read) > 1 else [], zone, cm) | level)


def foot_statistics(directory, reads, sites, atlas):
    """Every statistic of the reads of one foot (rows of a lesions build); sites: {target: site cells}."""
    foot, dataset = reads.foot.iloc[0], reads.dataset.iloc[0]
    cells = stored_cells(directory, foot, dataset)
    out = []
    for row, target in zip(reads.cache_row, reads.target):
        temp, mask, zone, cm, ref = (cells[name][row] for name in ('temp', 'mask', 'zone', 'cm', 'ref'))
        out.append(dict(dataset=dataset, foot=foot, cache_row=row) | two_foot(temp, mask, cells['ref_temp'][ref], cells['ref_mask'][ref], cm, zone, sites[target])
                   | one_foot(temp, mask, cm, zone, sites[target], atlas))
    return pd.DataFrame(out)


def inaoe_statistics(directory, reads, atlas):
    """foot_statistics of an INAOE foot."""
    temp, _ = load_foot(reads['name'].iloc[0], reads.side.iloc[0])
    sites = dict(target=foot_sites(temp, temp > 0, MM_PER_CSV_PIXEL, INAOE_FIT_PIXEL_MM))
    return foot_statistics(directory, reads, sites, atlas)


def capture_statistics(directory, reads, atlas, capture):
    """foot_statistics of another camera's capture (data.sets.external.captures): each foot as the target."""
    sites = {foot: foot_sites(temp, outline, capture['pixel_mm'], EXTERNAL_FIT_PIXEL_MM) for foot, (temp, outline) in outlined_feet(capture).items()}
    return foot_statistics(directory, reads, sites, atlas)


def lesion_free_atlases():
    """The atlases of INAOE's lesion-free feet of people with diabetes as data/layer/cells.py stored them, so that a build that changes
    a foot, cut or cooled, is read against unchanged people. The model's population reference (alarm.net) comes from the
    same pairs but from every foot of the other folds, controls included, over the whole outline and centered on its
    mean rather than on the reading region's median."""
    pairs, _ = inaoe_pairs()
    feet = np.flatnonzero(pairs['group'] == 'DM')
    deviations = np.stack([deviation(pairs['temp'][foot], pairs['mask'][foot]) for foot in feet])
    return population_atlases(deviations, person_folds()[feet])


def table(directory, workers):
    """rules.csv of a lesions build: every read's statistics. INAOE feet are read against the atlas of the other folds'
    lesion-free feet, another camera's captures against all of them (lesion_free_atlases)."""
    reads = dict(list(stored_reads(directory).groupby(['dataset', 'foot'])))
    folds, atlases = person_folds(), lesion_free_atlases()
    with Pool(workers, maxtasksperchild=8) as pool:
        jobs = [pool.apply_async(inaoe_statistics, (directory, part, atlases[folds[foot]])) for (dataset, foot), part in reads.items() if dataset == 'INAOE']
        cameras = sorted({dataset for dataset, _ in reads} - {'INAOE'})
        jobs += [pool.apply_async(capture_statistics, (directory, reads[c['dataset'], c['foot']], atlases['all'], c)) for c in captures(cameras)]
        out = pd.concat([job.get() for job in jobs])
    return out.sort_values(['dataset', 'foot', 'cache_row'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tables', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    a = parser.parse_args()
    table(a.tables, a.workers).to_csv(a.tables / 'rules.csv', index=False)
    print('wrote', a.tables / 'rules.csv')
