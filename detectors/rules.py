"""The clinical rule and its stronger forms, read on the measurement layer's cells.
Every statistic takes one read: the target foot's cells (temp, mask), the other foot on the same
cells (ref_temp, ref_mask), the cell size (row_cm, col_cm), and for a lesion read the lesion's zone, the cells where its
warming reaches half its cell peak. Every rule is read over the layer's reading region (layer.cells.reading_region),
the cells the model reads. A lesion-free read's zone is every cell, so its statistic is over the whole
region; a lesion read's is inside its zone, so a rule is credited with a lesion only where the lesion is.

  six_site    the clinical rule (Lavery 2019): the largest target-minus-other difference at the six clinical sites,
              fixed cells of the atlas (CLINICAL_SITES); alarms at 2.2 degC, or at a matched threshold;
              a site outside the foot's reading region is not read (the fifth metatarsal head's cell on 0.30 of
              INAOE's feet); read on every valid site the rule finds no more lesions
  six_offset  the same on the difference minus the pair's mean offset over the reading region
  tolerant    every cell's target temperature minus the other foot's maximum within TOLERANCE_CM, minus the pair's mean
              offset over the cells both feet cover, largest over the reading region: the clinical rule read everywhere,
              and tolerant of the misregistration measured on the feet of people without diabetes
  anatomic    six_site with the sites on the foot's own landmarks (lesions.placement's frame), not fixed atlas cells:
              the lesions sit on the foot's landmarks, so without it the rule could lose from site misplacement alone
  one_range   one foot: the largest cell temperature above the foot's own median
  one_atlas   one foot: the largest z of (cell - foot median) against the lesion-free feet of INAOE's people with diabetes
              in the other folds (all folds for an external foot), on cells with at least ATLAS_MIN_FEET such feet
  one_hottest one foot: the maximum of its cells
  one_itr     one foot: Lavery 2019's ipsilateral temperature range, the warmest minus the coolest of anatomic's six sites
              inside the foot's own reading region, none with fewer than two; the paper gives no threshold
Every statistic is also read over the whole region (<statistic>_foot) with the distance in cm from the cell where that
reading peaks to the lesion's center, the centroid of its zone's cells (<statistic>_peak_cm): a site rule peaks at its
largest site, one_itr at its warmest site; one_itr counts at the lesion only when that site is in the zone or, with no
site in it, is the site nearest to it.

Run as a stage, it reads every lesion-free and lesion read of a lesions build (lesions/build.py: rows.csv and cache/)
and writes rules.csv beside them, the statistics keyed by dataset, foot and cache_row; rows.csv is left as built.
    OMP_NUM_THREADS=1 uv run python -m detectors.rules --tables <lesions build> [--workers 16]
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from data.external import captures
from data.inaoe import MM_PER_CSV_PIXEL, load_foot
from layer.atlas import GRID, cell_points, cells_origin
from layer.cells import EXTERNAL_FIT_PIXEL_MM, INAOE_FIT_PIXEL_MM, inaoe_pairs, person_folds, reading_region, trimmed_outline
from lesions.build import feet_with_diabetes, stored_cells, stored_reads
from lesions.placement import LINE_ZONES, foot_frame, map_peak, peak_distance, zone_point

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
STATISTICS = ['six_site', 'six_offset', 'tolerant', 'one_range', 'anatomic', 'one_atlas', 'one_hottest', 'one_itr']
FOOT_COLUMNS = [f'{statistic}{part}' for statistic in STATISTICS for part in ('_foot', '_peak_cm')]


def clinical_sites(region):
    """{site: its cell} of the clinical sites inside the region."""
    cells = {site: (round(row * region.shape[0]), round(col * region.shape[1])) for site, (row, col) in CLINICAL_SITES.items()}
    return {site: cell for site, cell in cells.items() if region[cell]}


def disc_footprint(radius_cm, row_cm, col_cm):
    hr, hc = int(radius_cm / row_cm), int(radius_cm / col_cm)
    rr, cc = np.ogrid[-hr:hr + 1, -hc:hc + 1]
    return np.hypot(rr * row_cm, cc * col_cm) <= radius_cm


def mean_offset(temp, mask, ref_temp, ref_mask):
    """How much warmer the target is than the other foot, on average over the cells both cover."""
    both = mask & ref_mask
    return temp[both].mean() - ref_temp[both].mean()


def tolerant_map(temp, mask, ref_temp, ref_mask, cm):
    """Each cell's target temperature minus the other foot's maximum within TOLERANCE_CM, minus the pair's mean offset."""
    maximum = ndimage.maximum_filter(np.where(ref_mask, ref_temp, -np.inf), footprint=disc_footprint(TOLERANCE_CM, *cm),
                                     mode='constant', cval=-np.inf)
    return temp - maximum - mean_offset(temp, mask, ref_temp, ref_mask)


def offset_removed_difference(temp, ref_temp, region):
    e = temp - ref_temp
    return np.where(region, e - e[region].mean(), 0.0)


def at_sites(name, values, cells, zone, cm):
    """{name, name_foot, name_peak_cm} of a map read at site cells: its largest value at the sites in the zone, its largest
    at any site, and that site's distance to the lesion's center; -inf and NaN without a site."""
    in_zone = max((values[cell] for cell in cells if zone[cell]), default=-np.inf)
    if not cells:
        return {name: in_zone, f'{name}_foot': -np.inf, f'{name}_peak_cm': np.nan}
    peak = max(cells, key=lambda cell: values[cell])
    return {name: in_zone, f'{name}_foot': values[peak], f'{name}_peak_cm': peak_distance(peak, zone, cm)}


def readouts(temp, mask, ref_temp, ref_mask, cm, zone):
    """{six_site, six_offset, tolerant} of one read, each also over the region with its peak (_foot, _peak_cm)."""
    region = reading_region(mask & ref_mask)
    sites = list(clinical_sites(region).values())
    tolerant = np.where(region, tolerant_map(temp, mask, ref_temp, ref_mask, cm), -np.inf)

    out = at_sites('six_site', temp - ref_temp, sites, zone, cm)
    out |= at_sites('six_offset', offset_removed_difference(temp, ref_temp, region), sites, zone, cm)
    out['tolerant'] = tolerant[zone].max(initial=-np.inf)
    out['tolerant_foot'], out['tolerant_peak_cm'] = map_peak(tolerant, zone, cm)
    return out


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


def anatomic(temp, mask, ref_temp, ref_mask, sites, zone, cm):
    """{anatomic, anatomic_foot, anatomic_peak_cm}: the six-site statistic at the foot's anatomic site cells inside the
    reading region, in the zone and over the region with its peak."""
    region = reading_region(mask & ref_mask)
    return at_sites('anatomic', temp - ref_temp, [cell for cell in sites.values() if region[cell]], zone, cm)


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


def one_foot(temp, mask, atlas, zone, cm):
    """{one_range, one_atlas, one_hottest}, each also over the foot with its peak: the largest deviation from the foot's
    own median, as it is and as a z against the population atlas (mean, SD per cell), and the foot's maximum."""
    above = deviation(temp, mask)
    mean, sd = atlas
    z = (above - mean) / sd
    maps = dict(one_range=np.where(np.isnan(above), -np.inf, above), one_atlas=np.where(np.isfinite(z), z, -np.inf),
                one_hottest=np.where(np.isnan(above), -np.inf, temp))
    out = {}
    for rule, values in maps.items():
        out[rule] = values[zone].max(initial=-np.inf)
        out[f'{rule}_foot'], out[f'{rule}_peak_cm'] = map_peak(values, zone, cm)
    return out


def site_range(temp, mask, sites, zone, cm):
    """{one_itr, one_itr_foot, one_itr_peak_cm} of one read: the range of the anatomic site cells inside the foot's own
    reading region, credited at the lesion when its warmest site is in the zone or, with no site in the zone, is the
    site nearest to it."""
    region = reading_region(mask)
    read = [cell for cell in sites.values() if region[cell]]
    if len(read) < 2:
        return dict(one_itr=-np.inf, one_itr_foot=-np.inf, one_itr_peak_cm=np.nan)
    temps = np.array([temp[cell] for cell in read], float)
    warmest = read[temps.argmax()]
    to_zone = ndimage.distance_transform_edt(~zone, sampling=cm)
    credited = [cell for cell in read if zone[cell]] or [min(read, key=lambda cell: to_zone[cell])]
    itr = temps.max() - temps.min()
    return dict(one_itr=itr if warmest in credited else -np.inf, one_itr_foot=itr, one_itr_peak_cm=peak_distance(warmest, zone, cm))


def foot_statistics(directory, reads, sites, atlas):
    """Every statistic of the reads of one foot (rows of a lesions build); sites: {(outline, target): site cells}."""
    foot, dataset = reads.foot.iloc[0], reads.dataset.iloc[0]
    cells = stored_cells(directory, foot, dataset)
    out = []
    for row, outline, target in zip(reads.cache_row, reads.outline, reads.target):
        temp, mask, zone, cm, ref = (cells[name][row] for name in ('temp', 'mask', 'zone', 'cm', 'ref'))
        ref_temp, ref_mask, at = cells['ref_temp'][ref], cells['ref_mask'][ref], sites[outline, target]
        out.append(dict(dataset=dataset, foot=foot, cache_row=row) | readouts(temp, mask, ref_temp, ref_mask, cm, zone)
                   | anatomic(temp, mask, ref_temp, ref_mask, at, zone, cm) | one_foot(temp, mask, atlas, zone, cm) | site_range(temp, mask, at, zone, cm))
    return pd.DataFrame(out)


def inaoe_statistics(directory, reads, atlas):
    """foot_statistics of an INAOE foot, read on its given outline as the target."""
    temp, _ = load_foot(reads['name'].iloc[0], reads.side.iloc[0])
    sites = {('given', 'target'): foot_sites(temp, temp > 0, MM_PER_CSV_PIXEL, INAOE_FIT_PIXEL_MM)}
    return foot_statistics(directory, reads, sites, atlas)


def capture_statistics(directory, reads, atlas, capture):
    """foot_statistics of another camera's capture (data.external.captures): each foot as the target, on each outline."""
    sites = {(outline, target): foot_sites(image, masks[target], capture['pixel_mm'], EXTERNAL_FIT_PIXEL_MM)
             for outline, masks in capture['outlines'].items() for target, image in capture['images'].items()}
    return foot_statistics(directory, reads, sites, atlas)


def lesion_free_atlases():
    """The atlases of INAOE's lesion-free feet of people with diabetes as layer/cells.py stored them, so that a build that changes
    a foot, cut or cooled, is read against unchanged people. The model's population reference (alarm.net) comes from the
    same pairs but from every foot of the other folds, controls included, over the whole outline and centered on its
    mean rather than on the reading region's median."""
    pairs, _ = inaoe_pairs()
    feet = feet_with_diabetes()
    deviations = np.stack([deviation(pairs['temp'][foot], pairs['mask'][foot]) for foot in feet])
    return population_atlases(deviations, person_folds()[feet])


def table(directory, workers):
    """rules.csv of a lesions build: every read's statistics. INAOE feet are read against the atlas of the other folds'
    lesion-free feet, another camera's captures against all of them (lesion_free_atlases)."""
    reads = dict(list(stored_reads(directory).groupby(['dataset', 'foot'])))
    folds, atlases = person_folds(), lesion_free_atlases()
    with Pool(workers, maxtasksperchild=8) as pool:
        jobs = [pool.apply_async(inaoe_statistics, (directory, part, atlases[folds[foot]])) for (dataset, foot), part in reads.items() if dataset == 'INAOE']
        if {dataset for dataset, _ in reads} != {'INAOE'}:
            jobs += [pool.apply_async(capture_statistics, (directory, reads[c['dataset'], c['foot']], atlases['all'], c)) for c in captures() if c['kept']]
        out = pd.concat([job.get() for job in jobs])
    return out[['dataset', 'foot', 'cache_row', *STATISTICS, *FOOT_COLUMNS]].sort_values(['dataset', 'foot', 'cache_row'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tables', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=16)
    a = parser.parse_args()
    table(a.tables, a.workers).to_csv(a.tables / 'rules.csv', index=False)
    print('wrote', a.tables / 'rules.csv')
