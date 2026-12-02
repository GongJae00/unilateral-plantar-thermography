"""The clinical rule and its stronger forms, read on the measurement layer's cells (protocol addendum 8).
Every statistic takes one read: the target foot's cells (temp, mask), the other foot on the same
cells (ref_temp, ref_mask), the cell size (row_cm, col_cm), and for a lesion read the lesion's zone, the cells where its
warming reaches half its cell peak. Every rule is read over the layer's reading region (layer.cells.reading_region),
the cells the learned alarm reads. A lesion-free read's zone is every cell, so its statistic is over the whole
region; a lesion read's is inside its zone, so a rule is credited with a lesion only where the lesion is.

  six_site    the clinical rule (Lavery 2019): the largest target-minus-other difference at the six clinical sites,
              fixed cells of the atlas (CLINICAL_SITES); alarms at 2.2 degC, or at a matched threshold;
              a site outside the foot's reading region is not read (the fifth metatarsal head's cell on 0.30 of
              INAOE's feet); read on every valid site the rule finds no more lesions
  six_offset  the same on the difference minus the pair's mean offset over the reading region
  tolerant    every cell's target temperature minus the warmest other-foot cell within TOLERANCE_CM, minus the
              pair's mean offset over both feet's overlap, largest over the reading region: the clinical rule read everywhere and tolerant of the
              misregistration measured on healthy feet
  smoothed    the offset-removed difference under a 1 cm FWHM Gaussian (normalised over the region), largest
  anatomic    six_site with the sites on the foot's own landmarks (lesions.placement's frame), not fixed atlas cells:
              the lesions sit on the foot's landmarks, so without it the rule could lose from site misplacement alone
  one_range   one foot: the largest cell temperature above the foot's own median
  one_atlas   one foot: the largest z of (cell - foot median) against INAOE's lesion-free diabetic feet of the other
              folds (all folds for an external foot), on cells with at least ATLAS_MIN_FEET such feet
  one_hottest one foot: the warmest cell
  one_itr     one foot: Lavery 2019's ipsilateral temperature range, the warmest minus the coolest of anatomic's six sites
              inside the foot's own reading region, none with fewer than two; the paper gives no threshold
Every statistic is also read over the whole region (<statistic>_foot) with the distance in cm from the cell where that
reading peaks to the lesion's centre, the centroid of its zone's cells (<statistic>_peak_cm): a site rule peaks at its
largest site, one_itr at its warmest site; one_itr counts at the lesion only when that site is in the zone or, with no
site in it, is the site nearest to it.

Run as a stage, it reads every lesion-free and lesion read of a lesions build (lesions/build.py: rows.csv and cache/)
and writes rules.csv beside them, the statistics keyed by dataset, foot and cache_row; rows.csv is left as built.
    OMP_NUM_THREADS=1 PYTHONPATH=. nice uv run python -m comparison.rules --tables <lesions build dir> [--workers 16]
"""
import argparse
from itertools import groupby
from multiprocessing import Pool
from operator import itemgetter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from data.external import captures
from data.inaoe import GRID, INAOE_FEET, MM_PER_CSV_PIXEL, load, load_foot
from layer.atlas import cell_points
from layer.cells import EXTERNAL_FIT_PIXEL_MM, FROZEN_V2, INAOE_FIT_PIXEL_MM, frozen_folds, reading_region, trimmed_outline
from lesions.placement import BALL_GAP_U, HEEL_ZONE, LINE_ZONES, MIDFOOT_ZONES, TOE_ZONES, foot_frame, peak_distance

RULE_DEGC = 2.2
# Home monitoring compares six plantar sites with the same sites of the other foot (Lavery et al. 2019): hallux, first,
# third and fifth metatarsal heads, midfoot and heel, as (row fraction from the toe tip, column fraction from the
# medial edge) of the grid.
CLINICAL_SITES = {'hallux': (0.07, 0.25), 'MTH1': (0.27, 0.22), 'MTH3': (0.29, 0.62), 'MTH5': (0.33, 0.85),
                  'midfoot': (0.55, 0.72), 'heel': (0.88, 0.5)}
# The tolerant rule's tolerance: the misregistration of the other foot on INAOE's 90 control feet, the median length
# (0.542 cm) of the shift that best aligns a 0.6 cm patch of the two feet over the patches with temperature structure,
# rounded to 0.05 cm; fixed on 2026-10-08 before any detection result with it (records/tolerant_rule_spec.json; the
# measurement's code is in the repository history at commit 796607c, detection/misregistration.py).
TOLERANCE_CM = 0.55
SMOOTH_FWHM_CM = 1.0
ATLAS_MIN_FEET = 10
STATISTICS = ['six_site', 'six_offset', 'tolerant', 'smoothed', 'one_range', 'anatomic', 'one_atlas', 'one_hottest', 'one_itr']
FOOT_COLUMNS = [f'{statistic}{part}' for statistic in STATISTICS for part in ('_foot', '_peak_cm')]


def site_spots(region, row_cm, col_cm, spot_cm):
    """{site: (site cell, measured cells)} for the clinical sites inside the region: the cells within half the spot
    diameter of the site cell, which is the only one for a point reading."""
    rr, cc = np.indices(region.shape)
    spots = {}
    for site, (row_frac, col_frac) in CLINICAL_SITES.items():
        centre = (round(row_frac * region.shape[0]), round(col_frac * region.shape[1]))
        if region[centre]:
            spots[site] = centre, region & (np.hypot((rr - centre[0]) * row_cm, (cc - centre[1]) * col_cm) <= spot_cm / 2)
    return spots


def site_rule(difference, zone, spots):
    """The six-site rule's statistic for one lesion: the largest spot mean of the difference over the clinical sites
    inside the lesion's zone; a lesion with no site in its zone cannot be detected."""
    return max((difference[spot].mean() for centre, spot in spots.values() if zone[centre]), default=-np.inf)


def disc_footprint(radius_cm, row_cm, col_cm):
    hr, hc = int(radius_cm / row_cm), int(radius_cm / col_cm)
    rr, cc = np.ogrid[-hr:hr + 1, -hc:hc + 1]
    return np.hypot(rr * row_cm, cc * col_cm) <= radius_cm


def tolerant_difference(temp, ref_temp, ref_mask, tolerance_cm, row_cm, col_cm):
    """Target temperature minus the warmest other-foot temperature within tolerance_cm of each cell."""
    warmest = ndimage.maximum_filter(np.where(ref_mask, ref_temp, -np.inf), footprint=disc_footprint(tolerance_cm, row_cm, col_cm),
                                     mode='constant', cval=-np.inf)
    return temp - warmest


def offset_removed_difference(temp, ref_temp, region):
    e = temp - ref_temp
    return np.where(region, e - e[region].mean(), 0.0)


def map_peak(values, zone, cm):
    """(largest value of a statistic map, distance from its cell to the lesion's centre); NaN distance without a finite value."""
    peak = np.unravel_index(values.argmax(), values.shape)
    return values[peak], peak_distance(peak, zone, cm) if np.isfinite(values[peak]) else np.nan


def site_peak(readings, zone, cm):
    """(largest of {site cell: reading}, distance from that site to the lesion's centre); -inf and NaN without a site."""
    if not readings:
        return -np.inf, np.nan
    cell = max(readings, key=readings.get)
    return readings[cell], peak_distance(cell, zone, cm)


def readouts(temp, mask, ref_temp, ref_mask, cm, zone):
    """{six_site, six_offset, tolerant, smoothed} of one read, each also over the region with its peak (_foot, _peak_cm)."""
    row_cm, col_cm = cm
    overlap = mask & ref_mask
    region = reading_region(overlap)
    difference = temp - ref_temp
    shifted = offset_removed_difference(temp, ref_temp, region)
    spots = site_spots(region, row_cm, col_cm, 0.0)

    tolerant = (tolerant_difference(temp, ref_temp, ref_mask, TOLERANCE_CM, row_cm, col_cm)
                - (temp[overlap].mean() - ref_temp[overlap].mean()))
    tolerant = np.where(region, tolerant, -np.inf)

    sigma = (SMOOTH_FWHM_CM / 2.355 / row_cm, SMOOTH_FWHM_CM / 2.355 / col_cm)
    smoothed = (ndimage.gaussian_filter(shifted, sigma)
                / np.maximum(ndimage.gaussian_filter(region.astype(float), sigma), 1e-6))
    smoothed = np.where(region, smoothed, -np.inf)

    out = dict(six_site=site_rule(difference, zone & region, spots), six_offset=site_rule(shifted, zone & region, spots),
               tolerant=tolerant[zone].max(initial=-np.inf), smoothed=smoothed[zone].max(initial=-np.inf))
    for name, values in [('six_site', difference), ('six_offset', shifted)]:
        out[f'{name}_foot'], out[f'{name}_peak_cm'] = site_peak({centre: values[spot].mean() for centre, spot in spots.values()}, zone, cm)
    for name, values in [('tolerant', tolerant), ('smoothed', smoothed)]:
        out[f'{name}_foot'], out[f'{name}_peak_cm'] = map_peak(values, zone, cm)
    return out


def anatomic_sites(frame):
    """The six clinical sites on this foot's own landmarks, in placement's frame (u along the foot, v across): the
    hallux at its zone's box centre; the first, third and fifth metatarsal heads on the line between the forefoot's
    widest points, the first and fifth at the middle of their zones' spans across the foot and the third halfway between
    the widest points, all on the line itself; the lateral midfoot and the heel at their zones' box centres. A clinician
    puts the thermometer on the heads themselves, while six_site reads fixed atlas cells."""
    medial, lateral, heel = frame['medial'], frame['lateral'], frame['heel']
    on_line = lambda t: medial + t * (lateral - medial)
    line_u, v = on_line(np.mean(TOE_ZONES['hallux'][0]))
    front = frame['front_u'](v)
    low, high = TOE_ZONES['hallux'][1]
    deepest = max(min(front + high, line_u - BALL_GAP_U), front + low)
    head_u = (medial[0] + lateral[0]) / 2
    f, v_midfoot = (np.mean(r) for r in MIDFOOT_ZONES['midfoot_lateral'])
    return {'hallux': np.array([(front + low + deepest) / 2, v]),
            'MTH1': on_line(np.mean(LINE_ZONES['MTH1'][0])),
            'MTH3': on_line(0.5),
            'MTH5': on_line(np.mean(LINE_ZONES['MTH5'][0])),
            'midfoot': np.array([head_u + f * (heel[0] - head_u), v_midfoot]),
            'heel': heel + np.array([np.mean(HEEL_ZONE[0]), np.mean(HEEL_ZONE[1])])}


def anatomic_cells(frame, cells):
    """{site: (row, col)} of the read's cells that hold each anatomic site. Placement's frame and the cells are two
    fits of the same atlas, so a site goes through image coordinates; a site off the grid is left out."""
    points, basis = cells
    origin = points[0] - np.array([0.5 / GRID[0], 0.5 / GRID[1]]) @ basis
    out = {}
    for site, uv in anatomic_sites(frame).items():
        u, v = (frame['origin'] + uv @ frame['basis'] - origin) @ np.linalg.inv(basis)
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
    difference = temp - ref_temp
    readings = {cell: difference[cell] for cell in sites.values() if region[cell]}
    foot, peak_cm = site_peak(readings, zone, cm)
    return dict(anatomic=max((value for cell, value in readings.items() if zone[cell]), default=-np.inf), anatomic_foot=foot, anatomic_peak_cm=peak_cm)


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
    own median, as it is and as a z against the population atlas (mean, SD per cell), and the warmest cell."""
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


def inaoe_sites(name, side):
    """{(outline, target): site cells} of an INAOE foot, read on its given outline as the target."""
    temp, _ = load_foot(next(INAOE_FEET.glob(f'*/{name}')), name, side)
    return {('given', 'target'): foot_sites(temp, temp > 0, MM_PER_CSV_PIXEL, INAOE_FIT_PIXEL_MM)}


def capture_sites(capture):
    """{(outline, target): site cells} of an external capture's four lesion-free reads (data.external.captures): each
    foot as the target, on the consensus and the given outline. The lesion reads are the consensus target's."""
    images = dict(target=capture['feet']['L'][0], other=capture['feet']['R'][0])
    outlines = dict(consensus=dict(target=capture['feet']['L'][1], other=capture['feet']['R'][1]),
                    given=dict(target=capture['given']['L'], other=capture['given']['R']))
    return {(o, s): foot_sites(images[s], outlines[o][s], capture['pixel_mm'], EXTERNAL_FIT_PIXEL_MM) for o in outlines for s in images}


def foot_statistics(cache, reads, sites, atlas):
    """Every statistic of the given reads of one foot's cache; reads maps a cache row to its (outline, target)."""
    cache = dict(cache)   # an NpzFile decompresses a whole array on every access
    out = []
    for row, read in reads.items():
        temp, mask, zone, cm = cache['temp'][row], cache['mask'][row], cache['zone'][row], cache['cm'][row]
        ref = cache['ref'][row]
        ref_temp, ref_mask = cache['ref_temp'][ref], cache['ref_mask'][ref]
        out.append(dict(cache_row=row, **readouts(temp, mask, ref_temp, ref_mask, cm, zone),
                        **anatomic(temp, mask, ref_temp, ref_mask, sites[read], zone, cm), **one_foot(temp, mask, atlas, zone, cm),
                        **site_range(temp, mask, sites[read], zone, cm)))
    return pd.DataFrame(out)


def foot_job(item):
    dataset, foot, reads, source, atlas, cache = item
    sites = inaoe_sites(*source) if dataset == 'INAOE' else capture_sites(source)
    return foot_statistics(np.load(cache / f'{dataset}_{foot:03d}.npz'), reads, sites, atlas).assign(dataset=dataset, foot=foot)


def lesion_free_atlases():
    """The atlases of INAOE's lesion-free feet with diabetes as stored, in the frozen pairs, so that a build that changes
    a foot, cut or cooled, is read against unchanged people. The nets' population reference (alarm.net) comes from the
    same pairs but from every foot of the other folds, controls included, over the whole outline and centred on its
    mean rather than on the reading region's median."""
    pairs, _ = load(FROZEN_V2)
    feet = np.flatnonzero(pairs['group'] == 'DM')
    deviations = np.stack([deviation(pairs['temp'][f], pairs['mask'][f]) for f in feet])
    return population_atlases(deviations, frozen_folds()[feet])


def table(directory, workers):
    """rules.csv of a lesions build: every read's statistics. INAOE feet are read against the atlas of the other folds'
    lesion-free feet, external captures against all of them (lesion_free_atlases). An external capture's sites come
    from data.external's outline, so a build made on another outline (comparison.criteria.STOCK_TABLES) keeps the
    rules.csv stored with it."""
    rows = pd.read_csv(directory / 'rows.csv', keep_default_na=False, low_memory=False)
    rows = rows[rows.read.isin(['free', 'lesion']) & (rows.cache_row != '')].astype({'cache_row': int, 'foot': int})
    reads = {(d, f): dict(zip(part.cache_row, zip(part.outline, part.target))) for (d, f), part in rows.groupby(['dataset', 'foot'])}
    cache = directory / 'cache'

    folds, atlases = frozen_folds(), lesion_free_atlases()
    inaoe = sorted(f for d, f in reads if d == 'INAOE')

    feet = rows[rows.dataset == 'INAOE'].groupby('foot')[['name', 'side']].first()
    jobs = [('INAOE', f, reads['INAOE', f], tuple(feet.loc[f]), atlases[folds[f]], cache) for f in inaoe]
    jobs += [(c['dataset'], foot, reads[c['dataset'], foot], c, atlases['all'], cache)
             for _, group in groupby(captures(), itemgetter('dataset')) for foot, c in enumerate(group) if (c['dataset'], foot) in reads]
    with Pool(workers, maxtasksperchild=8) as pool:
        out = pd.concat(pool.imap_unordered(foot_job, jobs, chunksize=1))
    return out[['dataset', 'foot', 'cache_row', *STATISTICS, *FOOT_COLUMNS]].sort_values(['dataset', 'foot', 'cache_row'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tables', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=16)
    a = parser.parse_args()
    table(a.tables, a.workers).to_csv(a.tables / 'rules.csv', index=False)
    print('wrote', a.tables / 'rules.csv')
