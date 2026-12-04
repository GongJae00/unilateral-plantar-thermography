"""Figure 5: planted 2 °C pre-ulcerative lesions as the best one-foot rule and the model read them with one foot (shown_lesions). The model's weights
read their cells again and the lesions are planted again on the native pixels, so the figure needs the reported run and INAOE's thermograms. What
the other figures need of a case is here too.

    uv run python -m figures.example [--out <dir>]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from alarm.net import READINGS, alarm_map, foot_planes, scored_region
from alarm.score import WEIGHTS, fold_nets
from comparison import criteria as C, located
from data.inaoe import MM_PER_CSV_PIXEL, REPORTED, load_foot
from detectors.rules import deviation, foot_sites, lesion_free_atlases, tolerant_map
from figures.feet import cell_xy, credit_circle, outline_on_cells, smooth_map, thermogram_on_cells, unread_foot
from figures.style import INK, TEXT_MM, axes_at, canvas, color_bar, named, save, text_at
from layer.atlas import cell_points
from layer.cells import INAOE_FIT_PIXEL_MM, person_folds, reading_region, trimmed_outline
from lesions import law
from lesions.build import RISE, SEEDS, planted_lesion, stored_cells
from lesions.placement import TOE_ZONES, foot_frame, lesion_center, peak_distance

BUILD = REPORTED / 'test'
PLACES = dict(hallux='Hallux', MTH1='1st metatarsal head', MTH3_4='3rd–4th metatarsal heads', midfoot_lateral='Midfoot', heel='Heel')      # the read part of a lesser toe is smaller than the dot
TOES_SHOWN = {5, 8, 12, 13, 23, 24, 25, 30, 32, 34, 36, 41, 43, 56, 57, 78, 91, 93, 95, 102, 104, 105, 110, 114, 118, 121}      # people with diabetes whose outlines show the toes
HEIGHT_MM, TOPS_MM, ROW_MM, FOOT_MM = 84, (9, 50.5), 33.5, 31      # the rows of lesions, how much of the page a row of feet takes and how long a foot is
CASE_MM, PITCH_MM = 54, 16.2                                       # from one lesion to the next and from one of its feet to the next
SHOWN = 'DM055_F'      # of the five people whose margins lie nearest to the medians of typical_case, the one whose thermograms show the toes of both feet apart
MARGIN_COLORS = LinearSegmentedColormap.from_list('margin', [(0, '#f6f8fb'), (0.75, '#6d90b3'), (0.75, '#d9532c'), (1, '#f9a65a')])    # darker toward the threshold and warm over it, so that gray is left to what is not read
OVER_MEAN = dict(cmap='inferno', vmin=-4, vmax=4)                  # degC, of a thermogram over the foot's mean
MARGINS = dict(cmap=MARGIN_COLORS, vmin=-1.5, vmax=0.5)
ALARMED, SILENT = (dict(marker='o', ms=4.6, mfc=fill, mec=edge, mew=0.9, ls='none', clip_on=False, zorder=6) for fill, edge in ((INK, 'white'), ('white', INK)))      # a detector's mark where it alarms and where it does not


def operating_points(table):
    """{detector: (its threshold, its interquartile range over lesion-free people)} of the detectors drawn: for each reading the rule
    that locates the most lesions, then the model."""
    free, best = C.free_units(table), json.loads(located.RESULTS.read_text())['by_rise'][f'{RISE:g}']
    drawn = [detector for reading in READINGS for detector in (best[reading]['all']['rule'], reading)]
    return {detector: (C.detector_thresholds(free, detector)[detector], np.subtract(*np.percentile(free[detector], [75, 25]))) for detector in drawn}


def typical_case(table, points):
    """Of SHOWN's pre-ulcerative lesions at RISE off the toes that the model locates in both readings and neither rule does, every mark on the lesion, the
    one whose margins lie nearest to the medians of such lesions."""
    lesions, free = C.lesion_reads(table), C.free_units(table)
    found = C.located_by(free, lesions, points)
    margins = np.stack([(lesions[d] - threshold) / iqr for d, (threshold, iqr) in points.items()])
    typical = (np.logical_and.reduce([where if detector in READINGS else ~where for detector, where in found.items()]) & ~lesions.zone.isin(TOE_ZONES)
               & np.logical_and.reduce([lesions[f'{d}_cm'] <= C.LOCATED_CM for d in points])).to_numpy()
    distance = ((margins - np.median(margins[:, typical], 1)[:, None]) ** 2).sum(0)
    return lesions.loc[np.where(typical & (lesions.unit == SHOWN), distance, np.inf).argmin()]


def case_readings(lesion):
    """The case's cells; the model's input planes in each reading; and {detector: its readings over the cells it reads, NaN outside
    them} of the rules of one foot, of the tolerant form and of the model, read by the nets of the fold that holds the case's foot."""
    cells = {name: values[0] for name, values in stored_cells(BUILD, lesion.foot, reads=[lesion.cache_row]).items()}
    temp, mask, cm, ref_temp, ref_mask = (cells[name] for name in ('temp', 'mask', 'cm', 'ref_temp', 'ref_mask'))
    fold, planes = person_folds()[lesion.foot], {}
    lesion_free, _ = load_foot(lesion.unit, lesion.side)
    sites = np.zeros_like(mask)
    sites[tuple(np.transpose(list(foot_sites(lesion_free, lesion_free > 0, MM_PER_CSV_PIXEL, INAOE_FIT_PIXEL_MM).values())))] = True
    above, (mean, sd) = deviation(temp, mask), lesion_free_atlases()[fold]
    at_sites = np.where(sites, np.nan_to_num(above, nan=-np.inf), np.nan)      # a site outside the reading region is drawn and not read
    readings = dict(one_range=above, one_atlas=(above - mean) / sd, one_hottest=np.where(np.isnan(above), np.nan, temp), one_itr=at_sites - np.nanmin(above[sites]),
                    tolerant=np.where(reading_region(mask & ref_mask), tolerant_map(temp, mask, ref_temp, ref_mask, cm), np.nan))
    for reading, recipe in READINGS.items():
        nets, populations = fold_nets(WEIGHTS / reading, 'cpu')
        planes[reading] = foot_planes(temp[None], mask[None], ref_temp, ref_mask, cm, populations[fold], recipe)
        readings[reading] = np.where(scored_region(mask, ref_mask, recipe['reads_other_foot']), alarm_map(nets[fold], planes[reading])[0], np.nan)
    return cells, {reading: stack[0].numpy() for reading, stack in planes.items()}, readings


def case_outcome(readings, point, cells):
    """A detector's margin map in lesion-free IQRs, the cell it marks, its distance to the lesion and whether the detector alarms there."""
    threshold, iqr = point
    mark = np.unravel_index(np.nanargmax(readings), cells['mask'].shape)
    return dict(margins=(readings - threshold) / iqr, mark=mark, distance=peak_distance(mark, cells['zone'], cells['cm']), alarmed=readings[mark] >= threshold)


def margin_map(ax, outcome, cells, foot, site_mm=None, credit=True):
    """A detector's margin over its threshold on its own cells, over the whole foot in light gray, with the threshold's contour, the 2 cm
    credit circle around the lesion's center and the mark; a detector of single sites as a disc of site_mm at each, empty where
    the site lies outside the region that is read."""
    margins, mask, cm = outcome['margins'], cells['mask'], cells['cm']
    extent = (0, mask.shape[1] * cm[1], mask.shape[0] * cm[0], 0)
    if site_mm:
        unread_foot(ax, foot, extent)
        read, unread = np.argwhere(np.isfinite(margins)), np.argwhere(np.isneginf(margins))
        shown = ax.scatter(*cell_xy(read.T, cm), c=margins[tuple(read.T)], s=(site_mm * 72 / 25.4) ** 2, ec=INK, lw=0.5, **MARGINS)
        ax.scatter(*cell_xy(unread.T, cm), s=(site_mm * 72 / 25.4) ** 2, fc='none', ec=INK, lw=0.5)
    else:
        shown, fine = smooth_map(ax, margins, ~np.isnan(margins), extent, foot, **MARGINS)
        ax.contour(np.where(np.isnan(fine), -9, fine), levels=[0], colors=INK, linewidths=0.8, extent=shown.get_extent(), origin='upper')
    if credit:
        credit_circle(ax, cell_xy(lesion_center(cells['zone']), cm))
    ax.plot(*cell_xy(outcome['mark'], cm), **(ALARMED if outcome['alarmed'] else SILENT))
    return shown


def planted_thermogram(lesion):
    """The thermogram of a foot of the build with a row's lesion planted as lesions.build plants it, its temperature change there, the
    foot's outline and the planted center."""
    temp, _ = load_foot(lesion.unit, lesion.side)
    frame = foot_frame(temp, temp > 0, MM_PER_CSV_PIXEL)
    center, _, solution = planted_lesion(lesion.condition, lesion.zone, int(lesion.k), SEEDS['INAOE'], lesion.foot, temp, temp > 0, frame, MM_PER_CSV_PIXEL)
    own, of_foot = law.at_rise(solution, lesion.rise_c)
    change = solution['cooling'] + own + of_foot
    return temp + change, change, trimmed_outline(temp, temp > 0, MM_PER_CSV_PIXEL), center


def case_pixels(lesion):
    """The case's two feet on their native pixels, the target with its lesion planted: their images, trimmed outlines and fitted
    cells, and the planted center."""
    target, _, outline, center = planted_thermogram(lesion)
    other, _ = load_foot(lesion.unit, 'L' if lesion.side == 'R' else 'R')
    outlines = dict(target=outline, other=trimmed_outline(other, other > 0, MM_PER_CSV_PIXEL))
    return dict(images=dict(target=target, other=other), outlines=outlines,
                cells={foot: cell_points(outline, INAOE_FIT_PIXEL_MM) for foot, outline in outlines.items()}, center=tuple(center), side=lesion.side)


def temperature_range(pixels):
    """The color limits of the case's thermograms, from both feet's pixels."""
    return np.percentile(np.concatenate([image[image > 0] for image in pixels['images'].values()]), [1, 99.5])


def shown_lesions(table):
    """{name: its lesion}: at each of six places, of the lesions that the model locates there, the one whose output lies nearest to their median, and
    of all the lesions that it does not locate, the one nearest to theirs, each on a foot that shows its toes, of a person not drawn yet."""
    lesions, free = C.lesion_reads(table), C.free_units(table)
    located, drawn = C.located_by(free, lesions, ['one_foot'])['one_foot'], {}
    for name, of_column in [*((name, located & (lesions.zone == zone)) for zone, name in PLACES.items()), ('Missed', ~located)]:
        shown = lesions[of_column]
        nearest = shown.loc[(shown.one_foot - shown.one_foot.median()).abs().sort_values(kind='stable').index]
        people = {lesion.unit for lesion in drawn.values()}
        drawn[name] = next(lesion for _, lesion in nearest.iterrows() if int(lesion.unit[2:5]) in TOES_SHOWN and lesion.unit not in people)
    return drawn


def example(out):
    table = C.tables(BUILD)
    points = {detector: point for detector, point in operating_points(table).items() if detector.startswith('one')}
    fig = canvas(TEXT_MM, HEIGHT_MM)
    for k, (name, lesion) in enumerate(shown_lesions(table).items()):
        cells, _, readings = case_readings(lesion)
        pixels, cm, (rows, cols) = case_pixels(lesion), cells['cm'], cells['mask'].shape
        foot, extent = outline_on_cells(pixels['outlines']['target'], pixels['cells']['target']), (0, cols * cm[1], rows * cm[0], 0)      # cm, the toe tip at the top
        left, top = k % 3 * CASE_MM, TOPS_MM[k // 3]
        panels = [axes_at(fig, left + column * PITCH_MM, top, PITCH_MM, ROW_MM, frame=False) for column in range(3)]
        image, outline = (pixels[part]['target'] for part in ('images', 'outlines'))
        thermal = thermogram_on_cells(panels[0], image - image[outline].mean(), outline, pixels['cells']['target'], extent, **OVER_MEAN)
        credit_circle(panels[0], cell_xy(lesion_center(cells['zone']), cm))
        for ax, (detector, point) in zip(panels[1:], points.items()):
            margin = margin_map(ax, case_outcome(readings[detector], point, cells), cells, foot, site_mm=2.8 if detector == 'one_itr' else None)
        for ax in panels:      # every foot as long as the others
            ax.set(xlim=np.array([-0.5, 0.5]) * extent[2] * PITCH_MM / FOOT_MM + extent[1] / 2, ylim=np.array([0.5, -0.5]) * extent[2] * ROW_MM / FOOT_MM + extent[2] / 2)
        for column, read_by in enumerate(('foot', 'rule', 'model') if k < 3 else ()):
            text_at(fig, left + (column + 0.5) * PITCH_MM, top - 1, read_by, ha='center')
        named(fig, left + 0.5, top - (5.5 if k < 3 else 1.5), 'abcdef'[k], name)
    bars = 3 * CASE_MM + 1
    color_bar(fig, thermal, bars, TOPS_MM[0] + 6, ROW_MM - 10, [-4, -2, 0, 2, 4], 'foot (°C)')
    color_bar(fig, margin, bars, TOPS_MM[1] + 7.5, ROW_MM - 11.5, [-1.5, -1, -0.5, 0, 0.5], 'rule, model\n(IQR)')
    save(fig, out, 'fig5_example')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    example(parser.parse_args().out)
