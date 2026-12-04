"""Figure 4: one planted pre-ulcerative lesion as each detector reads it: the thermograms of the two feet, then each detector's margin over
its threshold, with the foot alone by the best one-foot rule and the model and with both feet by the best form of the rule and the model. The lesion is one of
those off the toes that both of the model's readings locate and neither rule does, although its highest reading lies there too: of the
lesions on SHOWN, the one whose margins lie nearest to the medians over all of them. The model's weights read its cells again and the lesion is planted again on the native pixels, so the figure needs the
reported run and INAOE's thermograms. figures/framework.py draws the same case.

    uv run python -m figures.example [--out <dir>]
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from alarm.net import READINGS, alarm_map, foot_planes, scored_region
from alarm.score import WEIGHTS, fold_nets
from comparison import criteria as C, located
from data.inaoe import MM_PER_CSV_PIXEL, REPORTED, load_foot
from detectors.rules import deviation, foot_sites, lesion_free_atlases, tolerant_map
from figures.feet import cell_xy, credit_circle, outline_on_cells, smooth_map, thermogram_on_cells, under, unread_foot
from figures.style import MM, MODEL, TEXT_MM, axes_at, group_heading, save
from layer.atlas import cell_points
from layer.cells import INAOE_FIT_PIXEL_MM, person_folds, reading_region, trimmed_outline
from lesions import law
from lesions.build import RISE, SEEDS, planted_lesion, stored_cells
from lesions.placement import TOE_ZONES, foot_frame, lesion_center, peak_distance

BUILD = REPORTED / 'test'
SHOWN = 'DM055_F'      # of the five people whose margins lie nearest to those medians, the one whose thermograms show the toes of both feet apart
LABELS = dict(one_range='Above the median', one_atlas='$z$-score', one_hottest='Maximum', one_itr='Six-site range', tolerant='Tolerant form', one_foot='Model', two_foot='Model')
MARGIN_COLORS = LinearSegmentedColormap.from_list('margin', [(0, '#f3f6fa'), (0.75, '#27496d'), (0.75, '#e0663a'), (1, '#f7b267')])    # darker toward the threshold and warm over it, so that gray is left to what is not read
MARGINS = dict(cmap=MARGIN_COLORS, vmin=-3, vmax=1)
MARK = dict(marker='X', ms=3.9, mfc='white', mec=MODEL, mew=0.6, ls='none')    # a detector's mark


def operating_points(table):
    """{detector: (its threshold, its interquartile range over lesion-free people)} of the detectors drawn: for each reading the rule
    that locates the most lesions, then the model."""
    free, best = C.free_units(table), json.loads(located.RESULTS.read_text())['by_rise'][f'{RISE:g}']
    drawn = [detector for reading in READINGS for detector in (best[reading]['all']['rule'], reading)]
    return {detector: (C.detector_thresholds(free, detector)[detector], np.subtract(*np.percentile(free[detector], [75, 25]))) for detector in drawn}


def typical_case(table, points):
    """The pre-ulcerative lesion at RISE described above."""
    lesions, free = C.lesion_reads(table), C.free_units(table)
    found = C.located_by(free, lesions, points)
    margins = np.stack([(lesions[d] - threshold) / iqr for d, (threshold, iqr) in points.items()])
    typical = (np.logical_and.reduce([where if detector in READINGS else ~where for detector, where in found.items()]) & ~lesions.zone.isin(TOE_ZONES)
               & np.logical_and.reduce([lesions[f'{d}_cm'] <= C.LOCATED_CM for d in points])).to_numpy()
    distance = ((margins - np.median(margins[:, typical], 1)[:, None]) ** 2).sum(0)
    return lesions.loc[np.where(typical & (lesions.unit == SHOWN), distance, np.inf).argmin()]


def case_readings(lesion):
    """The case's cells; the model's input planes in each reading; and {detector: its readings over the cells it reads, NaN outside
    them} of the rules in LABELS and of the model, read by the nets of the fold that holds the case's foot."""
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


def margin_map(ax, outcome, cells, foot, at_sites=False):
    """A detector's margin over its threshold on its own cells, over the whole foot in light gray, with the threshold's contour, the 2 cm
    credit circle around the lesion's center and the mark; a detector of single sites as a disc at each, empty where the site lies outside the region that is read."""
    margins, mask, cm = outcome['margins'], cells['mask'], cells['cm']
    extent = (0, mask.shape[1] * cm[1], mask.shape[0] * cm[0], 0)
    if at_sites:
        unread_foot(ax, foot, extent)
        read, unread = np.argwhere(np.isfinite(margins)), np.argwhere(np.isneginf(margins))
        shown = ax.scatter(*cell_xy(read.T, cm), c=margins[tuple(read.T)], s=34, ec=MODEL, lw=0.5, **MARGINS)
        ax.scatter(*cell_xy(unread.T, cm), s=34, fc='none', ec=MODEL, lw=0.5)
    else:
        shown, fine = smooth_map(ax, margins, ~np.isnan(margins), extent, foot, **MARGINS)
        ax.contour(np.where(np.isnan(fine), -9, fine), levels=[0], colors=MODEL, linewidths=0.6, extent=shown.get_extent(), origin='upper')
    credit_circle(ax, cell_xy(lesion_center(cells['zone']), cm))
    ax.plot(*cell_xy(outcome['mark'], cm), **MARK)
    return shown


def margin_bar(fig, shown, cax):
    """The margin color bar, the threshold marked at 0."""
    bar = fig.colorbar(shown, cax=cax, orientation='horizontal', extend='min', extendfrac=0.015)
    bar.set_ticks([-3, -2, -1, 0, 1], labels=['\u22123', '\u22122', '\u22121', '0', '1'])
    bar.ax.axvline(0, color=MODEL, lw=0.8)
    bar.set_label('Margin over the threshold (lesion-free IQR)')
    return bar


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
    """The color limits of the case's thermograms in Figures 1 and 4, from both feet's pixels."""
    return np.percentile(np.concatenate([image[image > 0] for image in pixels['images'].values()]), [1, 99.5])


def example(out):
    table = C.tables(BUILD)
    points = operating_points(table)
    lesion = typical_case(table, points)
    cells, _, readings = case_readings(lesion)
    outcomes = {detector: case_outcome(readings[detector], points[detector], cells) for detector in points}
    pixels = case_pixels(lesion)
    feet = {foot: outline_on_cells(pixels['outlines'][foot], pixels['cells'][foot]) for foot in pixels['outlines']}
    cm, (rows, cols) = cells['cm'], cells['mask'].shape
    extent = (0, cols * cm[1], rows * cm[0], 0)    # cm, the toe tip at the top
    center = cell_xy(lesion_center(cells['zone']), cm)

    height_mm, width_mm = 84, 24.5
    fig = plt.figure(figsize=(TEXT_MM * MM, height_mm * MM), layout='none')
    left_mm = [k * (width_mm + 2.6) + gap for k, gap in enumerate((2, 2, 7, 7, 12, 12))]    # six panels at one pitch, the pairs set apart

    def panel(k, title, below):
        ax = axes_at(fig, left_mm[k], 12, width_mm, 55)
        under(ax, below)
        ax.set_title(f"({'abcdef'[k]}) {title}", loc='left', fontweight='bold')
        ax.set_axis_off()
        return ax

    (low, high), sides, other_side = temperature_range(pixels), dict(L='left', R='right'), 'L' if lesion.side == 'R' else 'R'
    panels = [panel(0, 'Foot', sides[lesion.side]), panel(1, 'Other foot', f'{sides[other_side]}, mirrored')]
    for ax, name in zip(panels, ('target', 'other')):
        temperature = thermogram_on_cells(ax, *(pixels[part][name] for part in ('images', 'outlines', 'cells')), extent, cmap='inferno', vmin=low, vmax=high)
    credit_circle(panels[0], center)
    for k, (detector, outcome) in enumerate(outcomes.items(), 2):
        result = 'located' if outcome['distance'] <= C.LOCATED_CM else f"alarm {outcome['distance']:.1f} cm away"
        panels.append(panel(k, LABELS[detector], result if outcome['alarmed'] else 'no alarm'))
        margin = margin_map(panels[k], outcome, cells, feet['target'], detector == 'one_itr')
    for ax in panels:
        ax.set(xlim=(-0.5, extent[1] + 0.5), ylim=(extent[2] + 0.6, -0.8))
    for k, heading in ((0, 'Thermograms'), (2, 'One foot'), (4, 'Both feet')):
        group_heading(fig, panels[k], panels[k + 1], heading, above_mm=6.0)
    bar_axes = lambda first, last: axes_at(fig, left_mm[first], 73, left_mm[last] + width_mm - left_mm[first], 1.8)
    fig.colorbar(temperature, cax=bar_axes(0, 1), orientation='horizontal', extend='both', extendfrac=0.03).set_label('Temperature (°C)')
    margin_bar(fig, margin, bar_axes(2, 5))
    save(fig, out, 'fig4_example')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    example(parser.parse_args().out)
