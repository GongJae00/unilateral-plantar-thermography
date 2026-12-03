"""Figure 5: one planted lesion on the pair of feet it was read on, with each detector's margin over its threshold. The
lesion is the one nearest to the medians of its region among those that both of the model's readings locate and neither
best rule does. The model's weights read its cells again and the lesion is planted again on the native pixels, so the figure
needs the reported run and INAOE's thermograms. figures/framework.py draws the same case.

    uv run python -m figures.example [--out <dir>]
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle
from scipy import ndimage

from alarm.net import READINGS, alarm_map, foot_planes, scored_region
from alarm.score import WEIGHTS, fold_nets
from comparison import criteria as C
from comparison.located import MARGIN_DETECTORS, RESULTS, margin, model_alone, regions
from data.inaoe import MM_PER_CSV_PIXEL, REPORTED, load_foot
from detectors.rules import tolerant_map
from figures.style import MM, MODEL, TEXT_MM, ZERO, group_heading, save
from layer.atlas import GRID, cell_points, cells_origin
from layer.cells import INAOE_FIT_PIXEL_MM, TOE_ROWS, person_folds, reading_region, trimmed_outline
from lesions.build import LAWS, lesioned_image, planted_lesion, stored_cells
from lesions.placement import foot_frame, lesion_center, peak_distance

MARGINS = json.loads(RESULTS.read_text())['margins']
UPSAMPLE = 8         # display pixels per cell side in the foot maps
PAD = 4              # empty cells around the layer's, so that a foot reaching past them is drawn whole
UNREAD = '#cfcfcf'   # cells of the foot without a value: an input without enough skin, or a detector's unread rim
PEAK = dict(marker='X', ms=3.9, mfc='white', mec=MODEL, mew=0.6, ls='none')    # a detector's peak


def smooth_outline(outline, points, shape):
    """A foot's pixel outline, its edge smoothed over one pixel, at the image coordinates points of a display grid: the
    one outline every foot panel draws, on the image or on the layer's cells."""
    pad = 4
    field = ndimage.gaussian_filter(np.pad(outline, pad).astype(float), 1)
    return ndimage.map_coordinates(field, np.asarray(points).reshape(-1, 2).T + pad, order=1).reshape(shape) > 0.5


def cell_xy(cell, cm):
    """(x, y) in cm from the grid's corner of the center of a (row, col) cell, or of a point between cells."""
    return (cell[1] + 0.5) * cm[1], (cell[0] + 0.5) * cm[0]


def outline_on_cells(outline, cells):
    """smooth_outline on smooth_map's display grid, the layer's cells with PAD more on every side."""
    u, v = (((np.arange((n + 2 * PAD) * UPSAMPLE) + 0.5) / UPSAMPLE - PAD) / n for n in GRID)
    grid = np.stack(np.meshgrid(u, v, indexing='ij'), -1)
    return smooth_outline(outline, cells_origin(cells) + grid @ cells[1], grid.shape[:2])


def smooth_map(ax, values, shown, extent, foot=None, **style):
    """Cell values drawn as a field rather than as blocks: bilinear between cell centers, cut by the shown cells'
    outline smoothed over three quarters of a cell, so that the cell blocks and the teeth where a slanted edge crosses
    the cell rows do not read as an outline. foot, the foot's own outline on the display grid (outline_on_cells), is
    drawn under the field in light gray, so a cell without a value is never the white of a zero. The grid gains PAD cells on
    every side. Returns the image, whose extent the fine field shares, and the fine field (NaN outside), for contours."""
    left, right, bottom, top = extent
    pad_x, pad_y = PAD * (right - left) / shown.shape[1], PAD * (bottom - top) / shown.shape[0]
    extent = (left - pad_x, right + pad_x, bottom + pad_y, top - pad_y)
    shown, values = np.pad(shown, PAD), np.pad(values, PAD, mode='edge')
    nearest = ndimage.distance_transform_edt(~shown, return_distances=False, return_indices=True)
    fine = ndimage.zoom(values[tuple(nearest)], UPSAMPLE, order=1, mode='nearest', grid_mode=True)
    untoothed = ndimage.binary_opening(shown, structure=np.ones((3, 1), bool))    # a tooth is one cell row tall
    outline = ndimage.gaussian_filter(ndimage.zoom(untoothed.astype(float), UPSAMPLE, order=0, grid_mode=True), 0.75 * UPSAMPLE) > 0.5
    fine = np.where(outline if foot is None else outline & foot, fine, np.nan)
    if foot is not None:
        ax.imshow(np.where(foot, 0.0, np.nan), extent=extent, cmap=ListedColormap([UNREAD]), interpolation='antialiased')
        ax.contour(foot, levels=[0.5], colors=ZERO, linewidths=0.4, extent=extent, origin='upper')
    return ax.imshow(fine, extent=extent, interpolation='antialiased', **style), fine


def credit_circle(ax, center):
    """The 2 cm credit circle around the lesion's center, black dashes over a white line, so that it reads on every map."""
    ax.add_patch(Circle(center, C.LOCATED_CM, fill=False, ec='white', lw=1.3))
    ax.add_patch(Circle(center, C.LOCATED_CM, fill=False, ec=MODEL, lw=0.7, ls=(0, (3, 2))))


def margin_map(ax, outcome, cells, foot, toe_edge):
    """A detector's margin over its threshold on its own cells, over the whole foot in light gray, with the threshold's
    contour, the 2 cm credit circle around the lesion's center and the peak; toe_edge draws the toe rows' lower edge,
    where the model's toe and sole outputs, each with its own threshold, meet."""
    margins, mask, cm = outcome['margins'], cells['mask'], cells['cm']
    extent = (0, mask.shape[1] * cm[1], mask.shape[0] * cm[0], 0)
    shown, fine = smooth_map(ax, margins, ~np.isnan(margins), extent, foot, cmap='cividis', vmin=-3, vmax=1)
    ax.contour(np.where(np.isnan(fine), -9, fine), levels=[0], colors=MODEL, linewidths=0.6, extent=shown.get_extent(), origin='upper')
    if toe_edge:
        across = np.flatnonzero(mask[TOE_ROWS])    # across the foot only
        ax.plot([(across[0] + 0.5) * cm[1], (across[-1] + 0.5) * cm[1]], [TOE_ROWS * cm[0]] * 2, color='white', lw=0.5, ls=(0, (2, 1.5)))
    credit_circle(ax, cell_xy(lesion_center(cells['zone']), cm))
    ax.plot(*cell_xy(outcome['peak'], cm), **PEAK)
    return shown


def typical_case():
    """The lesion at RISE off the toes that both readings locate and neither best rule does, whose margins at the lesion lie
    nearest to the medians of its region."""
    lesions = C.lesion_reads(C.tables(REPORTED / 'lesions'))
    of_region = regions(lesions)
    typical = model_alone({d: C.located(lesions, MARGINS[d]['thresholds']) for d in MARGIN_DETECTORS}) & ~of_region['toes']
    median = lambda detector: np.select(list(of_region.values()), [MARGINS[detector]['regions'][region]['quantiles'][2] for region in of_region])
    distance = sum((margin(lesions, MARGINS[d]['thresholds'], MARGINS[d]['lesion_free_iqr']) - median(d)) ** 2 for d in MARGIN_DETECTORS)
    return lesions.loc[np.flatnonzero(typical)[np.argmin(distance[typical])]]


def case_readings(lesion):
    """The case's cells; the model's input planes in each reading; and {detector: {output: its readings over the cells it
    reads, NaN outside them}} of MARGIN_DETECTORS, the model read by the nets of the fold that holds the case's foot."""
    stored = stored_cells(REPORTED / 'lesions', lesion.foot)
    cells = {name: stored[name][lesion.cache_row] for name in ('temp', 'mask', 'zone', 'cm')}
    cells |= {name: stored[name][0] for name in ('ref_temp', 'ref_mask')}
    temp, mask, cm, ref_temp, ref_mask = (cells[name] for name in ('temp', 'mask', 'cm', 'ref_temp', 'ref_mask'))
    readings = dict(tolerant=dict(tolerant=np.where(reading_region(mask & ref_mask), tolerant_map(temp, mask, ref_temp, ref_mask, cm), np.nan)),
                    one_hottest=dict(one_hottest=np.where(reading_region(mask), temp, np.nan)))
    toes = np.arange(len(temp))[:, None] < TOE_ROWS
    fold, planes = person_folds()[lesion.foot], {}
    for reading, recipe in READINGS.items():
        nets, populations = fold_nets(WEIGHTS / reading, 'cpu')
        planes[reading] = foot_planes(temp[None], mask[None], ref_temp, ref_mask, cm, populations[fold], recipe)
        output, region = alarm_map(nets[fold], planes[reading])[0], scored_region(mask, ref_mask, recipe['reads_other_foot'])
        readings[reading] = {f'{reading}_toe': np.where(region & toes, output, np.nan), f'{reading}_body': np.where(region & ~toes, output, np.nan)}
    return cells, {reading: stack[0].numpy() for reading, stack in planes.items()}, readings


def case_outcome(detector, readings, cells):
    """The detector's margin map in lesion-free IQRs, and the peak cell of the output that reaches furthest over its
    threshold (as comparison.criteria.peak_cm takes it), its distance to the lesion's center and whether it alarms there."""
    thresholds, iqr = MARGINS[detector]['thresholds'], MARGINS[detector]['lesion_free_iqr']
    output = max(thresholds, key=lambda c: np.nanmax(readings[c]) - thresholds[c])
    peak = np.unravel_index(np.nanargmax(readings[output]), cells['mask'].shape)
    return dict(margins=np.fmax.reduce([(readings[c] - t) / iqr[c] for c, t in thresholds.items()]), peak=peak,
                distance=peak_distance(peak, cells['zone'], cells['cm']), alarmed=np.nanmax(readings[output]) >= thresholds[output])


def margin_bar(fig, shown, cax):
    """The margin color bar, the threshold marked at 0."""
    bar = fig.colorbar(shown, cax=cax, orientation='horizontal', extend='min', extendfrac=0.015)
    bar.set_ticks([-3, -2, -1, 0, 1], labels=['\u22123', '\u22122', '\u22121', '0', '1'])
    bar.ax.axvline(0, color=MODEL, lw=0.8)
    bar.set_label('Margin over the threshold (lesion-free IQR)')
    return bar


def case_pixels(lesion):
    """The case's two feet on their native pixels, the target with its lesion planted as lesions.build plants it: their images,
    trimmed outlines and fitted cells, and the planted center."""
    target, other = (load_foot(lesion.unit, side)[0] for side in (lesion.side, 'L' if lesion.side == 'R' else 'R'))
    frame = foot_frame(target, target > 0, MM_PER_CSV_PIXEL)
    planted, warming, cooling = planted_lesion(LAWS['focal'], lesion.foot, lesion.zone, int(lesion.k), target, target > 0, MM_PER_CSV_PIXEL, frame)
    outlines = dict(target=trimmed_outline(target, target > 0, MM_PER_CSV_PIXEL), other=trimmed_outline(other, other > 0, MM_PER_CSV_PIXEL))
    return dict(images=dict(target=lesioned_image(target, warming, cooling, lesion.amplitude), other=other), outlines=outlines,
                cells={foot: cell_points(outline, INAOE_FIT_PIXEL_MM) for foot, outline in outlines.items()},
                center=(planted['center_row'], planted['center_col']), side=lesion.side)


def temperature_range(pixels):
    """The color limits of the case's thermograms in Figs. 1 and 4, from both feet's pixels."""
    return np.percentile(np.concatenate([image[image > 0] for image in pixels['images'].values()]), [1, 99.5])


def example(out):
    """The two thermograms on the layer's cells, then each detector's margin over its threshold on the cells it reads, over
    the whole foot in light gray, with its peak and the 2 cm circle; the rule before the model in each group."""
    lesion = typical_case()
    cells, _, readings = case_readings(lesion)
    outcomes = {detector: case_outcome(detector, readings[detector], cells) for detector in MARGIN_DETECTORS}
    pixels = case_pixels(lesion)
    feet = {foot: outline_on_cells(pixels['outlines'][foot], pixels['cells'][foot]) for foot in pixels['outlines']}
    cm, (rows, cols) = cells['cm'], cells['mask'].shape
    extent = (0, cols * cm[1], rows * cm[0], 0)    # cm, the toe tip at the top
    center = cell_xy(lesion_center(cells['zone']), cm)
    label_size = plt.rcParams['legend.fontsize']

    height_mm = 81
    fig = plt.figure(figsize=(TEXT_MM * MM, height_mm * MM))
    fig.set_layout_engine('none')    # the grid below places the panels and headings, not the style's constrained layout
    grid = fig.add_gridspec(2, 9, width_ratios=[1, 1, 0.85, 1, 1, 0.6, 1, 0.15, 1], height_ratios=[54, 1.8], wspace=0.06,
                            hspace=0.26, top=1 - 12 / height_mm, bottom=10 / height_mm, left=0.01, right=0.99)

    def panel(column, title, under):
        ax = fig.add_subplot(grid[0, column])
        ax.text(0.5, -0.03, under, transform=ax.transAxes, ha='center', va='top', fontsize=label_size)
        ax.set_title(title, loc='left', fontweight='bold')
        ax.set_axis_off()
        return ax

    temp_range = temperature_range(pixels)
    thermograms = [panel(0, '(a) Target foot', 'right, mirrored'), panel(1, '(b) Other foot', 'left')]
    for ax, (image, valid), foot in zip(thermograms, [(cells['temp'], cells['mask']), (cells['ref_temp'], cells['ref_mask'])], feet.values()):
        shown, _ = smooth_map(ax, image, valid, extent, foot, cmap='inferno', vmin=temp_range[0], vmax=temp_range[1])
    credit_circle(thermograms[0], center)
    bar = fig.colorbar(shown, cax=fig.add_subplot(grid[1, 0:2]), orientation='horizontal', extend='both', extendfrac=0.03)
    bar.set_label('Temperature (°C)')

    maps = {}
    for column, title, detector in [(3, '(c) Tolerant form', 'tolerant'), (4, '(d) Model', 'two_foot'),
                                    (6, '(e) Foot\u2019s maximum', 'one_hottest'), (8, '(f) Model', 'one_foot')]:
        outcome = outcomes[detector]
        located = 'located' if outcome['distance'] <= C.LOCATED_CM else f"alarm {outcome['distance']:.1f} cm away"
        maps[detector] = panel(column, title, located if outcome['alarmed'] else 'no alarm')
        shown = margin_map(maps[detector], outcome, cells, feet['target'], toe_edge=detector in READINGS)
    margin_bar(fig, shown, fig.add_subplot(grid[1, 3:9]))
    for (first, second), heading in [(thermograms, 'Thermograms'), ((maps['tolerant'], maps['two_foot']), 'Both feet'),
                                     ((maps['one_hottest'], maps['one_foot']), 'Other foot hidden')]:
        group_heading(fig, first, second, heading, above_mm=6.0)
    fig.canvas.draw()

    peak = cell_xy(outcomes['two_foot']['peak'], cm)
    toe_y, foot_edge = TOE_ROWS * cm[0], 0.9 * cm[1] * np.flatnonzero(cells['mask'][TOE_ROWS])[0]
    for detector, text, xy, at in [('tolerant', 'excluded', (foot_edge + 0.45, 0.55 * extent[2]), 0.55 * extent[2]),
                                   ('tolerant', '2 cm around\nthe lesion\u2019s\ncenter',
                                    (center[0] - 0.95 * C.LOCATED_CM, center[1] - 0.3 * C.LOCATED_CM), center[1] - 2.6),
                                   ('two_foot', 'toe rows', (0.72 * extent[1], toe_y - 1.6), toe_y - 1.6),
                                   ('two_foot', 'threshold', (center[0] + 0.95, center[1] - 0.5), center[1] - 2.4),
                                   ('two_foot', 'peak', (peak[0] + 0.45, peak[1]), peak[1])]:
        ax, on_left = maps[detector], detector == 'tolerant'
        x = extent[0] - 2.2 if on_left else extent[1] + 2.2    # cm beside the foot, where the label's line starts
        limits = ax.get_xlim(), ax.get_ylim()
        for color, width in (('white', 1.5), (MODEL, 0.5)):
            ax.plot([x, xy[0]], [at, xy[1]], color=color, lw=width, clip_on=False, zorder=6)
        ax.set(xlim=limits[0], ylim=limits[1])    # the map keeps its scale
        ax.text(x + (-0.35 if on_left else 0.35), at, text, ha='right' if on_left else 'left', va='center', linespacing=1.15, fontsize=label_size)
    save(fig, out, 'fig5_example')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    example(parser.parse_args().out)
