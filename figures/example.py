"""Figure 4: one planted lesion on the pair of feet it was read on, with each detector's margin over its threshold. The
lesion is the one nearest to the medians of its region among those that both of the model's readings locate and neither
best rule does. Its readings are computed again from the model's weights and its lesion planted again on the native pixels,
and the largest gap to the stored readings is printed. figures/framework.py draws the same case.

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
from comparison.located import MARGIN_DETECTORS, RESULTS, margin, regions
from data.inaoe import GRID, INAOE_FEET, MM_PER_CSV_PIXEL, REPORTED, load_foot
from detectors.rules import TOLERANCE_CM, tolerant_difference
from figures.style import MM, MODEL, TEXT_MM, ZERO, group_heading, save
from layer.atlas import cell_points
from layer.cells import INAOE_FIT_PIXEL_MM, TOE_ROWS, person_folds, reading_region, reliability, trimmed_outline
from lesions.build import FOCAL_LAW, read_on_cells, stored_cells
from lesions.field import CONFIG as LESION_CONFIG
from lesions.placement import ZONES, draw, foot_frame, peak_distance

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


def cell_origin(cells):
    """Image coordinates of the layer's corner, from the centers of its cells."""
    points, basis = cells
    return points[0] - np.array([0.5 / GRID[0], 0.5 / GRID[1]]) @ basis


def outline_on_cells(outline, cells):
    """smooth_outline on smooth_map's display grid, the layer's cells with PAD more on every side."""
    u, v = (((np.arange((n + 2 * PAD) * UPSAMPLE) + 0.5) / UPSAMPLE - PAD) / n for n in GRID)
    grid = np.stack(np.meshgrid(u, v, indexing='ij'), -1)
    return smooth_outline(outline, cell_origin(cells) + grid @ cells[1], grid.shape[:2])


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


def margin_map(ax, margins, mask, foot, zone, cm, peak, toe_edge):
    """A detector's margin over its threshold on its own cells, over the whole foot in light gray, with the threshold's
    contour, the 2 cm credit circle around the lesion's center and the peak; toe_edge draws the toe rows' lower edge,
    where the model's toe and sole outputs, each with its own threshold, meet."""
    extent = (0, zone.shape[1] * cm[1], zone.shape[0] * cm[0], 0)
    shown, fine = smooth_map(ax, margins, ~np.isnan(margins), extent, foot, cmap='cividis', vmin=-3, vmax=1)
    ax.contour(np.where(np.isnan(fine), -9, fine), levels=[0], colors=MODEL, linewidths=0.6, extent=shown.get_extent(), origin='upper')
    if toe_edge:
        across = np.flatnonzero(mask[TOE_ROWS])    # across the foot only
        ax.plot([(across[0] + 0.5) * cm[1], (across[-1] + 0.5) * cm[1]], [TOE_ROWS * cm[0]] * 2, color='white', lw=0.5, ls=(0, (2, 1.5)))
    credit_circle(ax, (np.argwhere(zone).mean(0) * cm)[::-1])
    ax.plot((peak[1] + 0.5) * cm[1], (peak[0] + 0.5) * cm[0], **PEAK)
    return shown


def typical_case():
    """The lesion at RISE off the toes that both readings locate and neither best rule does, whose margins at the lesion lie
    nearest to the medians of its region."""
    lesions = C.lesion_reads(C.tables(REPORTED / 'lesions'))
    of_region = regions(lesions)
    located = {d: C.located(lesions, MARGINS[d]['thresholds']) for d in MARGIN_DETECTORS}
    typical = located['two_foot'] & located['one_foot'] & ~located['tolerant'] & ~located['one_hottest'] & ~of_region['toes']
    median = lambda detector: np.select(list(of_region.values()), [MARGINS[detector]['regions'][region]['quantiles'][2] for region in of_region])
    distance = sum((margin(lesions, MARGINS[d]['thresholds'], MARGINS[d]['lesion_free_iqr']) - median(d)) ** 2 for d in MARGIN_DETECTORS)
    return lesions.loc[np.flatnonzero(typical)[np.argmin(distance[typical])]]


def case_planes(lesion):
    """The case's cells and {reading: (the nets of the fold that holds its foot, their input planes)}."""
    cache = stored_cells(REPORTED / 'lesions', lesion.foot)
    feet = {name: cache[name][lesion.cache_row] for name in ('temp', 'mask', 'zone', 'cm')}
    feet |= {name: cache[name][0] for name in ('ref_temp', 'ref_mask')}
    fold, read = person_folds()[lesion.foot], {}
    for reading, recipe in READINGS.items():
        nets, populations = fold_nets(WEIGHTS / reading, 'cpu')
        read[reading] = nets[fold], foot_planes(feet['temp'][None], feet['mask'][None], feet['ref_temp'], feet['ref_mask'], feet['cm'],
                                                populations[fold], recipe)
    return feet, read


def case_readings(lesion):
    """The case's cells and each detector's readings over the cells it reads, NaN outside them: the tolerant rule's
    difference (as detectors.rules.readouts computes it), the foot's temperature, and the model's two outputs in each
    reading."""
    feet, read = case_planes(lesion)
    temp, mask, ref_temp, ref_mask = (feet[name] for name in ('temp', 'mask', 'ref_temp', 'ref_mask'))
    overlap = mask & ref_mask
    tolerant = tolerant_difference(temp, ref_temp, ref_mask, TOLERANCE_CM, *feet['cm']) - (temp[overlap].mean() - ref_temp[overlap].mean())
    readings = dict(tolerant=dict(tolerant=np.where(reading_region(overlap), tolerant, np.nan)),
                    one_hottest=dict(one_hottest=np.where(reading_region(mask), temp, np.nan)))
    toes = np.arange(len(temp))[:, None] < TOE_ROWS
    for reading, (nets, planes) in read.items():
        output, region = alarm_map(nets, planes)[0], scored_region(mask, ref_mask, READINGS[reading]['reads_other_foot'])
        readings[reading] = {f'{reading}_toe': np.where(region & toes, output, np.nan), f'{reading}_body': np.where(region & ~toes, output, np.nan)}
    return feet, readings


def case_outcome(lesion, readings, zone, cm, detector):
    """(margin map in lesion-free IQRs, peak cell, peak's distance to the lesion in cm, located): the peak is that of the
    output reaching furthest over its threshold, as comparison.criteria.peak_cm takes it; prints the largest gap
    between the recomputed foot readouts and peaks and the stored ones of this read."""
    thresholds, iqr = MARGINS[detector]['thresholds'], MARGINS[detector]['lesion_free_iqr']
    margins = np.fmax.reduce([(readings[c] - t) / iqr[c] for c, t in thresholds.items()])
    peaks = {c: np.unravel_index(np.nanargmax(readings[c]), zone.shape) for c in thresholds}
    stored = {c: (lesion[f'{c}_foot'], lesion[f'{c}_peak_cm']) for c in thresholds}
    print(detector, 'largest gap to the stored readout and peak distance',
          max(abs(np.nanmax(readings[c]) - stored[c][0]) for c in thresholds),
          max(abs(peak_distance(peaks[c], zone, cm) - stored[c][1]) for c in thresholds))
    output = max(thresholds, key=lambda c: np.nanmax(readings[c]) - thresholds[c])
    distance = peak_distance(peaks[output], zone, cm)
    return margins, peaks[output], distance, bool(np.nanmax(readings[output]) >= thresholds[output] and distance <= C.LOCATED_CM)


def margin_bar(fig, shown, cax):
    """The margin color bar, the threshold marked at 0."""
    bar = fig.colorbar(shown, cax=cax, orientation='horizontal', extend='min', extendfrac=0.015)
    bar.set_ticks([-3, -2, -1, 0, 1], labels=['\u22123', '\u22122', '\u22121', '0', '1'])
    bar.ax.axvline(0, color=MODEL, lw=0.8)
    bar.set_label('Margin over the threshold (lesion-free IQR)')
    return bar


def case_pixels(lesion):
    """The case's two feet on their native pixels, the target with its lesion planted as lesions.build plants it (the
    same random stream, so the same center, shape and field), each foot's trimmed outline and fitted cells; prints the
    largest gap between the target's cells read from these pixels and the stored read."""
    folder = next(INAOE_FEET.glob(f'*/{lesion.unit}'))
    other_side = 'L' if lesion.side == 'R' else 'R'
    temp, _ = load_foot(folder, lesion.unit, lesion.side)    # a right foot mirrored, as the layer reads it
    other, _ = load_foot(folder, lesion.unit, other_side)
    mask = temp > 0

    frame = foot_frame(temp, mask, MM_PER_CSV_PIXEL)
    valid = (reliability(temp, mask, MM_PER_CSV_PIXEL) > 0) & mask
    zone = ZONES.index(lesion.zone)
    rng = np.random.default_rng([LESION_CONFIG['seed'], LESION_CONFIG['dataset_codes']['INAOE'], int(lesion.foot), zone, int(float(lesion.k))])
    center, _ = draw(frame, lesion.zone, rng)
    spec_of, field_of, _ = FOCAL_LAW
    field, _, cooling, _, _ = field_of(spec_of(lesion.zone, rng), temp, mask, valid, center,
                                       'heel' if lesion.zone == 'heel' else 'forefoot', MM_PER_CSV_PIXEL, rng)
    lesioned = np.where(mask, temp + cooling + lesion.amplitude * field, 0)

    outline = trimmed_outline(temp, mask, MM_PER_CSV_PIXEL)
    cells = cell_points(outline, INAOE_FIT_PIXEL_MM)
    stored = stored_cells(REPORTED / 'lesions', lesion.foot)['temp'][lesion.cache_row]
    print('the case rebuilt on the pixels: largest gap to the stored cells', np.abs(read_on_cells(lesioned, mask, MM_PER_CSV_PIXEL, cells)[0] - stored).max())
    other_outline = trimmed_outline(other, other > 0, MM_PER_CSV_PIXEL)
    return dict(target=lesioned, other=other, target_outline=outline, other_outline=other_outline, center=center,
                target_cells=cells, other_cells=cell_points(other_outline, INAOE_FIT_PIXEL_MM), side=lesion.side)


def temperature_range(pixels):
    """The color limits of the case's thermograms in Figs. 1 and 4, from both feet's pixels."""
    return np.percentile(np.concatenate([pixels[foot][pixels[foot] > 0] for foot in ('target', 'other')]), [1, 99.5])


def example(out):
    """The two thermograms on the layer's cells, then each detector's margin over its threshold on the cells it reads, over
    the whole foot in light gray, with its peak and the 2 cm circle; the rule before the model in each group."""
    lesion = typical_case()
    feet, readings = case_readings(lesion)
    pixels = case_pixels(lesion)
    foot, other = (outline_on_cells(pixels[f'{name}_outline'], pixels[f'{name}_cells']) for name in ('target', 'other'))
    zone, cm = feet['zone'], feet['cm']
    rows, cols = zone.shape
    extent = (0, cols * cm[1], rows * cm[0], 0)    # cm, the toe tip at the top
    cell_xy = lambda cell: ((cell[1] + 0.5) * cm[1], (cell[0] + 0.5) * cm[0])

    height_mm = 81
    fig = plt.figure(figsize=(TEXT_MM * MM, height_mm * MM))
    fig.set_layout_engine('none')    # the grid below places the panels and headings, not the style's constrained layout
    grid = fig.add_gridspec(2, 8, width_ratios=[1, 1, 0.85, 1, 1, 0.75, 1, 1], height_ratios=[54, 1.8], wspace=0.06,
                            hspace=0.26, top=1 - 12 / height_mm, bottom=10 / height_mm, left=0.01, right=0.99)
    temp_range = temperature_range(pixels)
    axes = []
    for column, (image, valid, outline, title, side) in enumerate([(feet['temp'], feet['mask'], foot, '(a) Target foot', 'right, mirrored'),
                                                             (feet['ref_temp'], feet['ref_mask'], other, '(b) Other foot', 'left')]):
        ax = fig.add_subplot(grid[0, column])
        shown, _ = smooth_map(ax, image, valid, extent, outline, cmap='inferno', vmin=temp_range[0], vmax=temp_range[1])
        if column == 0:
            credit_circle(ax, (np.argwhere(zone).mean(0) * cm)[::-1])
        ax.text(0.5, -0.03, side, transform=ax.transAxes, ha='center', va='top', fontsize=plt.rcParams['legend.fontsize'])
        ax.set_title(title, loc='left', fontweight='bold')
        ax.set_axis_off()
        axes.append(ax)
    bar = fig.colorbar(shown, cax=fig.add_subplot(grid[1, 0:2]), orientation='horizontal', extend='both', extendfrac=0.03)
    bar.set_label('Temperature (°C)')

    panels = [('(c) Tolerant rule', 'tolerant'), ('(d) Model', 'two_foot'), ('(e) Maximum', 'one_hottest'), ('(f) Model', 'one_foot')]
    for column, (title, detector) in zip((3, 4, 6, 7), panels):
        margins, peak, distance, located = case_outcome(lesion, readings[detector], zone, cm, detector)
        ax = fig.add_subplot(grid[0, column])
        shown = margin_map(ax, margins, feet['mask'], foot, zone, cm, peak, toe_edge=len(MARGINS[detector]['thresholds']) > 1)
        outcome = 'located' if located else ('no alarm' if np.nanmax(margins) < 0 else f'alarm {distance:.1f} cm away')
        ax.text(0.5, -0.03, outcome, transform=ax.transAxes, ha='center', va='top', fontsize=plt.rcParams['legend.fontsize'])
        ax.set_title(title, loc='left', fontweight='bold')
        ax.set_axis_off()
        axes.append(ax)
    for (first, second), heading in [(axes[0:2], 'Thermograms'), (axes[2:4], 'Both feet'), (axes[4:6], 'Other foot hidden')]:
        group_heading(fig, first, second, heading, above_mm=6.0)
    margin_bar(fig, shown, fig.add_subplot(grid[1, 3:8]))
    fig.canvas.draw()
    center = (np.argwhere(zone).mean(0) * cm)[::-1]
    c_map, d_map = axes[2], axes[3]
    left_x, right_x = extent[0] - 2.2, extent[1] + 2.2    # cm beside the foot, where a label's line starts
    _, peak, _, _ = case_outcome(lesion, readings['two_foot'], zone, cm, 'two_foot')
    toe_y = TOE_ROWS * cm[0]
    across = np.flatnonzero(feet['mask'][TOE_ROWS])
    for ax, text, xy, at, side in [(c_map, 'not read', (0.9 * cm[1] * across[0] + 0.45, 0.55 * extent[2]), 0.55 * extent[2], 'left'),
                                   (c_map, '2 cm around\nthe lesion\u2019s\ncenter',
                                    (center[0] - 0.95 * C.LOCATED_CM, center[1] - 0.3 * C.LOCATED_CM), center[1] - 2.6, 'left'),
                                   (d_map, 'toe rows', (0.72 * extent[1], toe_y - 1.6), toe_y - 1.6, 'right'),
                                   (d_map, 'threshold', (center[0] + 0.95, center[1] - 0.5), center[1] - 2.4, 'right'),
                                   (d_map, 'peak', (cell_xy(peak)[0] + 0.45, cell_xy(peak)[1]), cell_xy(peak)[1], 'right')]:
        x = left_x if side == 'left' else right_x
        limits = ax.get_xlim(), ax.get_ylim()
        for color, width in (('white', 1.5), (MODEL, 0.5)):
            ax.plot([x, xy[0]], [at, xy[1]], color=color, lw=width, clip_on=False, zorder=6)
        ax.set(xlim=limits[0], ylim=limits[1])    # the map keeps its scale
        ax.text(x + (-0.35 if side == 'left' else 0.35), at, text, ha='right' if side == 'left' else 'left', va='center', linespacing=1.15,
                fontsize=plt.rcParams['legend.fontsize'])
    save(fig, out, 'fig4_example')
    print(lesion[['unit', 'side', 'zone', 'diameter_cm']].to_dict())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    example(parser.parse_args().out)
