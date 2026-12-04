"""Figure 2: the method from the thermogram to the alarm, on one capture of IAC-TecMed: the outlines, a planted lesion, the sole map, the
model's inputs, the model with a feature map of every level, and its output with both feet. The model's weights read the capture again, so the
figure needs the reported run and IAC-TecMed's thermograms.

    uv run python -m figures.framework [--out <dir>]
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

from alarm.net import D, P_MEAN, P_SD, READINGS, fold_alarm_map, foot_planes
from alarm.score import WEIGHTS, fold_nets
from comparison import criteria as C
from comparison.internals import block_outputs
from data.external import iac_capture, outlined_feet, read_outlines
from data.inaoe import N_FOLDS
from figures.example import BUILD, OVER_MEAN, detector_tile
from figures.feet import cells_grid, close_to_foot, filled, pixel_grid, point_at, smooth_outline, thermogram
from figures.style import COMPUTED, TEXT_MM, THERMAL, axes_at, canvas, letter_at, save, text_at, tile_at
from layer.atlas import GRID, cell_points, cells_origin
from layer.cells import EXTERNAL_FIT_PIXEL_MM, trimmed_outline
from lesions import law
from lesions.build import RISE, SEEDS, planted_lesion, stored_cells
from lesions.placement import foot_frame

CAPTURE, ZONE = 'NRT001_T0', 'MTH3_4'
WARMING_C, SPREAD_C = 2.0, 1.8                          # the bright ends of the planted warming and of the SD of lesion-free feet
TOPS_MM, FOOT_MM, MAP_MM = (4.5, 48), 36, 31            # the tops of the rows, the height of the feet in the first and of the maps in the second
TILE_MM, ARROW_MM, SIGN_MM, LEVELS_MM = 15.5, 11.5, 4.4, 5.6      # the width of a foot's tile, and what an arrow, a sign of the sum and the arrow between two levels take
LEVEL_MM = [31, 22, 15, 10]                             # the height of a feature map of each level


def drawn_case():
    """The lesion of CAPTURE in ZONE that the model locates with one foot and with both, its planted image, and what the model reads and returns."""
    table = C.tables(BUILD)
    free, lesions = C.free_units(table, 'IAC'), C.lesion_reads(table, dataset='IAC')
    thresholds = C.all_thresholds(free)
    located = C.located_by(free, lesions, list(READINGS))
    lesion = lesions[(lesions.name == CAPTURE) & (lesions.zone == ZONE) & np.logical_and.reduce(list(located.values()))].sort_values('one_foot').iloc[0]

    capture = iac_capture(CAPTURE)
    images, pixel_mm = outlined_feet(capture), capture['pixel_mm']
    temp, outline = images['target']
    center, _, solution = planted_lesion('pre_ulcer', ZONE, int(lesion.k), SEEDS['IAC'], int(lesion.foot), temp, outline, foot_frame(temp, outline, pixel_mm), pixel_mm)
    own, of_foot = law.at_rise(solution, RISE)
    warmed = temp + solution['cooling'] + own + of_foot
    trimmed = trimmed_outline(temp, outline, pixel_mm)

    stored = stored_cells(BUILD, int(lesion.foot), 'IAC', reads=[lesion.cache_row])
    cells = {name: values[0] for name, values in stored.items() if name not in ('ref_temp', 'ref_mask')} | {name: stored[name][stored['ref'][0]] for name in ('ref_temp', 'ref_mask')}
    nets, populations = fold_nets(WEIGHTS / 'two_foot', 'cpu')
    planes = {fold: foot_planes(cells['temp'][None], cells['mask'][None], cells['ref_temp'], cells['ref_mask'], cells['cm'], populations[fold], READINGS['two_foot']) for fold in range(N_FOLDS)}
    levels = [level[0].numpy() for level in block_outputs(nets[0][0][0], planes[0])[0]]
    return dict(lesion=lesion, capture=capture, warmed=warmed, change=own + of_foot, trimmed=trimmed, center=center, points=cell_points(trimmed, EXTERNAL_FIT_PIXEL_MM),
                cells=cells, planes=planes[0][0].numpy(), output=fold_alarm_map(nets, planes)[0], levels=levels, thresholds=thresholds['two_foot'])


def arrow(page, start, end):
    """An arrow between two points in mm from the figure's top left corner."""
    page.annotate('', end, xytext=start, arrowprops=dict(arrowstyle='-|>,head_width=0.12,head_length=0.24', color='black', lw=0.8, shrinkA=0, shrinkB=0))


def named_below(fig, middle, bottom, name):
    for k, line in enumerate(name.split('\n')):
        text_at(fig, middle, bottom + 3.6 + 3.2 * k, line, ha='center')


def capture_tile(fig, case, left):
    """The camera's image around both feet with the outline of each; returns its right edge and the limits of its colors."""
    capture, outlines = case['capture'], read_outlines('IAC', CAPTURE)
    feet = np.logical_or.reduce(list(outlines.values()))
    rows, cols = (np.flatnonzero(feet.any(axis))[[0, -1]] + [-7, 8] for axis in (1, 0))
    width = FOOT_MM * np.ptp(cols) / np.ptp(rows)
    ax = tile_at(fig, left, TOPS_MM[0], width, FOOT_MM)
    low, high = np.percentile(capture['temp'][feet], 0.5) - 1, np.percentile(case['warmed'][case['trimmed']], 99.8)
    ax.imshow(capture['temp'], cmap=THERMAL, vmin=low, vmax=high, interpolation='bicubic')
    for outline in outlines.values():
        ax.contour(ndimage.gaussian_filter(outline.astype(float), 0.8), levels=[0.5], colors='white', linewidths=0.7)
    ax.set(xlim=cols - 0.5, ylim=rows[::-1] - 0.5)
    return left + width, (low, high)


def foot_tile(fig, case, image, left, low, high, edge=False):
    """One image of the foot on its own pixels."""
    ax = tile_at(fig, left, TOPS_MM[0], TILE_MM, FOOT_MM)
    points, extent = pixel_grid(image.shape, case['capture']['pixel_mm'] / 10)
    _, foot = thermogram(ax, image, case['trimmed'], points, extent, low, high, edge)
    close_to_foot(ax, foot, extent)
    return ax


def planted_tiles(fig, case, left, scale):
    """The foot, the planted warming and the foot with it; returns their right edge."""
    for k, (image, style) in enumerate(((case['warmed'] - case['change'], scale), (case['change'], (0, WARMING_C)), (case['warmed'], scale))):
        ax = foot_tile(fig, case, image, left + k * (TILE_MM + SIGN_MM), *style, edge=k == 1)
        if k:
            text_at(fig, left + k * (TILE_MM + SIGN_MM) - SIGN_MM / 2, TOPS_MM[0] + FOOT_MM / 2, '+='[k - 1], ha='center', va='center')
    point_at(ax, (np.array(case['center'][::-1]) + 0.5) * case['capture']['pixel_mm'] / 10)
    return left + 3 * TILE_MM + 2 * SIGN_MM


def fitted_tile(fig, case, left, scale):
    """The grid fitted to the foot, every eighth line of it."""
    cm, (origin, basis) = case['capture']['pixel_mm'] / 10, (cells_origin(case['points']), case['points'][1])
    ax, span = foot_tile(fig, case, case['warmed'], left, *scale), np.linspace(0, 1, 400)
    for lines, at in ((GRID[0] // 8, lambda u: np.stack([0 * span + u, span], 1)), (GRID[1] // 8, lambda v: np.stack([span, 0 * span + v], 1))):
        for k in range(lines + 1):
            points = origin + at(k / lines) @ basis
            on_foot = smooth_outline(case['trimmed'], points)
            ax.plot(np.where(on_foot, (points[:, 1] + 0.5) * cm, np.nan), (points[:, 0] + 0.5) * cm, color='white', lw=0.4)


def map_tile(fig, left, top, height, cm, values, valid, low, high, cmap=THERMAL):
    """A sole map of height, cell by cell, the few between the toes without a value as those beside them; returns its right edge."""
    width = height * GRID[1] * cm[1] / (GRID[0] * cm[0])
    step = GRID[0] // len(values)
    valid = ndimage.binary_fill_holes(valid).reshape(len(values), step, -1, step).mean((1, 3)) >= 0.5
    tile_at(fig, left, top, width, height).imshow(np.where(valid, filled(values, valid), low), cmap=cmap, vmin=low, vmax=high, interpolation='nearest', aspect='auto')
    return left + width


def inputs(fig, case, left):
    """The four maps that the model reads, the other foot's without the search at its toes; returns their right edge."""
    planes, cells, middles = case['planes'], case['cells'], []
    other = cells['ref_temp'] - cells['ref_temp'][cells['ref_mask']].mean()
    for k, (plane, valid, style, name) in enumerate(((planes[D], cells['mask'], OVER_MEAN, 'Foot'), (other, cells['ref_mask'], OVER_MEAN, 'Other\nfoot'), (planes[P_MEAN], cells['mask'], OVER_MEAN, 'Mean'),
                                                     (planes[P_SD], cells['mask'], dict(low=0, high=SPREAD_C), 'SD'))):
        start = left if k == 0 else right + 1.2
        right = map_tile(fig, start, TOPS_MM[1], MAP_MM, cells['cm'], np.where(valid, plane, 0), valid, **style)
        middles.append((start + right) / 2)
        named_below(fig, middles[-1], TOPS_MM[1] + MAP_MM, name)
    text_at(fig, np.mean(middles[2:]), TOPS_MM[1] + MAP_MM + 6.8, 'of lesion-free feet', ha='center')
    return right


def lesion_channels(level, zone, mask, count=1):
    """The count channels of a level whose values at the lesion lie farthest from the rest of the foot's, in its SDs, the farthest last."""
    step = GRID[0] // level.shape[1]
    within = lambda cells: cells.reshape(level.shape[1], step, level.shape[2], step).mean((1, 3)) >= 0.5
    at, rest = within(zone & mask) if within(zone & mask).any() else zone.reshape(level.shape[1], step, level.shape[2], step).any((1, 3)), within(mask & ~zone)
    apart = abs(level[:, at].mean(1) - level[:, rest].mean(1)) / (level[:, rest].std(1) + 1e-3)
    return np.argsort(apart)[-count:], ndimage.binary_fill_holes(within(mask))


def model(fig, page, case, left):
    """The model's levels from left to right, each by the feature map that differs most at the lesion and by the number of its channels, with the skip
    connections; returns the right edge."""
    cells, middle, blocks = case['cells'], TOPS_MM[1] + MAP_MM / 2, []
    for k, level in enumerate(case['levels']):
        height = LEVEL_MM[min(k, 6 - k)]
        (channel,), foot = lesion_channels(level, cells['zone'], cells['mask'])
        low, high = np.percentile(level[channel][foot], [2, 98])
        right = map_tile(fig, left, middle - height / 2, height, cells['cm'], level[channel], cells['mask'], low, high, COMPUTED)
        named_below(fig, (left + right) / 2, TOPS_MM[1] + MAP_MM, str(len(level)))
        blocks.append((left, right, height))
        left = right + LEVELS_MM
    for k, (start, end) in enumerate(zip(blocks, blocks[1:])):
        arrow(page, (start[1] + 0.5, middle), (end[0] - 0.4, middle))
    for k in range(3):
        (_, start, height), (end, _, _) = blocks[k], blocks[6 - k]
        y = middle - height / 2 + (height - LEVEL_MM[k + 1]) / 4
        arrow(page, (start + 0.5, y), (end - 0.4, y))
    return blocks[-1][1]


def framework(out):
    case = drawn_case()
    cells, middle, below = case['cells'], TOPS_MM[0] + FOOT_MM / 2, TOPS_MM[1] + MAP_MM / 2
    fig = canvas(TEXT_MM, TOPS_MM[1] + MAP_MM + 8)
    page = axes_at(fig, 0, 0, TEXT_MM, TOPS_MM[1] + MAP_MM + 8)      # in mm, for the arrows
    page.set(xlim=(0, TEXT_MM), ylim=(TOPS_MM[1] + MAP_MM + 8, 0))
    page.set_axis_off()

    right, scale = capture_tile(fig, case, 0)
    lefts = dict(a=0, b=right + ARROW_MM)
    arrow(page, (right + 1.2, middle), (lefts['b'] - 1.2, middle))
    right = planted_tiles(fig, case, lefts['b'], scale)
    lefts['c'] = right + ARROW_MM
    arrow(page, (right + 1.2, middle), (lefts['c'] - 1.2, middle))
    fitted_tile(fig, case, lefts['c'], scale)
    start = lefts['c'] + TILE_MM + ARROW_MM
    arrow(page, (start - ARROW_MM + 1.2, middle), (start - 1.2, middle))
    for temp, mask in ((cells['temp'], cells['mask']), (cells['ref_temp'], cells['ref_mask'])):
        start = map_tile(fig, start, TOPS_MM[0], FOOT_MM, cells['cm'], temp, mask, *scale) + 1.2

    right = inputs(fig, case, 0)
    lefts.update(d=0, e=right + ARROW_MM)
    arrow(page, (right + 1.2, below), (lefts['e'] - 1.2, below))
    right = model(fig, page, case, lefts['e'])
    lefts['f'] = right + ARROW_MM
    arrow(page, (right + 1.2, below), (lefts['f'] - 1.2, below))
    ax = tile_at(fig, lefts['f'], TOPS_MM[1], MAP_MM * GRID[1] * cells['cm'][1] / (GRID[0] * cells['cm'][0]) + 2, MAP_MM)
    points, extent = cells_grid(case['points'], cells['cm'])
    detector_tile(ax, 'two_foot', case['output'], case['thresholds'], cells, smooth_outline(case['trimmed'], points), extent)
    for letter, left in lefts.items():
        letter_at(fig, left, TOPS_MM[letter in 'def'] - 1.4, letter)
    save(fig, out, 'fig2_framework')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    torch.set_num_threads(2)
    framework(parser.parse_args().out)
