"""Figure 2: the method from the thermogram to the alarm, on one capture of IAC-TecMed: the outlined feet, a planted lesion, both feet moved onto the
atlas, lesion-free feet on the atlas, the model's inputs, its blocks, and its output with both feet. The model's weights read the capture again, so the
figure needs the reported run and the thermograms of IAC-TecMed and INAOE.

    uv run python -m figures.article.framework [--out <dir>]
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from matplotlib.patches import Rectangle
from scipy import ndimage

from alarm.net import D, P_MEAN, P_SD, READINGS, fold_alarm_map, foot_planes
from alarm.score import WEIGHTS, fold_nets
from comparison import criteria as C
from data.layer.atlas import GRID, cell_points
from data.layer.cells import EXTERNAL_FIT_PIXEL_MM, inaoe_pairs, trimmed_outline
from data.sets.external import iac_capture, outlined_feet, read_outlines
from data.sets.inaoe import N_FOLDS
from figures.article.example import BUILD, OVER_MEAN, detector_tile
from figures.feet import cell_xy, cells_grid, close_to_foot, crop_to_foot, filled, lesion_ring, mean_sole, pixel_grid, smooth_outline, thermogram
from figures.style import TEXT_MM, THERMAL, axes_at, canvas, save, text_at, tile_at
from lesions.planting.build import RISE, SEEDS, planted_lesion, stored_cells
from lesions.planting.placement import foot_frame, lesion_center
from lesions.simulation import law

CAPTURE, ZONE = 'NRT001_T0', 'MTH3_4'
NAMES = dict(a='Segmentation', b='Simulated lesion', c='Atlas registration', d='Baseline feet', e='Inputs', f='U-Net', g='Output')
WARMING_C, SPREAD_C = 3.0, 1.8                      # the bright ends of the planted warming and of the SD of lesion-free feet
TOPS_MM, FOOT_MM, MAP_MM = (4.5, 60), 38, 34        # the tops of the rows, and the height of the feet in the first and of the maps in the second
TILE_MM, SIGN_MM, ARROW_MM, LINES = 16.8, 5.2, 10, 8      # the width of a foot's tile, what a sign of the sum and an arrow take, and the cells between two lines of the atlas's grid
OTHERS, SEED = (3, 5), 5                            # lesion-free feet drawn, down and across
LEVELS = [(16, 1.8, 11.6), (32, 2.6, 5.8), (64, 3.6, 2.9), (128, 5.2, 1.6)]      # the channels of each level of the U-Net, and the width and the height in mm of its blocks
CONVOLUTION_MM, LEVEL_MM = 4.4, 3.3                 # between the two blocks of a level, and between one level and the next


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
    return dict(lesion=lesion, capture=capture, warmed=warmed, change=own + of_foot, trimmed=trimmed, center=center, points=cell_points(trimmed, EXTERNAL_FIT_PIXEL_MM),
                cells=cells, planes=planes[0][0].numpy(), output=fold_alarm_map(nets, planes)[0], thresholds=thresholds['two_foot'])


def arrow(page, start, end):
    """An arrow between two points in mm from the figure's top left corner."""
    page.annotate('', end, xytext=start, arrowprops=dict(arrowstyle='-|>,head_width=0.12,head_length=0.24', color='black', lw=0.8, shrinkA=0, shrinkB=0))


def capture_tile(fig, case, left):
    """The camera's image around both feet with the outline of each; returns its right edge and the range of its colors."""
    capture, outlines = case['capture'], read_outlines('IAC', CAPTURE)
    feet = np.logical_or.reduce(list(outlines.values()))
    rows, cols = (np.flatnonzero(feet.any(axis))[[0, -1]] + [-7, 8] for axis in (1, 0))
    width = FOOT_MM * np.ptp(cols) / np.ptp(rows)
    ax = tile_at(fig, left, TOPS_MM[0], width, FOOT_MM)
    low, high = np.percentile(capture['temp'][feet], 0.5) - 1, np.percentile(case['warmed'][case['trimmed']], 99.8)
    shown = ax.imshow(capture['temp'], cmap=THERMAL, vmin=low, vmax=high, interpolation='bicubic')
    for outline in outlines.values():
        ax.contour(ndimage.gaussian_filter(outline.astype(float), 0.8), levels=[0.5], colors='white', linewidths=0.7)
    ax.set(xlim=cols - 0.5, ylim=rows[::-1] - 0.5)
    return left + width, shown.get_clim()


def planted_tiles(fig, case, left, scale):
    """The foot as the camera saw it, the lesion's warmth and the foot with it; returns their right edge."""
    points, extent = pixel_grid(case['warmed'].shape, case['capture']['pixel_mm'] / 10)
    for k, (image, limits) in enumerate(((case['warmed'] - case['change'], scale), (case['change'], (0, WARMING_C)), (case['warmed'], scale))):
        start = left + k * (TILE_MM + SIGN_MM)
        ax = tile_at(fig, start, TOPS_MM[0], TILE_MM, FOOT_MM)
        _, foot = thermogram(ax, image, case['trimmed'], points, extent, *limits, edge=k == 1)
        close_to_foot(ax, foot, extent)
        if k:
            text_at(fig, start - SIGN_MM / 2, TOPS_MM[0] + FOOT_MM / 2, '+='[k - 1], ha='center', va='center')
    lesion_ring(ax, (np.array(case['center'][::-1]) + 0.5) * case['capture']['pixel_mm'] / 10)
    return start + TILE_MM


def registered_tiles(fig, case, left, scale):
    """The atlas, and the foot and the other one as its affine map lays them on the atlas, a right foot mirrored; returns the edges of each."""
    pixel_mm, other, edges = case['capture']['pixel_mm'], outlined_feet(case['capture'])['other'], []
    for name, image, outline in (('Atlas', None, None), ('Foot', case['warmed'], case['trimmed']), ('Contralateral', other[0], trimmed_outline(*other, pixel_mm))):
        start = left + len(edges) * (TILE_MM + 0.4)
        ax, cm = tile_at(fig, start, TOPS_MM[0], TILE_MM, FOOT_MM), case['cells']['cm']
        if image is None:
            mean_sole(ax, cm, fc='none', ec='white', lw=0.9)
        else:
            points = cell_points(outline, EXTERNAL_FIT_PIXEL_MM)
            cm = np.linalg.norm(points[1], axis=1) / GRID * pixel_mm / 10
            on_atlas, extent = cells_grid(points, cm)
            crop_to_foot(ax, thermogram(ax, image, outline, on_atlas, extent, *scale)[1], extent)
            mean_sole(ax, cm, fc='none', ec='white', lw=0.7, ls=(0, (3, 1.5)))
        length, width = np.array(GRID) * cm
        ax.hlines(np.arange(0, GRID[0] + 1, LINES) * cm[0], 0, width, color='white', lw=0.35, alpha=0.8)
        ax.vlines(np.arange(0, GRID[1] + 1, LINES) * cm[1], 0, length, color='white', lw=0.35, alpha=0.8)
        half = 0.53 * length
        ax.set(xlim=(width / 2 - half * TILE_MM / FOOT_MM, width / 2 + half * TILE_MM / FOOT_MM), ylim=(length / 2 + half, length / 2 - half))
        last = name == 'Contralateral'      # at the figure's right edge, so its name ends there instead of centering under the tile
        text_at(fig, min(start + TILE_MM, TEXT_MM - 0.4) if last else start + TILE_MM / 2, TOPS_MM[0] + FOOT_MM + 3.6, name, ha='right' if last else 'center')
        edges.append((start, start + TILE_MM))
    return edges


def closed(foot):
    """A foot's cells with the narrow gaps between the toes."""
    return ndimage.binary_fill_holes(ndimage.binary_closing(np.pad(foot, 3), iterations=2))[3:-3, 3:-3] | foot


def map_tile(fig, left, top, height, cm, values, valid, low, high, cmap=THERMAL):
    """A map of the atlas of height, cell by cell, the few between the toes without a value as those beside them; returns its right edge."""
    width = height * GRID[1] * cm[1] / (GRID[0] * cm[0])
    step = GRID[0] // len(values)
    has_value, foot = (cells.reshape(len(values), step, -1, step).mean((1, 3)) >= 0.5 for cells in (valid, closed(valid)))
    tile_at(fig, left, top, width, height).imshow(np.where(foot, filled(values, has_value), low), cmap=cmap, vmin=low, vmax=high, interpolation='nearest', aspect='auto')
    return left + width


def inputs(fig, case, left):
    """The four maps that the model reads, the other foot's without the search at its toes, in the second row; returns the edges of each."""
    planes, cells, edges, right = case['planes'], case['cells'], [], left - 0.8
    other = cells['ref_temp'] - cells['ref_temp'][cells['ref_mask']].mean()
    for plane, valid, style, name in ((planes[P_MEAN], cells['mask'], OVER_MEAN, 'Mean'), (planes[P_SD], cells['mask'], dict(low=0, high=SPREAD_C), 'SD'),
                                      (planes[D], cells['mask'], OVER_MEAN, 'Foot'), (other, cells['ref_mask'], OVER_MEAN, 'Contralateral')):
        start = right + 0.8
        right = map_tile(fig, start, TOPS_MM[1], MAP_MM, cells['cm'], np.where(valid, plane, 0), valid, **style)
        edges.append((start, right))
        text_at(fig, (start + right) / 2, TOPS_MM[1] + MAP_MM + 3.6, name, ha='center')
    text_at(fig, (start + right) / 2, TOPS_MM[1] + MAP_MM + 7, 'if imaged', ha='center')
    return edges


def lesion_free_feet(fig):
    """Feet of INAOE's people on the atlas, as differences from their means, at the left of the second row; returns the block's right edge."""
    pairs, sizes = inaoe_pairs()
    cm, height = np.median(sizes, 0), (MAP_MM - 0.3 * (OTHERS[0] - 1)) / OTHERS[0]
    for k, foot in enumerate(np.random.default_rng(SEED).choice(len(pairs['temp']), OTHERS[0] * OTHERS[1], replace=False)):
        temp, mask = pairs['temp'][foot], pairs['mask'][foot] > 0
        width = height * GRID[1] * cm[1] / (GRID[0] * cm[0])
        right = map_tile(fig, k % OTHERS[1] * (width + 0.3), TOPS_MM[1] + k // OTHERS[1] * (height + 0.3), height, cm, np.where(mask, temp - temp[mask].mean(), 0), mask, **OVER_MEAN)
    return right


def u_net(page, left):
    """The model as the blocks of channels that its convolutions return, as high as their cells and as wide as their number in order; returns its right edge and
    the height at which it is entered and left."""
    x, y, centers, levels = left, TOPS_MM[1] + 2.6, [], [0, 1, 2, 3, 2, 1, 0]
    tops = y + np.cumsum([0, *(height + LEVEL_MM for _, _, height in LEVELS)])
    for k, level in enumerate(levels):
        channels, width, height = LEVELS[level]
        first = x if k == 0 else centers[-1][1]
        centers.append((first + width / 2 * (k == 0), first + width / 2 * (k == 0) + width + CONVOLUTION_MM))
        for center in centers[-1]:
            page.add_patch(Rectangle((center - width / 2, tops[level]), width, height, fc='#d9d9d9', ec='black', lw=0.6))
        arrow(page, (centers[-1][0] + width / 2, tops[level] + height / 2), (centers[-1][1] - width / 2, tops[level] + height / 2))
        page.text(np.mean(centers[-1]), tops[level] - 0.7, channels, ha='center')
        if 0 < k <= 3:
            arrow(page, (first, tops[level - 1] + LEVELS[level - 1][2]), (first, tops[level]))
        elif k > 3:
            arrow(page, (first, tops[level + 1]), (first, tops[level] + height))
    for level, (_, width, height) in enumerate(LEVELS[:3]):
        page.annotate('', (centers[6 - level][0] - width / 2, tops[level] + height / 2), xytext=(centers[level][1] + width / 2, tops[level] + height / 2),
                      arrowprops=dict(arrowstyle='-|>,head_width=0.12,head_length=0.24', color='#8c8c8c', lw=0.8, shrinkA=0, shrinkB=0))
    page.text((centers[0][1] + centers[6][0]) / 2, tops[0] + LEVELS[0][2] / 2 - 0.9, 'Skip connections', ha='center')
    return centers[-1][1] + LEVELS[0][1] / 2, tops[0] + LEVELS[0][2] / 2


def framework(out):
    case = drawn_case()
    cells, middle, height = case['cells'], TOPS_MM[0] + FOOT_MM / 2, TOPS_MM[1] + MAP_MM + 7.8
    fig = canvas(TEXT_MM, height)
    page = axes_at(fig, 0, 0, TEXT_MM, height)      # in mm, for the lines
    page.set(xlim=(0, TEXT_MM), ylim=(height, 0))
    page.set_axis_off()

    right, scale = capture_tile(fig, case, 0)
    lefts = {'a': 0, 'b': right + ARROW_MM}
    arrow(page, (right + 1.2, middle), (lefts['b'] - 1.2, middle))
    right = planted_tiles(fig, case, lefts['b'], scale)
    lefts['c'] = right + ARROW_MM
    arrow(page, (right + 1.2, middle), (lefts['c'] - 1.2, middle))
    registered = registered_tiles(fig, case, lefts['c'], scale)

    lefts['d'], of_others, through = 0, lesion_free_feet(fig), TOPS_MM[1] + MAP_MM / 2
    lefts['e'] = of_others + ARROW_MM
    arrow(page, (of_others + 1.2, through), (lefts['e'] - 1.2, through))
    edges = inputs(fig, case, lefts['e'])
    width = MAP_MM * GRID[1] * cells['cm'][1] / (GRID[0] * cells['cm'][0]) + 2
    lefts['f'], lefts['g'] = edges[-1][1] + ARROW_MM, TEXT_MM - width
    right, through = u_net(page, lefts['f'])
    arrow(page, (edges[-1][1] + 1.2, through), (lefts['f'] - 0.3, through))
    arrow(page, (right + 0.3, through), (lefts['g'] - 1.2, through))

    # the two feet on the atlas go down to the inputs, and past the model to the alarm as the rise of the whole foot, which joins the model's output
    pair, end, rise = [(left + right) / 2 for left, right in registered[1:3]], (edges[2][0] + edges[3][1]) / 2, (right + lefts['g']) / 2 - 0.5
    assert pair[0] < rise < pair[1]
    under, turn, over = TOPS_MM[0] + FOOT_MM + 5.2, TOPS_MM[0] + FOOT_MM + 8, TOPS_MM[1] - 0.9
    line = dict(color='black', lw=0.8, solid_capstyle='butt')
    page.plot(pair, [under] * 2, **line)
    page.plot([rise] * 2, [under, turn], **line)
    page.plot([end, rise], [turn] * 2, **line)
    page.plot([edges[2][0] + 1, edges[2][0] + 1, edges[3][1] - 1, edges[3][1] - 1], [TOPS_MM[1] - 0.2, over, over, TOPS_MM[1] - 0.2], **line)
    arrow(page, (end, turn), (end, over))
    arrow(page, (rise, turn), (rise, through - 0.2))
    page.text(rise - 1.2, turn + 1.3, 'Whole-foot\ncriterion', ha='right', va='top', linespacing=1.1)
    ax = tile_at(fig, lefts['g'], TOPS_MM[1], width, MAP_MM)
    points, extent = cells_grid(case['points'], cells['cm'])
    detector_tile(ax, 'two_foot', case['output'], case['thresholds'], cells, smooth_outline(case['trimmed'], points), extent)
    lesion_ring(ax, np.array(cell_xy(lesion_center(cells['zone']), cells['cm'])))
    for letter, name in NAMES.items():
        text_at(fig, lefts[letter], TOPS_MM[letter in 'defg'] - 1.4, f'({letter}) {name}')
    save(fig, out, 'fig2_framework')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    torch.set_num_threads(2)
    framework(parser.parse_args().out)
