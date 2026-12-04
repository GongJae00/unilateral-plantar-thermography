"""Figure 2: the method from the thermogram to the alarm, on one capture of IAC-TecMed: the outlines, a planted lesion, the sole map, the
model's inputs, the model with feature maps of every level, and the alarm on one foot. The model's weights read the capture again, so the
figure needs the reported run and IAC-TecMed's thermograms.

    uv run python -m figures.framework [--out <dir>]
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from matplotlib.patches import Rectangle
from scipy import ndimage

from alarm.net import D, P_MEAN, P_SD, R, R_VALID, READINGS, fold_alarm_map, foot_planes, scored_region
from alarm.score import WEIGHTS, fold_nets
from comparison import criteria as C
from comparison.internals import block_outputs
from data.external import iac_capture, outlined_feet, read_outlines
from data.inaoe import N_FOLDS
from figures.example import BUILD, case_outcome, margin_map
from figures.feet import credit_circle, filled, image_map, outline_on_cells, smooth_outline
from figures.lesions import WARMING
from figures.style import INK, MODEL, TEXT_MM, axes_at, below, canvas, named, save, text_at, under
from layer.atlas import GRID, cell_points, cells_origin
from layer.cells import EXTERNAL_FIT_PIXEL_MM, trimmed_outline
from lesions import law
from lesions.build import RISE, SEEDS, planted_lesion, stored_cells
from lesions.placement import foot_frame

CAPTURE, ZONE = 'NRT001_T0', 'MTH3_4'
DEVIATION = dict(cmap='RdBu_r', vmin=-3, vmax=3)        # degC, a foot over its mean
SPREAD = dict(cmap='OrRd', vmin=0, vmax=1.8)            # degC, the SD of lesion-free feet
HEIGHT_MM, TOP_MM, FOOT_MM = 100.5, 6.5, 36.5                # the first row's top and the height of its feet
TOP_TWO_MM, MAP_MM = 61.5, 29                             # the same of the second row
NAMES_TWO_MM = TOP_TWO_MM + MAP_MM + 5.2                # the line over the names of its groups
SIGN_MM = 5                                             # between the feet of a sum
LEVEL_MM = [29, 20, 13.5, 9]                            # the height of a feature map of each level
INPUT_MM = 11.6                                         # from one input to the next
STACK, STACK_MM = 3, 1.1                                # feature maps drawn of a level, and how far each lies behind the one before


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
    planes, nets = {}, {}
    for reading, recipe in READINGS.items():
        nets[reading], populations = fold_nets(WEIGHTS / reading, 'cpu')
        planes[reading] = {fold: foot_planes(cells['temp'][None], cells['mask'][None], cells['ref_temp'], cells['ref_mask'], cells['cm'], populations[fold], recipe) for fold in range(N_FOLDS)}
    output = np.where(scored_region(cells['mask'], cells['ref_mask'], False), fold_alarm_map(nets['one_foot'], planes['one_foot'])[0], np.nan)
    net = nets['one_foot'][0][0][0]
    levels = [level[0].numpy() for level in block_outputs(net, planes['one_foot'][0])[0]]
    return dict(lesion=lesion, capture=capture, warmed=warmed, change=own + of_foot, trimmed=trimmed, center=center, points=cell_points(trimmed, EXTERNAL_FIT_PIXEL_MM),
                cells=cells, planes=planes['two_foot'][0][0].numpy(), output=output, levels=levels, thresholds=thresholds['one_foot'],
                iqr=np.subtract(*np.percentile(free.one_foot, [75, 25])))


def arrow(fig, points, **style):
    """A right-angled arrow through points in mm from the figure's top left corner."""
    ax = fig.axes[0]
    x, y = np.transpose(points)
    ax.plot(x[:-1], y[:-1], color=INK, lw=1.0, solid_capstyle='butt')
    ax.annotate('', points[-1], xytext=points[-2], arrowprops=dict(arrowstyle='-|>,head_width=0.16,head_length=0.32', color=INK, lw=1.0, shrinkA=0, shrinkB=0) | style)


def foot_axes(fig, left, top, height, shape_cm):
    """An axis in cm for an image of shape_cm (along, across) at a height, and its width."""
    width = height * shape_cm[1] / shape_cm[0]
    ax = axes_at(fig, left, top, width, height, frame=False)
    ax.set(xlim=(0, shape_cm[1]), ylim=(shape_cm[0], 0))
    return ax, width


def capture_panel(fig, case, left):
    """The frame around both feet with the outline of each; returns its width."""
    capture = case['capture']
    outlines = read_outlines('IAC', CAPTURE)
    feet = outlines['image_left'] | outlines['image_right']
    rows, cols = (np.flatnonzero(feet.any(axis))[[0, -1]] + [-6, 7] for axis in (1, 0))
    width = FOOT_MM * np.ptp(cols) / np.ptp(rows)
    ax = axes_at(fig, left, TOP_MM, width, FOOT_MM, frame=False)
    low, high = np.percentile(capture['temp'][feet], 1), np.percentile(case['warmed'][case['trimmed']], 99.8)
    ax.imshow(capture['temp'], cmap='inferno', vmin=low, vmax=high, interpolation='bicubic')
    for outline in outlines.values():
        ax.contour(outline, levels=[0.5], colors='white', linewidths=1.3)
    ax.set(xlim=cols - 0.5, ylim=rows[::-1] - 0.5)
    return width, (low, high)


def planted_panels(fig, case, left, scale):
    """The foot, the planted warming on its outline, and the foot with it; returns the panels' right edge."""
    cm, thermal = case['capture']['pixel_mm'] / 10, dict(cmap='inferno', vmin=scale[0], vmax=scale[1])
    rows, cols = (np.flatnonzero(case['trimmed'].any(axis))[[0, -1]] + [-2, 3] for axis in (1, 0))
    width = FOOT_MM * np.ptp(cols) / np.ptp(rows)
    for k, (image, style) in enumerate(((case['warmed'] - case['change'], thermal), (case['change'], WARMING), (case['warmed'], thermal))):
        ax = axes_at(fig, left + k * (width + SIGN_MM), TOP_MM, width, FOOT_MM, frame=False)
        image_map(ax, image, case['trimmed'], cm, **style)
        ax.set(xlim=cols * cm, ylim=rows[::-1] * cm)
        if k:
            text_at(fig, left + k * (width + SIGN_MM) - SIGN_MM / 2, TOP_MM + FOOT_MM / 2, '+='[k - 1], ha='center', va='center', fontweight='bold', fontsize=11)
    credit_circle(ax, (np.array(case['center'][::-1]) + 0.5) * cm)
    return left + 3 * width + 2 * SIGN_MM


def sole_map_panels(fig, case, left, scale):
    """The cells fitted to the foot, every eighth line of them, and the foot's and the other foot's sole map; returns the maps' places."""
    cm, (origin, basis) = case['capture']['pixel_mm'] / 10, (cells_origin(case['points']), case['points'][1])
    rows, cols = (np.flatnonzero(case['trimmed'].any(axis))[[0, -1]] + [-2, 3] for axis in (1, 0))
    width = FOOT_MM * np.ptp(cols) / np.ptp(rows)
    ax = axes_at(fig, left, TOP_MM, width, FOOT_MM, frame=False)
    style = dict(cmap='inferno', vmin=scale[0], vmax=scale[1])
    image_map(ax, case['warmed'], case['trimmed'], cm, **style)
    span = np.linspace(0, 1, 400)
    for lines, at in ((GRID[0] // 8, lambda u: np.stack([0 * span + u, span], 1)), (GRID[1] // 8, lambda v: np.stack([span, 0 * span + v], 1))):
        for k in range(lines + 1):
            points = origin + at(k / lines) @ basis
            on_foot = smooth_outline(case['trimmed'], points)
            ax.plot(np.where(on_foot, (points[:, 1] + 0.5) * cm, np.nan), (points[:, 0] + 0.5) * cm, color='white', lw=0.6)
    ax.set(xlim=cols * cm, ylim=rows[::-1] * cm)
    places, cells = [], case['cells']
    for k, (temp, mask) in enumerate(((cells['temp'], cells['mask']), (cells['ref_temp'], cells['ref_mask']))):
        start = left + width + 8 + k * 16
        ax, map_width = foot_axes(fig, start, TOP_MM, FOOT_MM, np.array(GRID) * cells['cm'])
        cells_image(ax, temp, mask, **style)
        frame(ax, dashed=k == 1)
        places.append((start, map_width))
    return width, places


def cells_image(ax, values, valid, **style):
    """The sole map's cells, the few between the toes without a value as those beside them."""
    ax.imshow(np.where(ndimage.binary_fill_holes(valid), filled(values, valid), np.nan), extent=(*ax.get_xlim(), *ax.get_ylim()), interpolation='nearest', **style)


def frame(ax, dashed=False):
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fc='none', ec=INK, lw=0.8, ls=(0, (3, 2)) if dashed else '-', clip_on=False))


def input_panels(fig, case, left):
    """The four maps that the model reads, the other foot's only where it is imaged; returns their right edge."""
    planes, cells = case['planes'], case['cells']
    for k, (plane, valid, style, name) in enumerate(((D, cells['mask'], DEVIATION, 'foot'), (R, planes[R_VALID] > 0, DEVIATION, 'other\nfoot'), (P_MEAN, cells['mask'], DEVIATION, 'mean'),
                                                     (P_SD, cells['mask'], SPREAD, 'SD'))):
        ax, width = foot_axes(fig, left + k * INPUT_MM, TOP_TWO_MM, MAP_MM, np.array(GRID) * cells['cm'])
        cells_image(ax, planes[plane], valid, **style)
        frame(ax, dashed=name.startswith('other'))
        below(fig, left + k * INPUT_MM + width / 2, TOP_TWO_MM + MAP_MM, name)
    under(fig, 'lesion-free feet', left + 2 * INPUT_MM, left + 3 * INPUT_MM + width, NAMES_TWO_MM)
    return left + 3 * INPUT_MM + width


def lesion_channels(level, zone, mask, count=STACK):
    """The count channels of a level whose values at the lesion lie farthest from the rest of the foot's, in its SDs, the farthest last."""
    step = GRID[0] // level.shape[1]
    within = lambda cells: cells.reshape(level.shape[1], step, level.shape[2], step).mean((1, 3)) >= 0.5
    at, rest = within(zone & mask) if within(zone & mask).any() else zone.reshape(level.shape[1], step, level.shape[2], step).any((1, 3)), within(mask & ~zone)
    apart = abs(level[:, at].mean(1) - level[:, rest].mean(1)) / (level[:, rest].std(1) + 1e-3)
    return np.argsort(apart)[-count:], ndimage.binary_fill_holes(within(mask))


def model_panels(fig, case, left):
    """The model's blocks from left to right, each as a stack of its feature maps on its own cells, with the number of its channels; returns the
    right edge."""
    cells, shape = case['cells'], np.array(GRID) * case['cells']['cm']
    middle, x, blocks = TOP_TWO_MM + MAP_MM / 2, left, []
    for k, level in enumerate(case['levels']):
        height = LEVEL_MM[min(k, 6 - k)]
        width = height * shape[1] / shape[0]
        channels, foot = lesion_channels(level, cells['zone'], cells['mask'])
        for depth, channel in enumerate(channels):
            behind = (STACK - 1 - depth) * STACK_MM
            ax = axes_at(fig, x + behind, middle - height / 2 - behind, width, height, frame=False)
            values = level[channel]
            low, high = np.percentile(values[foot], [2, 98])
            ax.imshow(np.where(foot, values, np.nan), cmap='viridis', vmin=low, vmax=high, interpolation='nearest', aspect='auto')
            ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fc='white', ec=INK, lw=0.7, zorder=-1, clip_on=False))
            frame(ax)
        below(fig, x + width / 2, TOP_TWO_MM + MAP_MM, str(len(level)))
        blocks.append((x, width, height))
        x += width + (STACK - 1) * STACK_MM + 2.2
    for k in range(3):
        (start, width, height), (end, end_width, _) = blocks[k], blocks[6 - k]
        top, behind = middle - height / 2 - (STACK - 1) * STACK_MM, (STACK - 1) * STACK_MM / 2
        arrow(fig, [(start + width / 2 + behind * 2, top - 0.3), (start + width / 2 + behind * 2, top - 2.3), (end + end_width / 2 + behind * 2, top - 2.3), (end + end_width / 2 + behind * 2, top - 0.3)])
    for name, first, last in (('encoder channels', 0, 3), ('decoder channels', 4, 6)):
        under(fig, name, blocks[first][0], blocks[last][0] + blocks[last][1], NAMES_TWO_MM)
    return blocks[-1][0] + blocks[-1][1] + (STACK - 1) * STACK_MM


def alarm_panels(fig, case, left):
    """The output with its threshold's contour and its mark, and the two values that are held against a threshold each."""
    cells, (threshold, whole) = case['cells'], (case['thresholds'][name] for name in ('one_foot', 'one_foot_whole_c'))
    ax, width = foot_axes(fig, left, TOP_TWO_MM, MAP_MM, np.array(GRID) * cells['cm'])
    margin_map(ax, case_outcome(case['output'], (threshold, case['iqr']), cells), cells, outline_on_cells(case['trimmed'], case['points']), credit=False)
    ax.set(xlim=(-0.3, GRID[1] * cells['cm'][1] + 0.3), ylim=(GRID[0] * cells['cm'][0] + 0.3, -0.3))
    below(fig, left + width / 2, TOP_TWO_MM + MAP_MM, 'output')
    for k, (name, value, limit, ticks, unit) in enumerate((('spot', np.nanmax(case['output']), threshold, [0, 4, 8], 'SD'), ('whole\nfoot', case['lesion'].one_foot_whole_c, whole, [0, 2, 4], '°C'))):
        x = left + width + 6.5 + k * 10.5
        ax = axes_at(fig, x, TOP_TWO_MM + 1.5, 3.4, MAP_MM - 1.5)
        ax.axhspan(limit, 1e3, color='#f3c9b8', lw=0)
        ax.axhline(limit, color=MODEL, lw=1.6)
        ax.plot(0.5, value, 'o', ms=6.5, mfc=INK if value >= limit else 'white', mec=INK, mew=1.1, clip_on=False, zorder=5)
        step = ticks[1]
        ax.set(xlim=(0, 1), ylim=(-0.5 * step, 2.75 * step), xticks=[], yticks=ticks)
        ax.tick_params(length=2, pad=1.5)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(True)
        text_at(fig, x + 1.7, TOP_TWO_MM - 0.3, unit, ha='center')
        below(fig, x + 1.7, TOP_TWO_MM + MAP_MM, name)


def framework(out):
    case = drawn_case()
    fig = canvas(TEXT_MM, HEIGHT_MM)
    page = axes_at(fig, 0, 0, TEXT_MM, HEIGHT_MM, frame=False)      # in mm, for the arrows
    page.set(xlim=(0, TEXT_MM), ylim=(HEIGHT_MM, 0))
    middle, middle_two = TOP_MM + FOOT_MM / 2, TOP_TWO_MM + MAP_MM / 2
    capture_width, scale = capture_panel(fig, case, 0.5)
    planted_left = capture_width + 10.5
    planted_right = planted_panels(fig, case, planted_left, scale)
    map_left = planted_right + 10
    grid_width, maps = sole_map_panels(fig, case, map_left, scale)
    inputs_right = input_panels(fig, case, 0.5)
    model_left = inputs_right + 7
    model_right = model_panels(fig, case, model_left)
    alarm_left = model_right + 7
    alarm_panels(fig, case, alarm_left)
    for start, end, y in ((capture_width + 2, planted_left - 1.5, middle), (planted_right + 1.5, map_left - 1.5, middle), (map_left + grid_width + 1, maps[0][0] - 1, middle),
                          (inputs_right + 1.2, model_left - 1.2, middle_two), (model_right + 1.2, alarm_left - 1.2, middle_two)):
        arrow(fig, [(start, y), (end, y)])
    between, turn = (maps[0][0] + maps[1][0] + maps[1][1]) / 2, TOP_MM + FOOT_MM + 6
    foot, other = (0.5 + (k + 0.47) * INPUT_MM for k in range(2))       # the feet among the inputs
    arrow(fig, [(between, turn - 1.2), (between, turn), (other, turn), (other, TOP_TWO_MM - 0.7)])
    arrow(fig, [(other, TOP_TWO_MM - 3.8), (foot, TOP_TWO_MM - 3.8), (foot, TOP_TWO_MM - 0.7)])
    for left, top, letter, name in ((0.5, 3.5, 'a', 'Outlines'), (planted_left, 3.5, 'b', 'Planted lesion'), (map_left, 3.5, 'c', 'Sole map'), (0.5, TOP_TWO_MM - 6.5, 'd', 'Inputs'),
                                    (model_left, TOP_TWO_MM - 6.5, 'e', 'U-Net'), (alarm_left, TOP_TWO_MM - 6.5, 'f', 'Alarm')):
        named(fig, left, top, letter, name)
    for (left, width), name in zip(maps, ('foot', 'other foot')):
        below(fig, left + width / 2, TOP_MM + FOOT_MM, name)
    save(fig, out, 'fig2_framework')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    torch.set_num_threads(2)
    framework(parser.parse_args().out)
