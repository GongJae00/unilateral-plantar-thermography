"""Figure 6: inside the model, with one foot: how the skin around a point changes the output there, what each level holds for the lesion of the
framework's kind on one foot, and how well each level tells the lesions of every condition from lesion-free feet. From results/internals.json,
and the maps from the reported run's weights and lesions.

    uv run python -m figures.internals [--out <dir>]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.legend import Legend
from scipy import ndimage

from alarm.net import alarm_map
from alarm.score import WEIGHTS, fold_nets
from comparison import criteria as C
from comparison.internals import LEVELS, MAP_CM, RESULTS, level_maps
from figures.example import ALARMED, BUILD, case_outcome, case_pixels, case_readings, operating_points, typical_case
from figures.feet import cell_xy, close_to_foot, credit_circle, outline_on_cells, smooth_map
from figures.style import GUIDE, NAMES, SPOT_COLOR, TEXT_MM, WHOLE_COLOR, axes_at, canvas, color_bar, named, save, text_at, under
from layer.cells import person_folds
from lesions.placement import lesion_center

HELD = dict(cmap=LinearSegmentedColormap.from_list('held', [(0, '#2f6ea8'), (1 / 3, '#f7f5f1'), (2 / 3, '#d9532c'), (1, '#6d1420')]), vmin=-2, vmax=4)      # zero at a third
STAGES = ['place', '16', '32', '64', '128', '64', '32', '16', 'output']      # the place alone, the channels of each level, the output
SPOT, WHOLE = ['pre_ulcer', 'deep_injury', 'ulcer'], ['infection', 'osteomyelitis', 'charcot']
STYLES = dict(zip([*SPOT, *WHOLE], [('-', 'o'), ('--', '^'), (':', 's')] * 2))
HEIGHT_MM = 91
AROUND_MM = (12, 6, 29)                     # the map's left edge, top and side
FEET_MM, FOOT_MM = (60, 6, 29), 12.9        # the first foot's left edge, the top and the height of the row of feet, and from one foot to the next
CURVES_MM = (12, 53, 110, 27)               # the left edge, top, width and height of the curves


def around_panel(fig, record):
    """The change of the output at a point when 1 cm2 of the skin at a place around it is 1 degC warmer."""
    change = np.array([[float(value) for value in row.split()] for row in record['response']['change_per_cm2']])
    change, limit = ndimage.gaussian_filter(change, 0.7), 0.1
    left, top, side = AROUND_MM
    ax = axes_at(fig, left, top, side, side)
    shown = ax.imshow(change, extent=(MAP_CM[0], MAP_CM[-1], MAP_CM[-1], MAP_CM[0]), cmap='RdBu_r', vmin=-limit, vmax=limit, interpolation='bicubic')
    ax.plot(0, 0, '+', color='white', ms=7, mew=1.4)
    credit_circle(ax, (0, 0))
    ax.xaxis.labelpad, ax.yaxis.labelpad = 1, 0
    ax.set(xticks=[-5, 0, 5], xlabel='Toward little toe (cm)', ylabel='Toward toes (cm)')
    ax.set_yticks([-5, 0, 5], ['5', '0', '\N{MINUS SIGN}5'])
    for edge in ('top', 'right'):
        ax.spines[edge].set_visible(True)
    color_bar(fig, shown, left + side + 2, top + 6, side - 10, [-0.1, 0, 0.1], 'SD')


def feet_panels(fig):
    """What each level holds for a lesion at every cell of the case's foot, and the output with its mark."""
    table = C.tables(BUILD)
    points = operating_points(table)
    lesion = typical_case(table, points)
    cells, planes, readings = case_readings(lesion)
    mark = case_outcome(readings['one_foot'], points['one_foot'], cells)['mark']
    planes, pixels = torch.tensor(planes['one_foot'])[None], case_pixels(lesion)
    output = alarm_map(fold_nets(WEIGHTS / 'one_foot', 'cpu')[0][person_folds()[lesion.foot]], planes)[0]
    maps = [*level_maps(BUILD, 'one_foot', lesion.foot, planes).values(), (output - output[cells['mask']].mean()) / output[cells['mask']].std()]
    cm, (rows, cols) = cells['cm'], cells['mask'].shape
    extent, foot = (0, cols * cm[1], rows * cm[0], 0), outline_on_cells(pixels['outlines']['target'], pixels['cells']['target'])
    left, top, height = FEET_MM
    for k, values in enumerate(maps, 1):
        ax = axes_at(fig, left + (k - 1) * FOOT_MM, top, FOOT_MM, height, frame=False)
        shown, _ = smooth_map(ax, values, cells['mask'], extent, foot, **HELD)
        credit_circle(ax, cell_xy(lesion_center(cells['zone']), cm))
        close_to_foot(ax, foot, extent)
        text_at(fig, left + (k - 0.5) * FOOT_MM, top + height + 3.9, STAGES[k], ha='center')
    halves(fig, left - FOOT_MM, FOOT_MM, top + height + 5.4)
    ax.plot(*cell_xy(mark, cm), **ALARMED)
    color_bar(fig, shown, left + len(maps) * FOOT_MM + 0.5, top + 6, height - 10, [-2, 0, 2, 4], 'SD')


def halves(fig, left, pitch, top):
    """The encoder and the decoder named under their levels, the stages a pitch apart from a left edge."""
    for name, first, last in (('encoder channels', 1, 4), ('decoder channels', 5, 7)):
        under(fig, name, left + first * pitch + 1.5, left + (last + 1) * pitch - 1.5, top)


def separation_panel(fig, record):
    """The AUC by stage of the model and condition, and beside it the conditions in two groups."""
    (left, top, width, height), at = CURVES_MM, np.arange(len(STAGES)) + 0.5
    ax = axes_at(fig, left, top, width, height)
    for k, (name, group, color) in enumerate((('Warm a spot', SPOT, SPOT_COLOR), ('Warm the whole foot', WHOLE, WHOLE_COLOR))):
        lines = []
        for condition in group:
            line, marker = STYLES[condition]
            lines += ax.plot(at, [record['separation'][condition][stage] for stage in ('place', *LEVELS, 'output')], color=color, ls=line, marker=marker, lw=1.6, ms=4.2,
                             mfc='white' if marker == 's' else color, label=NAMES[condition])
        text_at(fig, left + width + 4, top + 1 + 18 * k, name, color=color, fontweight='bold')
        fig.add_artist(Legend(fig, lines, [NAMES[condition] for condition in group], loc='upper left', bbox_to_anchor=((left + width + 4) / TEXT_MM, 1 - (top + 2.8 + 18 * k) / HEIGHT_MM),
                              bbox_transform=fig.transFigure, borderaxespad=0, borderpad=0, handlelength=2.4, labelspacing=0.3))
    ax.axhline(0.5, color=GUIDE, lw=0.9, zorder=0)
    ax.set(xlim=(0, len(STAGES)), ylim=(0.36, 1), yticks=[0.4, 0.6, 0.8, 1], ylabel='AUC')
    ax.set_xticks(at, STAGES)
    halves(fig, left, width / len(STAGES), top + height + 5.5)


def internals(out):
    record = json.loads(RESULTS.read_text())['one_foot']
    fig = canvas(TEXT_MM, HEIGHT_MM)
    around_panel(fig, record)
    feet_panels(fig)
    separation_panel(fig, record)
    for left, top, letter, name in ((0.5, 3.5, 'a', 'Effect of warmer skin'), (FEET_MM[0] - 4, 3.5, 'b', 'Similarity to a lesion'), (0.5, CURVES_MM[1] - 3, 'c', 'Separation from lesion-free feet')):
        named(fig, left, top, letter, name)
    save(fig, out, 'fig6_internals')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    internals(parser.parse_args().out)
