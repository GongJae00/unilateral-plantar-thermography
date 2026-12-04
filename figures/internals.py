"""Figure 5: what the model reads and where it holds a lesion. Above, by condition, how far a lesion stands out from the foot's mean, the
skin around it and the other foot, and the share of the output that each input carries. In the middle, the lesion of Figure 4 with one
foot, what each level of the model holds for a lesion at every cell, and the output. Below, how the skin around a cell counts by its
distance, and how well each level tells a lesion of each condition from the largest outputs of lesion-free feet. From
results/references.json and internals.json, and the maps from the reported run's weights and lesions.

    uv run python -m figures.internals [--out <dir>]
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap

from alarm.net import alarm_map
from alarm.score import WEIGHTS, fold_nets
from comparison import criteria as C, references
from comparison.internals import LEVELS, RESULTS, TEMPERATURES, level_maps
from figures.example import BUILD, MARK, case_outcome, case_pixels, case_readings, operating_points, temperature_range, typical_case
from figures.feet import cell_xy, close_to_foot, credit_circle, outline_on_cells, smooth_map, thermogram_on_cells, under
from figures.style import FEET, GUIDE_TEXT, MM, MODEL, NAMES, OTHER, OTHER_READING, RULE, TEXT_MM, ZERO, axes_at, percent, save
from layer.cells import person_folds
from lesions.placement import lesion_center

REFERENCE_MARKS = {"foot's mean": dict(marker='o', mfc='white', mec=MODEL), 'skin around': dict(marker='o', mfc=MODEL, mec=MODEL),
                   'other foot': dict(marker='s', mfc='white', mec=RULE, zorder=3), 'skin around, both': dict(marker='D', mfc=RULE, mec=RULE)}
INPUT_COLORS = {'own foot': MODEL, 'other foot': RULE, 'lesion-free mean': '#9fb9d8', 'lesion-free SD': OTHER}
LEVEL_NAMES = [f'{rows} \N{MULTIPLICATION SIGN} {cols}' for rows, cols in [(128, 48), (64, 24), (32, 12), (16, 6), (32, 12), (64, 24), (128, 48)]]
# The conditions that leave the rest of the foot as it is in black and gray, those that warm the whole foot in blues.
LINES = dict(pre_ulcer=(MODEL, '-'), deep_injury=(MODEL, '--'), ulcer=('#808080', '-'), infection=(RULE, '-'), osteomyelitis=(RULE, '--'), charcot=('#9fb9d8', '-'))
HELD, HELD_SD = LinearSegmentedColormap.from_list('held', [(0, '#2c6fb0'), (1 / 3, '#f4f3ef'), (2 / 3, '#c8452a'), (1, '#7f1410')]), (-2, 4)      # zero at a third
HEIGHT_MM, LEFT_MM = 135, 11
ROWS_TOP_MM = 14                                         # the top of the panels with a row for each condition
FOOT_MM, FOOT_TOP_MM, FOOT_HEIGHT_MM = 13.4, 57, 32      # a foot panel's column, the row's top and its height
LEVELS_MM, BELOW_MM, PANEL_MM = 44, 97, 28               # the left edge of the levels' columns, the top and height of the panels below them


def spread(heights, gap):
    """Heights at least a gap apart, in the same order and around the same mean."""
    order = np.argsort(heights)
    apart = np.array(heights, float)
    for _ in range(100):
        for low, high in zip(order, order[1:]):
            short = gap - (apart[high] - apart[low])
            if short > 0:
                apart[low], apart[high] = apart[low] - short / 2, apart[high] + short / 2
    return apart


def named(fig, name, left, top):
    """A panel's letter and name, its baseline at a place in mm from the figure's top left corner."""
    fig.text(left / TEXT_MM, 1 - top / HEIGHT_MM, name, fontweight='bold', fontsize=plt.rcParams['axes.titlesize'], va='baseline')


def lesion_in_the_model(fig):
    """The row of feet: the thermogram, what each level holds for a lesion at every cell, and the output with its mark."""
    table = C.tables(BUILD)
    points = operating_points(table)
    lesion = typical_case(table, points)
    cells, planes, readings = case_readings(lesion)
    mark = case_outcome(readings['one_foot'], points['one_foot'], cells)['mark']
    planes, pixels = torch.tensor(planes['one_foot'])[None], case_pixels(lesion)
    levels = level_maps(BUILD, 'one_foot', lesion.foot, planes)
    output = alarm_map(fold_nets(WEIGHTS / 'one_foot', 'cpu')[0][person_folds()[lesion.foot]], planes)[0]
    output = (output - output[cells['mask']].mean()) / output[cells['mask']].std()

    cm, (rows, cols) = cells['cm'], cells['mask'].shape
    extent, foot = (0, cols * cm[1], rows * cm[0], 0), outline_on_cells(pixels['outlines']['target'], pixels['cells']['target'])
    center = cell_xy(lesion_center(cells['zone']), cm)
    thermogram = axes_at(fig, LEFT_MM + 2, FOOT_TOP_MM, FOOT_MM, FOOT_HEIGHT_MM)
    image, read = pixels['images']['target'], pixels['outlines']['target']
    low, high = temperature_range(pixels)     # as in Figure 4
    thermogram_on_cells(thermogram, image, read, pixels['cells']['target'], extent, cmap='inferno', vmin=low, vmax=high)
    panels = [axes_at(fig, LEVELS_MM + k * FOOT_MM, FOOT_TOP_MM, FOOT_MM, FOOT_HEIGHT_MM) for k in range(len(LEVELS) + 1)]
    for ax, values in zip(panels, [*levels.values(), output]):
        shown, _ = smooth_map(ax, values, cells['mask'], extent, foot, cmap=HELD, vmin=HELD_SD[0], vmax=HELD_SD[1])
    for ax in (thermogram, *panels):
        credit_circle(ax, center)
        close_to_foot(ax, foot, extent)
        ax.set_axis_off()
    panels[-1].plot(*cell_xy(mark, cm), **MARK)
    for ax, name in zip(panels, [*LEVEL_NAMES, 'output']):
        under(ax, name)
    for part, first, last in (('encoder', 0, 3), ('decoder', 4, 6)):
        left, right = ((LEVELS_MM + at * FOOT_MM) / TEXT_MM for at in (first + 0.05, last + 0.95))
        fig.add_artist(plt.Line2D([left, right], [1 - (FOOT_TOP_MM + 2.2) / HEIGHT_MM] * 2, color=MODEL, lw=0.5))
        fig.text((left + right) / 2, 1 - (FOOT_TOP_MM + 1.6) / HEIGHT_MM, part, ha='center', va='bottom', fontsize=plt.rcParams['legend.fontsize'])
    bar = fig.colorbar(shown, cax=axes_at(fig, LEVELS_MM + len(panels) * FOOT_MM + 3, FOOT_TOP_MM + 3, 1.8, FOOT_HEIGHT_MM - 8), extend='both', extendfrac=0.04)
    bar.set_ticks([-2, 0, 2, 4], labels=['\u22122', '0', '2', '4'])
    bar.set_label('Similarity to a lesion (SD)')


def response_panel(ax, record):
    """The output's gradient with respect to the foot's own temperature by distance from the cell that is read, as a share of its largest."""
    ax.axhline(0, color=ZERO, lw=0.8)
    for reading, style in (('one_foot', dict(lw=1.2)), ('two_foot', OTHER_READING)):
        rings = record[reading]['response']['gradient_by_distance_cm']
        middles, values = [sum(map(float, ring.split('-'))) / 2 for ring in rings], np.array(list(rings.values()))
        ax.plot(middles, values / values.max(), color=MODEL, label=FEET[reading].lower(), **style)
    ax.set(xlim=(0, 6), xticks=[0, 2, 4, 6], ylim=(-0.2, 1.05), yticks=[0, 0.5, 1], xlabel='Distance (cm)', ylabel='Influence on the output')
    ax.legend(loc='upper right', handlelength=1.4, handletextpad=0.5, borderaxespad=0)


def separation_panel(ax, record):
    """How well each level's features tell a condition's lesions from the largest outputs of lesion-free feet, under the level's foot."""
    middles = np.arange(len(LEVELS) + 1) + 0.5
    values = {condition: [record['separation'][condition][level] for level in [*LEVELS, 'output']] for condition in NAMES}
    for condition, (color, style) in LINES.items():
        ax.plot(middles, values[condition], color=color, ls=style, marker='o', ms=2.4, lw=1.0)
    ax.plot([0, middles[-1]], [0.5, 0.5], color=ZERO, lw=0.6)
    ax.text(0.06, 0.49, 'chance', color=GUIDE_TEXT, va='top', fontsize=plt.rcParams['legend.fontsize'])
    ax.set(xlim=(0, len(middles)), ylim=(0.38, 1), xlabel='Level of the model (cells)', ylabel='AUC')
    ax.set_xticks(middles, [*LEVEL_NAMES, 'output'])
    ends = spread([values[condition][-1] for condition in LINES], 0.09)
    for (condition, (color, _)), end in zip(LINES.items(), ends):
        name = NAMES[condition].replace(' inf', '\ninf')
        ax.annotate(name, (middles[-1], values[condition][-1]), xytext=(middles[-1] + 0.55, end), va='center', linespacing=1.0,
                    fontsize=plt.rcParams['legend.fontsize'], arrowprops=dict(arrowstyle='-', color=color, lw=0.4, shrinkA=0, shrinkB=2), annotation_clip=False)


def condition_rows(ax):
    """One row per condition from the top, named at the left."""
    y = np.arange(len(NAMES), 0, -1)
    ax.set_yticks(y, NAMES.values())
    ax.set_ylim(0.4, len(NAMES) + 0.6)
    return y


def references_panel(ax, record):
    """How far a lesion of each condition stands out from each reference, in SDs of the same difference on lesion-free feet."""
    y = condition_rows(ax)
    for row, condition in zip(y, NAMES):
        values = list(record[condition]['sds'].values())
        ax.plot([min(values), max(values)], [row, row], color=ZERO, lw=0.6, zorder=1)
    for reference, mark in REFERENCE_MARKS.items():
        ax.plot([record[condition]['sds'][reference] for condition in NAMES], y, ls='none', ms=3.6, mew=0.9, label=reference.replace("'", '’').replace('both', 'both feet'), **mark)
    ax.set(xlim=(0, 3), xticks=[0, 1, 2, 3], xlabel='Rise against the reference (SD)')


def shares_panel(ax, record):
    """The share of the output that each temperature input carries at the lesions of each condition."""
    y, left = condition_rows(ax), np.zeros(len(NAMES))
    for source in TEMPERATURES:
        share = np.array([record['input'][condition][source] for condition in NAMES])
        ax.barh(y, share, left=left, height=0.66, color=INPUT_COLORS[source], ec='white', lw=0.5, label=source)
        left += share
    ax.set(xlim=(0, 1), xticks=[0, 0.5, 1], xlabel='Share of the output (%)')
    percent(ax.xaxis)


def internals(out):
    record = json.loads(RESULTS.read_text())
    fig = plt.figure(figsize=(TEXT_MM * MM, HEIGHT_MM * MM))
    fig.set_layout_engine('none')
    standing_out, *inputs = [axes_at(fig, left, ROWS_TOP_MM, width, 24) for left, width in ((36, 50), (94, 36), (136, 36))]
    references_panel(standing_out, json.loads(references.RESULTS.read_text()))
    for ax, reading in zip(inputs, FEET):
        shares_panel(ax, record[reading])
        ax.set_yticklabels([])
    lesion_in_the_model(fig)
    response_panel(axes_at(fig, LEFT_MM, BELOW_MM, 21, PANEL_MM), record)
    separation_panel(axes_at(fig, LEVELS_MM, BELOW_MM, (len(LEVELS) + 1) * FOOT_MM, PANEL_MM), record['one_foot'])

    key = dict(loc='lower left', borderaxespad=0, columnspacing=1.0, handletextpad=0.5)
    standing_out.legend(bbox_to_anchor=(0, 1.02), ncol=2, handlelength=0.8, **key)
    inputs[0].legend(bbox_to_anchor=(0, 1.02), ncol=4, handlelength=1.0, **key)
    for name, left, top in [('(a) What a lesion stands out from', 36, 3), ('(b) Inputs, one foot', 94, 3), ('(c) Inputs, both feet', 136, 3),
                            ('(d) Foot', LEFT_MM - 8, FOOT_TOP_MM - 3), ('(e) What each level of the model holds for a lesion, with one foot', LEVELS_MM - 8, FOOT_TOP_MM - 3),
                            ('(f) Reach', LEFT_MM - 8, BELOW_MM - 3), ('(g) Lesions told from lesion-free feet, with one foot', LEVELS_MM - 8, BELOW_MM - 3)]:
        named(fig, name, left, top)
    save(fig, out, 'fig5_internals')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    internals(parser.parse_args().out)
