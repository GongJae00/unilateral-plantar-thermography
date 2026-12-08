"""Figure 7: inside the model, with one foot: what each level holds for a lesion on one foot, how well each level tells the lesions of every condition from
lesion-free feet, and how the output at a point answers to warmer skin around it. From results/internals.json, and the maps from the reported
run's weights and lesions.

    uv run python -m figures.article.internals [--out <dir>]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

from alarm.net import alarm_map
from comparison import criteria as C
from comparison.interpretability.internals import LEVELS, RESULTS, level_maps
from figures.article.example import BUILD, case_cells, case_planes, example_lesion, thermogram_tile
from figures.feet import close_to_foot, computed
from figures.style import MM, NAMES, TEXT_MM, axes_at, canvas, color_bar, letter_at, save, text_at, tile_at

CHANNELS = ['16', '32', '64', '128', '64', '32', '16']      # of LEVELS
HALVES = {'Encoder channels': (0, 4), 'Decoder channels': (4, 7)}      # the first level and the one after the last
STYLES = dict(zip(NAMES, [dict(marker=marker, color=color, mfc=color, mec=color) for color in ('black', '#8c8c8c') for marker in 'o^D']))      # the conditions that warm one spot in black, the whole foot in gray
SIMILARITY = dict(low=-1, high=4)                           # SDs over the foot
LIMITS = dict(low=-5, high=5)                               # degC over the foot's mean, the thermogram's, as in every figure
TOP_MM, TILE_MM, GAP_MM = 8, (17.2, 29.5), 0.3
KINDS = {(2.6, 0.95): 'Localized elevation', (6, 0.765): 'Diffuse elevation'}      # the conditions above and below, named where the plot is free
CURVES_MM = dict(top=45.5, height=31, separation=(12, 72), response=(136, 34))      # the left edge and the width of each panel


def halves(fig, left, pitch, top, below, indent=1):
    """The encoder and the decoder named over or under their levels, the first level's left edge and their pitch given, and how far the first line starts from there."""
    width_mm, height_mm = fig.get_size_inches() / MM
    for name, (first, after) in HALVES.items():
        start, end = left + first * pitch + (1 if first else indent), left + after * pitch - 1
        fig.add_artist(Line2D([start / width_mm, end / width_mm], [1 - top / height_mm] * 2, color='black', lw=0.5))
        text_at(fig, (start + end) / 2, top + (3.2 if below else -0.8), name, ha='center')


def level_tiles(fig):
    """What each level holds for a lesion at every cell of one foot, by the classifier of separation_panel, and the output, in SDs over the foot."""
    lesion = example_lesion(C.tables(BUILD))
    cells = case_cells(lesion)
    planes, nets = case_planes(lesion, cells)
    output = alarm_map(nets, planes)[0]
    maps = [*level_maps(BUILD, 'one_foot', lesion.foot, planes).values(), (output - output[cells['mask']].mean()) / output[cells['mask']].std()]
    tiles = [tile_at(fig, k * (TILE_MM[0] + GAP_MM), TOP_MM, *TILE_MM) for k in range(len(maps) + 1)]
    _, foot, extent = thermogram_tile(tiles[0], lesion, cells, LIMITS)
    for ax, values in zip(tiles[1:], maps):
        shown = computed(ax, np.where(cells['mask'], values, np.nan), foot, extent, SIMILARITY['high'], low=SIMILARITY['low'])
        close_to_foot(ax, foot, extent)
    for k, name in enumerate(['Thermogram', *CHANNELS, 'Output']):
        text_at(fig, k * (TILE_MM[0] + GAP_MM) + TILE_MM[0] / 2, TOP_MM - 1.2, name, ha='center')
    halves(fig, TILE_MM[0] + GAP_MM, TILE_MM[0] + GAP_MM, TOP_MM - 4.2, below=False)
    color_bar(fig, shown, len(tiles) * (TILE_MM[0] + GAP_MM) + 1, TOP_MM, TILE_MM[1], [0, 2, 4], 'SD')


def response_panel(fig, record):
    """The change of the output at a point when all the skin at a distance from it is 1 degC warmer."""
    rings = [[float(end) for end in ring.split('-')] for ring in record['response']['change_by_distance_cm']]
    ax = axes_at(fig, CURVES_MM['response'][0], CURVES_MM['top'], CURVES_MM['response'][1], CURVES_MM['height'])
    ax.axhline(0, color='black', lw=0.5)
    ax.plot(np.mean(rings, 1), list(record['response']['change_by_distance_cm'].values()), color='black', marker='o')
    ax.set(xlim=(0, 10), xticks=range(0, 11, 2), ylim=(-0.16, 0.34), yticks=[-0.1, 0, 0.1, 0.2, 0.3], xlabel='Distance to the warmer skin (cm)', ylabel='Estimate change (SD)')


def separation_panel(fig, record):
    """The AUC by stage of the model and condition."""
    (left, width), top, height = CURVES_MM['separation'], CURVES_MM['top'], CURVES_MM['height']
    ax, stages = axes_at(fig, left, top, width, height), ['place', *LEVELS, 'output']
    for shift, (condition, style) in zip(np.linspace(-0.15, 0.15, len(STYLES)), STYLES.items()):      # each condition a little apart, so that equal values do not hide each other
        values, at = [record['separation'][condition][stage] for stage in stages], np.arange(len(stages)) + 0.5 + shift
        ax.plot(at[1:-1], values[1:-1], label=NAMES[condition], **style)      # the levels follow on each other, the location and the output stand by themselves
        ax.plot(at[[0, -1]], [values[0], values[-1]], **style | dict(ls='none'))
    for (x, y), warmed in KINDS.items():
        ax.text(x, y, warmed, ha='center', va='center')
    ax.axhline(0.5, color='black', lw=0.5, zorder=0)
    ax.text(len(stages) / 2, 0.505, 'Chance', ha='center', va='bottom')
    ax.set(xlim=(0, len(stages)), ylim=(0.4, 1), yticks=[0.4, 0.6, 0.8, 1], ylabel='AUC')
    ax.set_xticks(np.arange(len(stages)) + 0.5, ['Location', *CHANNELS, 'Output'])
    ax.tick_params(axis='x', pad=4.5)
    ax.legend(loc='center left', bbox_to_anchor=(1.035, 0.5), borderaxespad=0, labelspacing=0.6, handlelength=2.6)
    halves(fig, left + width / len(stages), width / len(stages), top + height + 5.2, below=True)


def internals(out):
    record = json.loads(RESULTS.read_text())['one_foot']
    fig = canvas(TEXT_MM, CURVES_MM['top'] + CURVES_MM['height'] + 9.4)
    level_tiles(fig)
    separation_panel(fig, record)
    response_panel(fig, record)
    for left, top, letter in ((0, TOP_MM - 5, 'a'), (0, CURVES_MM['top'] - 1.5, 'b'), (CURVES_MM['response'][0] - 12.5, CURVES_MM['top'] - 1.5, 'c')):
        letter_at(fig, left, top, letter)
    save(fig, out, 'fig7_internals')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    internals(parser.parse_args().out)
