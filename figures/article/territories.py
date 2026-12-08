"""Figure 8: the arterial territories of the sole, and where the model alarms with one foot on the lesion-free feet of the people with diabetes as they are and with the
posterior tibial artery's territories cooled, from results/territories.json. The territories are INAOE's cut of the sole, so the figure needs the
reported run's cells.

    uv run python -m figures.article.territories [--out <dir>]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.patches import Polygon

from comparison.performance.territories import RESULTS, lesion_free_feet
from data.layer.atlas import GRID
from data.sets.inaoe import ANGIOSOMES, REPORTED
from figures.feet import cell_xy, mean_sole
from figures.style import COLUMN_MM, MODEL, axes_at, canvas, letter_at, save, text_at

TOP_MM, SOLE_MM, LEFT_MM = 5, 40, (9, 41, 65)
COOLED = '#d0d0d0'
NAMES = (('MPA,\nLPA', False), ('MPA', False), ('LPA', True), ('MCA', False), ('LCA', True))      # each territory's name and whether it stands at the lateral side


def borders(feet, cm):
    """In cm from the toe tip and the medial edge, where half of the feet put the borders of INAOE's cut: the heel's front edge, the line
    along the front of the foot and the one along the heel, and the lower edge of what both plantar arteries feed."""
    share = {name: np.mean([foot['territories'][name] for foot in feet.values()], 0) for name in ANGIOSOMES}
    end = lambda along: np.flatnonzero(along > 0.5)[-1] + 1
    return dict(heel=end(share['LPA'][:, GRID[1] // 2]) * cm[0], plantar=end(share['MPA'][60]) * cm[1],
                calcaneal=end(share['MCA'][100]) * cm[1], both=end(share['LPA'][:, 8]) * cm[0])


def sole(fig, left, cm):
    """An axis in cm, toes up and the medial edge at the left, with the mean sole outline; returns the outline's patch."""
    length, width = GRID[0] * cm[0], GRID[1] * cm[1]
    ax = axes_at(fig, left, TOP_MM, SOLE_MM * width / length, SOLE_MM)
    patch = mean_sole(ax, cm, fc='none', ec='black', lw=0.8, zorder=3, clip_on=False)
    ax.set(xlim=(0, width), ylim=(length, 0))
    ax.set_axis_off()
    return ax, patch


def cooled(ax, border, cm):
    """The posterior tibial artery's territories, all but the lateral heel."""
    length, width = GRID[0] * cm[0], GRID[1] * cm[1]
    x, y = border['calcaneal'], border['heel']
    sole_patch = mean_sole(ax, cm, fc=COOLED, ec='none', zorder=0)
    sole_patch.set_clip_path(Polygon([(0, 0), (width, 0), (width, y), (x, y), (x, length), (0, length)], transform=ax.transData))


def territories_panel(fig, left, border, cm):
    ax, patch = sole(fig, left, cm)
    length, width = GRID[0] * cm[0], GRID[1] * cm[1]
    for x, y in (((border['plantar'],) * 2, (0, border['heel'])), ((0, border['plantar']), (border['both'],) * 2), ((0, width), (border['heel'],) * 2), ((border['calcaneal'],) * 2, (border['heel'], length))):
        ax.plot(x, y, color='black', lw=0.6)[0].set_clip_path(patch)
    edge = patch.get_xy()
    across = lambda y, inner, outer: (inner + outer(edge[abs(edge[:, 1] - y) < 2 * cm[0], 0])) / 2      # the middle between a border and the outline
    heel = border['heel'] + 0.4 * (length - border['heel'])
    places = ((across(0.6 * border['both'], border['plantar'], min), 0.6 * border['both']),
              (across((border['both'] + border['heel']) / 2, border['plantar'], min), (border['both'] + border['heel']) / 2),
              (across(0.45 * border['heel'], border['plantar'], max), 0.45 * border['heel']),
              (across(heel, border['calcaneal'], min), heel), (across(heel, border['calcaneal'], max), heel))
    columns = edge[:, 0].min() - 0.5, edge[:, 0].max() + 0.5      # the names stand in a column at each side, each with a line into its territory
    for (name, lateral), (x, y) in zip(NAMES, places):
        ax.plot([columns[lateral], x], [y, y], color='black', lw=0.5, clip_on=False)
        ax.text(columns[lateral] + (0.25 if lateral else -0.25), y, name, ha='left' if lateral else 'right', va='center', linespacing=1.05)


def alarms_panel(fig, left, border, cm, record, case, name):
    """The marks of the alarms on the feet in one state."""
    ax, _ = sole(fig, left, cm)
    if case != 'uncooled':
        cooled(ax, border, cm)
    for peaks in (record[case][kind] for kind in ('other_peaks', 'added_peaks')):
        ax.plot(*cell_xy(np.unravel_index(np.array(peaks, int), GRID), cm), ls='none', marker='o', ms=1.7, mew=0, color=MODEL, zorder=4, clip_on=False)
    text_at(fig, left + SOLE_MM * GRID[1] * cm[1] / (GRID[0] * cm[0]) / 2, TOP_MM + SOLE_MM + 3.8, name, ha='center')
    text_at(fig, left + SOLE_MM * GRID[1] * cm[1] / (GRID[0] * cm[0]) / 2, TOP_MM + SOLE_MM + 7.2, f'{100 * record[case]["people"]:.0f}% of people', ha='center')


def territories(out):
    feet = lesion_free_feet(REPORTED / 'test')
    cm = np.median([foot['cm'] for foot in feet.values()], 0)
    border, record = borders(feet, cm), json.loads(RESULTS.read_text())['one_foot']
    fig = canvas(COLUMN_MM, TOP_MM + SOLE_MM + 8.2)
    territories_panel(fig, LEFT_MM[0], border, cm)
    for left, case, name in zip(LEFT_MM[1:], ('uncooled', 'posterior_tibial'), ('As imaged', 'Cooled')):
        alarms_panel(fig, left, border, cm, record, case, name)
    for left, letter in zip((0, *LEFT_MM[1:]), 'abc'):
        letter_at(fig, left, TOP_MM - 1.4, letter)
    save(fig, out, 'fig8_territories')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    territories(parser.parse_args().out)
