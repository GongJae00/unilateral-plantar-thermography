"""Figure 8: the arterial territories of the sole, a lesion-free foot as it is and with the posterior tibial artery's territories cooled, and where
the model alarms with one foot on all lesion-free feet in either state, from results/territories.json. The territories are INAOE's cut of the
sole, so the figure needs the reported run's cells.

    uv run python -m figures.territories [--out <dir>]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.patches import Rectangle
from scipy import ndimage

from alarm.score import WEIGHTS, fold_nets
from comparison.territories import CASES, RESULTS, cooling, largest_outputs, lesion_free_feet
from data.inaoe import ANGIOSOMES, MM_PER_CSV_PIXEL, REPORTED, load_foot
from figures.example import ALARMED
from figures.feet import PAD, UPSAMPLE, cell_xy, close_to_foot, draw_outline, filled, label, mean_sole, outline_on_cells, padded
from figures.style import INK, MODEL, TEXT_MM, axes_at, below, canvas, color_bar, named, save
from layer.atlas import GRID
from layer.cells import INAOE_FIT_PIXEL_MM, cell_points, inaoe_pairs, trimmed_outline

READING, SHOWN = 'one_foot', ('DM057_F', 'L')
HEIGHT_MM, TOP_MM, SOLE_MM = 59, 7, 43
LEFT_MM = dict(territories=19, feet=63, uncooled=124, posterior_tibial=151)
POSTERIOR_TIBIAL, PERONEAL = ['#c3c8cd', '#a3aab2', '#d9dcdf', '#e9ebed'], '#e7a46c'      # shades of one artery's branches and the other artery
OTHER_PEAK = dict(marker='o', ls='none', ms=3.2, mfc='white', mec=INK, mew=0.7)
ADDED_PEAK = dict(marker='o', ls='none', ms=2.9, mfc=MODEL, mec='white', mew=0.4)
LABELS = {'both plantar': (31, 12, 'left'), 'medial\nplantar': (58, 9, 'left'), 'medial\ncalcaneal': (103, 14, 'left'), 'lateral\nplantar': (50, 36, 'right'),
          'lateral\ncalcaneal': (103, 33, 'right')}    # the cell that each territory's line ends on, and the side of its name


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
    ax = axes_at(fig, left, TOP_MM, SOLE_MM * width / length, SOLE_MM, frame=False)
    patch = mean_sole(ax, cm, fc='none', ec=INK, lw=1.1, zorder=3, clip_on=False)
    ax.set(xlim=(0, width), ylim=(length, 0))
    return ax, patch


def territories_panel(ax, patch, border, cm):
    """The branches of the posterior tibial artery in shades of one color, the peroneal artery's in another."""
    length, width = GRID[0] * cm[0], GRID[1] * cm[1]
    both, medial, lateral, calcaneal = POSTERIOR_TIBIAL
    for (left, right, top, bottom), color in (((0, border['plantar'], 0, border['both']), both), ((0, border['plantar'], border['both'], border['heel']), medial),
                                              ((border['plantar'], width, 0, border['heel']), lateral), ((0, border['calcaneal'], border['heel'], length), calcaneal),
                                              ((border['calcaneal'], width, border['heel'], length), PERONEAL)):
        ax.add_patch(Rectangle((left, top), right - left, bottom - top, fc=color, ec='white', lw=1.2)).set_clip_path(patch)
    for name, (row, col, side) in LABELS.items():
        label(ax, name, cell_xy((row, col), cm), (width + 0.5 if side == 'right' else -0.5, (row + 0.5) * cm[0]))


def feet_panels(fig, feet, left):
    """One person's foot on the sole map as it is and cooled, with the model's mark on the cooled one, and the lateral heel on both."""
    sides = inaoe_pairs()[0]['side']
    number, foot = next((number, foot) for number, foot in feet.items() if (foot['person'], sides[number]) == SHOWN)
    image, _ = load_foot(*SHOWN)
    outline = trimmed_outline(image, image > 0, MM_PER_CSV_PIXEL)
    inside = outline_on_cells(outline, cell_points(outline, INAOE_FIT_PIXEL_MM))
    temp, mask, cm = foot['temp'], foot['mask'], foot['cm']
    extent, level, width = (0, GRID[1] * cm[1], GRID[0] * cm[0], 0), temp[mask].mean(), 21
    changes = {of: cooling(feet[of], CASES['posterior_tibial']) for of in (number, foot['other'])}
    mark = np.unravel_index(largest_outputs({number: foot}, changes, READING, fold_nets(WEIGHTS / READING, 'cpu')).cell[0], GRID)
    heel = [np.flatnonzero(foot['territories']['LCA'].any(axis))[0] for axis in (1, 0)]      # its first row and column
    u, v = np.indices(inside.shape) / UPSAMPLE - PAD
    for k, (change, name) in enumerate(((0, 'as it is'), (changes[number], 'cooled'))):
        ax = axes_at(fig, left + k * (width + 2), TOP_MM - 0.5, width, SOLE_MM + 1, frame=False)
        fine = ndimage.zoom(np.pad(filled(temp + change - level, mask), PAD, mode='edge'), UPSAMPLE, order=1, mode='nearest', grid_mode=True)
        shown = ax.imshow(np.where(inside, fine, np.nan), extent=padded(extent), cmap='inferno', vmin=-4, vmax=3)
        ax.contour(inside & (u >= heel[0]) & (v >= heel[1]), levels=[0.5], colors='white', linewidths=1.5, extent=padded(extent), origin='upper')
        draw_outline(ax, inside, padded(extent))
        close_to_foot(ax, inside, extent, margin_cm=0.15)
        ax.set_aspect('equal')
        below(fig, left + k * (width + 2) + width / 2, TOP_MM + SOLE_MM, name)
    ax.plot(*cell_xy(mark, cm), **ALARMED)
    color_bar(fig, shown, left + 2 * width + 2.5, TOP_MM + 13, SOLE_MM - 20, [-4, -2, 0, 2], '°C')


def alarm_panel(fig, left, cm, record, case, border, name):
    """The marks of the alarms, those added by the cooling filled, and the lateral heel."""
    ax, patch = sole(fig, left, cm)
    length, width = GRID[0] * cm[0], GRID[1] * cm[1]
    ax.add_patch(Rectangle((border['calcaneal'], border['heel']), width, length, fc='none', ec=PERONEAL, lw=2.2)).set_clip_path(patch)
    for peaks, style in ((record[case]['other_peaks'], OTHER_PEAK), (record[case]['added_peaks'], ADDED_PEAK)):
        ax.plot(*cell_xy(np.unravel_index(np.array(peaks, int), GRID), cm), zorder=4, clip_on=False, **style)
    below(fig, left + SOLE_MM * width / length / 2, TOP_MM + SOLE_MM, f'{name}\n{100 * record[case]["people"]:.0f}% of people')


def territories(out):
    feet = lesion_free_feet(REPORTED / 'test')
    cm = np.median([foot['cm'] for foot in feet.values()], 0)
    border, record = borders(feet, cm), json.loads(RESULTS.read_text())[READING]
    fig = canvas(TEXT_MM, HEIGHT_MM)
    territories_panel(*sole(fig, LEFT_MM['territories'], cm), border, cm)
    feet_panels(fig, feet, LEFT_MM['feet'])
    for case, name in (('uncooled', 'as they are'), ('posterior_tibial', 'cooled')):
        alarm_panel(fig, LEFT_MM[case], cm, record, case, border, name)
    for left, letter, name in ((0.5, 'a', 'Arterial territories'), (LEFT_MM['feet'] - 2, 'b', 'One foot'), (LEFT_MM['uncooled'] - 3, 'c', 'Alarms on lesion-free feet')):
        named(fig, left, 3.5, letter, name)
    save(fig, out, 'fig8_territories')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    territories(parser.parse_args().out)
